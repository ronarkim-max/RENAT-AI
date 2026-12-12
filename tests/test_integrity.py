"""Synthetic records only. No use of evaluation fixtures or production approvals."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from genesis import approval, corpus, datasets
from genesis.experience import ExperienceRegistry
from genesis.util import ContractError


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.reg = ExperienceRegistry(self.d / 'data.jsonl')

    def add(self, name, split='train', status='passed', uses=('reference', 'train'), consent=True):
        return self.reg.append(dict(id=name, task='piano ' + name, family=name, split=split,
                                    origin='human', kind='evidence', verification={'status': status},
                                    rights=dict(license='user-owned', uses=list(uses), consent=consent)))

    def test_orientation_preprocessing(self):
        import numpy as np
        from genesis.av_relation import orientation_frames
        rng = np.random.default_rng(52)
        f = rng.random((8, 16, 16))
        illumination = np.linspace(.15, .85, 8)[:, None, None]
        np.testing.assert_allclose(orientation_frames(f), orientation_frames(.1 + f * illumination), atol=1e-12)
        for invalid in (np.zeros_like(f), f * np.nan, f + 2):
            with self.assertRaises(ValueError):
                orientation_frames(invalid)

    def test_search(self):
        self.add('good')
        self.add('fixture1', 'locked')
        self.add('fixture2', 'holdout')
        self.add('failed', status='failed')
        self.add('private', consent=False)
        self.add('restricted', uses=['train'])
        self.assertEqual([r['id'] for r in self.reg.search('piano', k=20)], ['good'])

    def test_manifest(self):
        self.add('safe')
        self.reg.path.write_text(self.reg.path.read_text(encoding='utf8').replace('piano','wrong'), encoding='utf8')
        with self.assertRaises(ContractError):
            self.reg.training_manifest()

    def test_consent(self):
        with self.assertRaises(ContractError):
            self.add('no', consent='false')

    def test_export_binding(self):
        plan = {'value': 1}
        rec = corpus.add_creation(self.reg, 'trial', plan=plan, grade={'valid': True}, author='test',
                                  family='demo', brief='piano', ir_hash='0'*64, artifacts={})
        key = self.d / 'temporary.pem'
        aid = 'human:fixture'
        pub = approval.keygen(key, aid)
        sig = approval.sign(key, aid, approval.curation_payload(rec['hash'], 'approve_train', ''))
        trust = {aid: pub['public_key']}
        corpus.curate_for_training(self.reg, 'trial', approval=sig, trust=trust)
        data = self.d / 'engine-plans' / 'trial.json'
        data.parent.mkdir()
        out = self.d / 'export.jsonl'
        data.write_text(json.dumps({'plan': plan, 'brief': 'piano'}), encoding='utf8')
        self.assertEqual(datasets.export_training_jsonl(self.reg, out, [], trust=trust)['examples'], 1)
        original = out.read_bytes()
        registry = self.reg.path.read_bytes()
        for target, keys in ((out, {}), (data, trust), (self.reg.path, trust)):
            with self.assertRaises(ContractError):
                datasets.export_training_jsonl(self.reg, target, [], trust=keys)
            self.assertEqual(out.read_bytes(), original)
            self.assertEqual(self.reg.path.read_bytes(), registry)
        with self.assertRaises(ContractError):
            datasets.export_training_jsonl(self.reg, out, ["piano"], trust=trust)
        self.assertEqual(out.read_bytes(), original)
        for body in [{'plan': {'value': 2}, 'brief':'piano'}, {'plan': plan, 'brief':'different'}]:
            with self.subTest(body=body):
                data.write_text(json.dumps(body), encoding='utf8')
                with self.assertRaises(ContractError):
                    datasets.export_training_jsonl(self.reg, out, [], trust=trust)
                self.assertEqual(out.read_bytes(), original)

    def kit(self):
        files = {k: self.d / (k+'.wav') for k in 'ABC'}
        for k, path in files.items():
            path.write_bytes(k.encode())
        kit = self.d / 'kit'
        corpus.blind_kit(files, kit)
        key = json.loads((kit / 'KEY_DO_NOT_SHARE.json').read_text())
        with (kit / 'for_raters' / 'pairs.csv').open(newline='') as f:
            header, *pairs = list(csv.reader(f))
        rows = []
        for i, left, right, *_ in pairs:
            winner = 'left' if key[left]['condition'] < key[right]['condition'] else 'right'
            rows.append([i, left, right, winner, winner, 'tie', 'r1', 'yes'])
        return kit, header, rows

    def submit(self, kit, header, rows):
        sheet = self.d / 'votes.csv'
        with sheet.open('w', newline='') as f:
            csv.writer(f).writerows([header, *rows])
        return corpus.import_ratings(self.reg, kit, sheet)

    def test_rates(self):
        kit, header, rows = self.kit()
        result = self.submit(kit, header, rows)
        self.assertEqual(result['win_rate']['coherence'], {'A': 1., 'B': .5, 'C': 0.})
        self.assertEqual(result['win_rate']['preference'], dict.fromkeys('ABC', .5))

    def test_duplicate_ballots(self):
        kit, header, rows = self.kit()
        with self.assertRaises(ContractError):
            self.submit(kit, header, rows + rows[:1])
        self.assertEqual(self.reg.records(), [])

    def test_tampered_kit(self):
        kit, header, rows = self.kit()
        (kit / 'for_raters' / rows[0][1]).write_bytes(b'changed')
        with self.assertRaises(ContractError):
            self.submit(kit, header, rows)
        self.assertEqual(self.reg.records(), [])

    def test_partial_consent_reimport_and_new_rater(self):
        kit, header, rows = self.kit()
        rows[0][-1] = 'no'
        result = self.submit(kit, header, rows)
        self.assertEqual(result['ratings'], 2)
        self.assertEqual(sorted(result['appearances'].values()), [1, 1, 2])
        before = self.reg.path.read_bytes()
        with self.assertRaises(ContractError):
            self.submit(kit, header, rows)
        self.assertEqual(self.reg.path.read_bytes(), before)
        for row in rows:
            row[-2] = 'r2'
        self.assertEqual(self.submit(kit, header, rows)['ratings'], 2)
        self.assertEqual(self.reg.verify(), 4)

    def test_import_limit_and_duplicate_batch(self):
        table = self.d / 'synthetic.csv'
        with table.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['accession_number', 'medium', 'title', 'artist', 'year', 'url'])
            for i in range(10):
                w.writerow([i, 'sound', 'note', 'fixture', '1972', ''])
        self.assertEqual(datasets.import_tate(table, self.reg, source_commit='fixture', limit=0)['kept_time_based'], 0)
        self.assertEqual(datasets.import_tate(table, self.reg, source_commit='fixture', limit=3)['kept_time_based'], 3)
        with self.assertRaises(ContractError):
            datasets.import_tate(table, self.reg, source_commit='fixture')
        self.assertEqual(self.reg.verify(), 3)

    def test_missing_vote(self):
        kit, header, rows = self.kit()
        rows[-1][3] = ''
        with self.assertRaises(ContractError):
            self.submit(kit, header, rows)
        self.assertEqual(self.reg.records(), [])


if __name__ == '__main__':
    unittest.main()
