import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import av_table_mixtures as table, av_table_transfer as transfer


class TableMixtures(unittest.TestCase):
    def test_ranges_and_kind(self):
        with self.assertRaises(ValueError):
            table.generate(None, table.START, 1, training=True)
        with self.assertRaises(ValueError):
            table.generate(None, table.TRAIN, 1, training=False)
        with self.assertRaises(ValueError):
            table.curves(1, "unknown")
        for seed in range(20):
            a, b = table.curves(seed, "linked")
            self.assertEqual(a["level"], b["level"])
            self.assertNotEqual(a["pitch"], b["pitch"])
            a, b = table.curves(seed, "same")
            self.assertEqual(a["pitch"], b["pitch"])
            a, b = table.curves(seed, "near")
            self.assertTrue(8 <= abs(a["pitch"][0]-b["pitch"][0]) <= 39)

    def test_reject_training_in_dev_reader(self):
        records = [dict(kind=kind, seed=table.TRAIN+i) for i,kind in enumerate(table.KINDS)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"manifest.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf8")
            with self.assertRaises(ValueError):
                transfer.records(path)

    @unittest.skipUnless(os.environ.get("RENAT_TABLE_DIR"), "requires a local Table checkout")
    def test_generated_work_and_immutable_observations(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = 403000
            record = table.render(root/str(seed), seed, "melody")
            v, m, y = transfer.inputs(root, record)
            self.assertEqual(v.shape, (2, 72, 48, 64))
            self.assertEqual(m.shape, (144000,))
            np.testing.assert_array_equal(y.sum(0), m)
            with self.assertRaises(FileExistsError):
                table.render(root/str(seed), seed, "melody")
            with self.assertRaises(ValueError):
                transfer.inputs(root, dict(record, act="invalid"))


if __name__ == "__main__":
    unittest.main()
