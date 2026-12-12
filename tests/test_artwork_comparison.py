"""Synthetic ballots and pixels only, never a judgment on an artwork."""
import csv
import json
import random
from pathlib import Path
import tempfile
import unittest

import numpy as np

from genesis import corpus
from genesis.experience import ExperienceRegistry
from genesis.util import ContractError
from scripts.artwork_space import negative_space, return_score


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reg = ExperienceRegistry(self.root/"log.jsonl")
        self.kit = self.root/"kit"
        self.items = {a: self.root/(a+".mp4") for a in "ABC"}
        for name, f in self.items.items():
            f.write_bytes(name.encode())
        self.criteria = ("form", "time")
        info = corpus.blind_kit(self.items, self.kit, criteria=self.criteria, seed=27, allow_abstain=True)
        self.digest = info["key_sha256"]
        self.key = self.kit/"KEY_DO_NOT_SHARE.json"
        self.table = json.loads(self.key.read_bytes())
        self.names = {item["condition"]: n for n, item in self.table.items()}
        with (self.kit/"for_raters"/"pairs.csv").open() as f:
            self.hdr = next(csv.reader(f))

    def load(self, votes, expected=True):
        file = self.root/"example.csv"
        with file.open("w", newline="") as f:
            csv.writer(f).writerows([self.hdr, *votes])
        return corpus.import_ratings(self.reg, self.kit, file, criteria=self.criteria, allow_abstain=True,
                                     expected_key_sha256=self.digest if expected else None)

    def test_existing_kit_survives(self):
        with self.assertRaises(ContractError):
            corpus.blind_kit(self.items, self.kit, seed=1)
        self.assertEqual(json.loads(self.key.read_bytes()), self.table)
        self.assertEqual(len(list((self.kit/"for_raters").glob("*.mp4"))), 3)

    def test_swapped_and_collapsed_conditions_fail(self):
        a, b = [self.table[self.names[c]] for c in "AB"]
        a["condition"], b["condition"] = "B", "A"
        self.key.write_text(json.dumps(self.table))
        with self.assertRaises(ContractError):
            self.load([])
        b["condition"] = "B"
        self.key.write_text(json.dumps(self.table))
        with self.assertRaises(ContractError):
            self.load([], expected=False)
        self.assertEqual(self.reg.verify(), 0)

    def test_explicit_abstention_does_not_count_as_a_tie_or_loss(self):
        a, b, c = (self.names[k] for k in "ABC")
        result = self.load([[1, a, b, "left", "skip", "anon", "yes"],
                            [2, a, c, "skip", "tie", "anon", "yes"],
                            [3, b, c, "skip", "skip", "anon", "yes"],
                            [4, b, c, "left", "right", "excluded", "no"]])
        self.assertEqual(result["ratings"], 2)
        self.assertEqual(result["counted"], {"form": {"A": 1, "B": 1}, "time": {"A": 1, "C": 1}})
        self.assertEqual(result["win_rate"], {"form": {"A": 1., "B": 0.}, "time": {"A": .5, "C": .5}})
        self.assertEqual(self.reg.training_manifest()["records"], [])
        self.assertEqual(self.reg.usable_records("reference"), [])
        with self.assertRaises(ContractError):
            self.load([[1, a, b, "left", "", "missing", "yes"]])
        self.assertEqual(self.reg.verify(), 2)

    def test_negative_space_is_zero_without_a_gap_and_ignores_future_frames(self):
        rgb = np.zeros((10, 10, 3), np.uint8)
        self.assertEqual(negative_space(rgb), 0.)
        rgb[2:5, 1] = 255
        self.assertEqual(negative_space(rgb), 0.)
        rgb[2:5, 6] = 255
        self.assertAlmostEqual(negative_space(rgb), .12)
        self.assertEqual(return_score(np.array([.12, .10])), return_score(np.array([.12, .98])))
        with self.assertRaises(ValueError):
            return_score(np.array([.2, np.nan]))

    def test_rounds_never_show_one_condition_only_on_one_side_for_four_arms(self):
        for seed in range(30):
            for n in range(2, 13):
                pairs = corpus.comparison_rounds(list(range(n)), random.Random(seed))
                self.assertEqual(len(pairs), n*(n-1)//2)
                self.assertEqual(len(set(tuple(sorted(p)) for p in pairs)), len(pairs))
                for i in range(n):
                    self.assertLessEqual(abs(sum(a == i for a, b in pairs)-sum(b == i for a, b in pairs)), 1)
                for j in range(0, len(pairs), n//2):
                    block = pairs[j:j+n//2]
                    self.assertEqual(len({x for p in block for x in p}), 2*(n//2))
