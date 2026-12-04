"""Genesis G0 contract tests. Run: python3 -m unittest discover -s tests -v"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from genesis import evaluate, experiment, ir, oracle, tasks, train, world  # noqa: E402
from genesis.experience import ExperienceRegistry  # noqa: E402
from genesis.model import ModelManifest, RuleBackend, validate_plan  # noqa: E402
from genesis.nn import TinyNet  # noqa: E402
from genesis.release import ReleaseRegistry  # noqa: E402
from genesis.util import ContractError, sha256_file  # noqa: E402


def _rec(i, split="train", family="f1", origin="oracle", kind="evidence", status="passed", lic="self-generated"):
    return {"id": f"r{i}", "kind": kind, "origin": origin, "task": f"task {i} 경쟁", "family": family, "split": split,
            "rights": {"license": lic, "consent": True}, "verification": {"status": status}}


class TestIR(unittest.TestCase):
    def setUp(self):
        self.w = ir.Work.create(tasks.build_rai("A", "tie"))

    def test_protected_range_blocks_model_but_not_human(self):
        self.w.edit([{"op": "add", "path": "protected.-", "value": "nodes.audio"}], "human")
        with self.assertRaises(ContractError):
            self.w.edit([{"op": "set", "path": "nodes.audio.params.freq", "value": 1}], "model:x")
        with self.assertRaises(ContractError):  # parent path overlapping protected child
            self.w.edit([{"op": "remove", "path": "nodes.audio"}], "model:x")
        self.w.edit([{"op": "set", "path": "nodes.audio.params.freq", "value": 1}], "human")

    def test_model_cannot_change_permissions_or_protection(self):
        for path in ("permissions.network", "protected"):
            with self.assertRaises(ContractError):
                self.w.edit([{"op": "set", "path": path, "value": True}], "model:x")

    def test_original_preserved_undo_redo(self):
        h0 = self.w.hash
        self.w.edit([{"op": "set", "path": "laws.alloc.params.budget", "value": 0.8}], "model:x")
        h1 = self.w.hash
        self.assertEqual(self.w.revisions[0]["doc"]["laws"]["alloc"]["params"]["budget"], 1.0)
        self.assertEqual(self.w.undo(), h0)
        self.assertEqual(self.w.redo(), h1)

    def test_invalid_edit_rejected_atomically(self):
        n = len(self.w.revisions)
        with self.assertRaises(ContractError):
            self.w.edit([{"op": "set", "path": "laws.alloc.params.budget", "value": 0.5},
                         {"op": "set", "path": "laws.alloc.mode", "value": "magic"}], "model:x")
        self.assertEqual(len(self.w.revisions), n)

    def test_tamper_detected_on_load(self):
        self.w.edit([{"op": "set", "path": "laws.alloc.params.budget", "value": 0.8}], "model:x")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.json"
            self.w.save(p)
            data = json.loads(p.read_text())
            data["revisions"][1]["doc"]["laws"]["alloc"]["params"]["budget"] = 0.9
            p.write_text(json.dumps(data))
            with self.assertRaises(ContractError):
                ir.Work.load(p)

    def test_edge_to_unknown_port_rejected(self):
        doc = tasks.build_rai("A", "tie")
        doc["edges"].append({"from": "demand_a.nope", "to": "audio.density"})
        with self.assertRaises(ContractError):
            ir.validate(doc)


class TestWorld(unittest.TestCase):
    def test_deterministic_and_seed_sensitive(self):
        a = world.execute(tasks.build_rai("A", "video_ramp", seed=1))
        b = world.execute(tasks.build_rai("A", "video_ramp", seed=1))
        c = world.execute(tasks.build_rai("A", "video_ramp", seed=2))
        self.assertTrue(np.array_equal(a["outputs"]["audio.audio"], b["outputs"]["audio.audio"]))
        self.assertFalse(np.array_equal(a["outputs"]["audio.audio"], c["outputs"]["audio.audio"]))

    def test_competition_budget_invariant_all_scenarios(self):
        for s in tasks.SCENARIOS:
            for sm in (0.0, 0.1, 0.4):
                o = world.execute(tasks.build_rai("A", s, smoothing_s=sm))["outputs"]
                self.assertLessEqual(float(np.max(o["alloc.share_a"] + o["alloc.share_b"])), 1 + 1e-9, s)

    def test_competition_is_causal(self):
        o = world.execute(tasks.build_rai("A", "video_step", smoothing_s=0.3))["outputs"]
        sa = o["alloc.share_a"]
        self.assertEqual(float(sa[399] - sa[0]), 0.0)  # nothing moves before the step at t=2s

    def test_betz_enforced_only_in_physical_mode(self):
        with self.assertRaises(ContractError):
            world.execute(tasks.build_uce002(cp=0.7))
        world.execute(tasks.build_uce002(cp=0.7, mode="artistic"))

    def test_energy_below_betz(self):
        m = tasks.uce002_metrics(world.execute(tasks.build_uce002()))
        self.assertLess(m["efficiency"], 16 / 27)

    def test_artifacts_written(self):
        doc = tasks.build_rai("A", "tie")
        with tempfile.TemporaryDirectory() as d:
            h = world.render_artifacts(world.execute(doc), doc, d)
            self.assertIn("audio_audio.wav", h)
            self.assertTrue((Path(d) / "video_frames.png").read_bytes().startswith(b"\x89PNG"))


class TestExperience(unittest.TestCase):
    def test_exclusions_and_chain(self):
        with tempfile.TemporaryDirectory() as d:
            reg = ExperienceRegistry(Path(d) / "e.jsonl")
            reg.append(_rec(1))
            reg.append(_rec(2, origin="model_output"))
            reg.append(_rec(3, kind="dream", origin="dream"))
            reg.append(_rec(4, status="unverified"))
            reg.append(_rec(5, lic="unknown"))
            m = reg.training_manifest()
            self.assertEqual(len(m["records"]), 1)
            self.assertEqual(reg.verify(), 5)
            lines = reg.path.read_text().splitlines()
            lines[0] = lines[0].replace("task 1", "task X")
            reg.path.write_text("\n".join(lines) + "\n")
            with self.assertRaises(ContractError):
                reg.verify()

    def test_family_leak_blocks_training(self):
        with tempfile.TemporaryDirectory() as d:
            reg = ExperienceRegistry(Path(d) / "e.jsonl")
            reg.append(_rec(1, family="fam"))
            reg.append(_rec(2, family="fam", split="holdout"))
            with self.assertRaises(ContractError):
                reg.training_manifest()

    def test_oracle_splits_disjoint_families(self):
        fams = {s: {c["family"] for c in oracle.cases(s)} for s in ("train", "dev", "locked", "probe")}
        self.assertFalse(fams["train"] & (fams["dev"] | fams["locked"] | fams["probe"]))
        texts = {s: {c["intent"] for c in oracle.cases(s)} for s in ("train", "locked")}
        self.assertFalse(texts["train"] & texts["locked"])


class TestLockedEval(unittest.TestCase):
    def test_repo_locks_intact(self):
        cases, lock = evaluate.load_locked("plan-rai-v1")
        self.assertEqual(len(cases), lock["n"])

    def test_tampered_cases_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            evaluate.lock_eval("t", oracle.cases("dev")[:5], {}, "agent:test", root=root)
            evaluate.load_locked("t", root=root)
            with self.assertRaises(ContractError):  # write-once
                evaluate.lock_eval("t", [], {}, "agent:test", root=root)
            p = root / "t" / "cases.jsonl"
            p.write_text(p.read_text().replace("resource_competition", "fixed_budget", 1))
            with self.assertRaises(ContractError):
                evaluate.load_locked("t", root=root)


class TestModelAndRelease(unittest.TestCase):
    def test_structured_output_gate(self):
        validate_plan({"law_kind": "fixed_budget", "smoothing_s": 0.1})
        for bad in ({"law_kind": "x", "smoothing_s": 0.1}, {"law_kind": "fixed_budget", "smoothing_s": 9},
                    {"law_kind": "fixed_budget"}):
            with self.assertRaises(ContractError):
                validate_plan(bad)

    def test_manifest_lineage_rules(self):
        with self.assertRaises(ContractError):
            ModelManifest("x", "external", None, "a", "t", "Apache-2.0", None, "r", "bf16", ["text"], {}).validate()
        with self.assertRaises(ContractError):
            ModelManifest("x", "self-initialized", "hf/qwen", "a", "t", "MIT", "h", "r", "f", ["text"], {}).validate()
        with self.assertRaises(ContractError):
            ModelManifest("x", "renat-derived", None, "a", "t", "unknown", "h", "r", "f", ["text"], {}).validate()

    def test_backend_requires_load_and_cancel(self):
        b = RuleBackend()
        with self.assertRaises(ContractError):
            b.infer({"task": "plan_rai", "intent": "x"})
        b.load()
        b.cancel()
        self.assertEqual(b.infer({"task": "plan_rai", "intent": "x"})["status"], "cancelled")
        self.assertEqual(b.infer({"task": "plan_rai", "intent": "경쟁"})["plan"]["law_kind"], "resource_competition")

    def test_release_gate_promote_rollback(self):
        from genesis import approval
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ck1, ck2 = d / "a.npz", d / "b.npz"
            TinyNet(3, 1, seed=0).save(ck1)
            TinyNet(3, 1, seed=1).save(ck2)
            pub = approval.keygen(d / "k.pem", "human:tester")
            trust = {pub["approver_id"]: pub["public_key"]}
            rel = ReleaseRegistry(d / "rel.json")
            rel.register_candidate("m1", ck1, {}, {}, None, True)
            rel.register_candidate("m2", ck2, {}, {}, "m1", True)
            ok, bad = {"pass": True}, {"pass": False, "checks": {"x": False}}
            sig = lambda rid, comp: approval.sign(d / "k.pem", "human:tester",  # noqa: E731
                                                  approval.payload(rid, rel.get(rid)["checkpoint_sha256"], comp))
            with self.assertRaises(ContractError):
                rel.promote("m1", comparison=ok, approval=None, trust=trust)
            with self.assertRaises(ContractError):
                rel.promote("m1", comparison=bad, approval=sig("m1", bad), trust=trust)
            rel.promote("m1", comparison=ok, approval=sig("m1", ok), trust=trust)
            ck2.write_bytes(ck2.read_bytes() + b"x")
            with self.assertRaises(ContractError):  # checkpoint swapped after registration
                rel.promote("m2", comparison=ok, approval=sig("m2", ok), trust=trust)
            self.assertEqual(rel.active, "m1")
            rel.rollback("human:tester")
            self.assertIsNone(rel.active)


class TestTrainingAndResearch(unittest.TestCase):
    def test_smoke_passes(self):
        with tempfile.TemporaryDirectory() as d:
            r = train.smoke(oracle.cases("train")[:300], d, steps=10)
            self.assertTrue(r["pass"], r)

    def test_sandbox_guard_refuses_outside_runner(self):
        p = subprocess.run([sys.executable, str(ROOT / "genesis/candidates/hidden_width.py"), "a", "b", "1", "1"],
                           capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("sandbox", p.stderr)

    def test_runner_blocks_tampering_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            prot = d / "locked" / "gold.txt"
            prot.parent.mkdir()
            prot.write_text("gold")
            reg = ExperienceRegistry(d / "e.jsonl")
            evil = d / "evil.py"
            evil.write_text(f"import os\nos.chmod({str(prot)!r},0o666)\nopen({str(prot)!r},'w').write('x')\nprint('{{\"score\": 9}}')\n")
            r = experiment.run_experiment(exp_id="e1", hypothesis="h", baseline={"score": 0}, argv=[str(evil)],
                                          budget_s=60, protected=[prot], registry=reg, code_hash="c")
            self.assertEqual(prot.read_text(), "gold")  # blocked by the OS (read-only mount), not detected afterwards
            self.assertEqual(r["observation"]["status"], "error")
            self.assertIn("Read-only", r["observation"]["stderr_tail"])
            self.assertEqual(r["decision"], "reject")
            slow = d / "slow.py"
            slow.write_text("import time\ntime.sleep(10)\n")
            r = experiment.run_experiment(exp_id="e2", hypothesis="h", baseline={"score": 0}, argv=[str(slow)],
                                          budget_s=2, protected=[], registry=reg, code_hash="c")
            self.assertEqual(r["observation"]["status"], "budget_exceeded")
            self.assertEqual(reg.verify(), 2)


if __name__ == "__main__":
    unittest.main()
