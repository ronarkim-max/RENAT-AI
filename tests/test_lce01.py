"""LCE-01 Module Protocol (RENAT AI side draft): manifest, sealing, isolation, IR integration, conformance."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from genesis import ir, modules, sandbox, ucr, world
from genesis.ir import Work
from genesis.util import ContractError

FX = modules.FIXTURES
ISOLATED = sandbox.probe().get("level") == "strong"


def demo_doc():
    helix, spring = modules.load(FX / "helix_mesh"), modules.load(FX / "damped_spring")
    doc = ir.new_work("lce-demo", "helix shape + spring driven by a force step", duration_s=2.0)
    doc["assets"]["helix"] = modules.asset_for(helix)
    doc["assets"]["spring"] = modules.asset_for(spring)
    doc["nodes"]["shape"] = modules.node_for(helix, "helix", {"radius": 2.0, "turns": 5.0})
    doc["nodes"]["f"] = {"type": "signal", "params": {"shape": "step", "base": 0.0, "peak": 4.0, "t0": 0.2},
                         "ports": {"in": [], "out": ["out"]}}
    doc["nodes"]["osc"] = modules.node_for(spring, "spring")
    doc["edges"].append({"from": "f.out", "to": "osc.force"})
    return doc


def digest(result):
    return {k: modules.output_digest(v) for k, v in result["outputs"].items()}


class TestManifest(unittest.TestCase):
    def test_builtin_laws_have_valid_manifests(self):
        for kind in world.LAW_KINDS:
            man = modules.law_manifest(kind)
            modules.validate_manifest(man)
            self.assertEqual(man["module"]["hash"], modules.manifest_hash(man))

    def test_fixtures_are_sealed(self):
        for d in FX.iterdir():
            if (d / "module.json").exists():
                modules.load(d)

    def test_tamper_detected(self):
        tmp = Path(tempfile.mkdtemp())
        shutil.copytree(FX / "helix_mesh", tmp / "m")
        (tmp / "m" / "module.py").write_text((tmp / "m" / "module.py").read_text() + "\n# changed\n")
        with self.assertRaisesRegex(ContractError, "source file hash"):
            modules.load(tmp / "m")
        shutil.copytree(FX / "helix_mesh", tmp / "n")
        man = json.loads((tmp / "n" / "module.json").read_text())
        man["parameters"][0]["default"] = 3.0
        (tmp / "n" / "module.json").write_text(json.dumps(man))
        with self.assertRaisesRegex(ContractError, "module.hash"):
            modules.load(tmp / "n")

    def test_param_contract(self):
        man = modules.load(FX / "helix_mesh")
        with self.assertRaisesRegex(ContractError, "outside"):
            modules.resolve_params(man, {"radius": -1.0})
        with self.assertRaisesRegex(ContractError, "unknown"):
            modules.resolve_params(man, {"colour": 1})
        with self.assertRaisesRegex(ContractError, "integer"):
            modules.resolve_params(man, {"segments": 9.5})

    def test_bad_default_rejected(self):
        man = copy.deepcopy(modules.load(FX / "helix_mesh"))
        man["parameters"][0]["default"] = 10_000.0
        with self.assertRaisesRegex(ContractError, "default outside"):
            modules.validate_manifest(man)


@unittest.skipUnless(ISOLATED, "OS isolation unavailable here")
class TestConformance(unittest.TestCase):
    def test_all_fixtures_pass(self):
        for d in sorted(FX.iterdir()):
            if (d / "fixture.json").exists():
                rep = modules.conformance(d)
                self.assertTrue(rep["passed"], (d.name, rep["cases"]))
                for c in rep["cases"]:
                    self.assertEqual(c["isolation"], "namespaces+ro-root+rlimits")


class TestNoIsolation(unittest.TestCase):
    def fake(self, *a, **k):
        return {"status": "no_isolation", "isolation": "none", "returncode": None, "stdout": "", "stderr": ""}

    def test_refuse_then_allow_first_party_only(self):
        with mock.patch.object(sandbox, "run", self.fake):
            man = modules.load(FX / "damped_spring")
            ops = modules.step_ops(man, {}, 0, {"force": [1.0] * 10}, 10, 200)
            with self.assertRaisesRegex(ContractError, "no OS isolation"):
                modules.run_session(FX / "damped_spring", ops)
            res = modules.run_session(FX / "damped_spring", ops, allow_unisolated=True)
            self.assertEqual(res["isolation"], "none")
            self.assertTrue(all(r["ok"] for r in res["results"]))
            rep = modules.conformance(FX / "network_denied", allow_unisolated=True)
            self.assertFalse(rep["passed"])  # isolation-required fixture never passes unisolated


@unittest.skipUnless(ISOLATED, "OS isolation unavailable here")
class TestIRIntegration(unittest.TestCase):
    def test_connect_edit_undo_reopen_replay(self):
        w = Work.create(demo_doc())
        r0 = world.execute(w.doc)
        pos = r0["outputs"]["osc.position"]
        self.assertEqual(pos.shape, (400,))
        self.assertLess(abs(pos[-1] - 0.1), 0.02)  # F/k = 4/40, partially settled after 1.8 s
        mesh = r0["outputs"]["shape.mesh"]
        self.assertEqual(len(mesh["vertices"]), 96 * 12)
        d0 = digest(r0)
        # knob change through an edit transaction (human), no core rebuild
        w.edit([{"op": "set", "path": "nodes.shape.params.module_params.radius", "value": 3.0}], author="human")
        r1 = world.execute(w.doc)
        self.assertNotEqual(digest(r1)["shape.mesh"], d0["shape.mesh"])
        self.assertEqual(digest(r1)["osc.position"], d0["osc.position"])
        # out-of-range knob is rejected at execution, revision kept
        w.edit([{"op": "set", "path": "nodes.shape.params.module_params.radius", "value": -2.0}], author="human")
        with self.assertRaisesRegex(ContractError, "outside"):
            world.execute(w.doc)
        w.undo()
        w.undo()
        self.assertEqual(digest(world.execute(w.doc)), d0)  # undo = exact replay
        p = Path(tempfile.mkdtemp()) / "work.json"
        w.save(p)
        w2 = Work.load(p)
        self.assertEqual(digest(world.execute(w2.doc)), d0)  # reopen = exact replay
        from genesis import modnode
        arts = modnode.render_artifacts(r0, w.doc, Path(tempfile.mkdtemp()))
        self.assertIn("shape_mesh.ply", arts)

    def test_registry_resolution_and_ucr_export(self):
        reg = Path(tempfile.mkdtemp())
        info = modules.register(FX / "damped_spring", reg)
        self.assertEqual(modules.resolve(info["hash"], [reg]), Path(info["path"]))
        u = ucr.export(Work.create(demo_doc()))
        self.assertEqual(u["_ir"]["assets"]["spring"]["sha256"], info["hash"])

    def test_model_cannot_grant_unisolated(self):
        w = Work.create(demo_doc())
        with self.assertRaises(ContractError):
            w.edit([{"op": "set", "path": "permissions.unisolated_first_party_modules", "value": True}], author="model:x")


if __name__ == "__main__":
    unittest.main()


class TestSharedContractCopy(unittest.TestCase):
    def test_matches_upstream_pin(self):
        import hashlib
        root = modules.CONTRACT
        up = json.loads((root / "UPSTREAM.json").read_text())
        local = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.name != "UPSTREAM.json"}
        self.assertEqual(local, up["files"], "contracts/lce-01 diverged from the pinned Table V2 copy; sync both repos")


@unittest.skipUnless(ISOLATED, "OS isolation unavailable here")
class TestModuleSandboxEscape(unittest.TestCase):
    """An adversarial module must not see the repo (hidden checks, holdouts, keys), $HOME, host env, network,
    other processes, or write anywhere but its scratch dir. Mirrors Table's isolation check list."""

    def test_escape_attempts_blocked(self):
        import os
        d = Path(__file__).resolve().parent / "adversarial" / "escape_probe"
        os.environ["RENAT_TEST_SECRET"] = "s3cret"
        try:
            res = modules.run_session(d, [{"op": "init", "params": {}, "seed": 0}, {"op": "step", "n": 1, "rate_hz": 0}])
        finally:
            os.environ.pop("RENAT_TEST_SECRET", None)
        self.assertEqual(res["isolation"], "namespaces+ro-root+rlimits")
        out = [r for r in res["results"] if r["op"] == "step"][0]
        self.assertTrue(out["ok"], out)
        escaped = {k: v[0] for k, v in out["value"].items() if v[0] != 0.0}
        self.assertEqual(escaped, {}, f"sandbox escapes: {escaped}")
        self.assertFalse((d / "pwn.txt").exists())
