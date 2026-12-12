"""Genesis ↔ Renat Table link (LCE-01 01-draft.2)."""
import os
import shutil
import unittest
from pathlib import Path

from genesis.table_link import Table
from genesis.util import ContractError

REPO = Path(__file__).resolve().parent.parent
TABLE = Path(os.environ.get("RENAT_TABLE_DIR", REPO.parent / "Renat-table-v2"))


class TableLinkPolicy(unittest.TestCase):
    def test_local_only(self):
        with self.assertRaises(ContractError):
            Table("http://example.com:4870", "t")

    def test_agent_cannot_claim_human(self):
        t = Table("http://127.0.0.1:1", "t")
        self.assertFalse(hasattr(t, "apply"), "applying a capability is not an agent operation")
        with self.assertRaises(ContractError):
            t.command([], "x", origin="human")

    def test_e2e_modules_are_sealed(self):
        from genesis import modules
        for v in ("fireflies_v1", "fireflies_v2"):
            modules.load(REPO / "research/genesis/lce/e2e-2026-12-05" / v)


@unittest.skipUnless((TABLE / "src/host/server.ts").exists() and shutil.which("node"), "Renat Table V2 checkout + node needed")
class TableEndToEnd(unittest.TestCase):
    def test_idea_to_applied_capability_and_ai_free_reopen(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_e2e", REPO / "research/genesis/lce/e2e-2026-12-05/run_e2e.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.TABLE = TABLE.resolve()
        ev = mod.main(None)
        self.assertTrue(ev["passed"], ev["steps"])
        # Mutation checks on a real successful run. These regressions used to pass.
        steps = ev["steps"]
        for i, change in [(4, {"ok": [True, False]}), (5, {"allowed": False}),
                          (5, {"reason": "stale"}), (5, {"agent_apply": 200}),
                          (6, {"kept_params": {"coupling": 4, "sharpness": 6, "threshold": .6}}),
                          (6, {"cases": {}}), (7, {"head_equal": False}), (8, {"restored_v1": False})]:
            with self.subTest(index=i, change=change):
                self.assertFalse(mod.passed(steps[:i] + [steps[i] | change] + steps[i + 1:]))
        for i in range(len(steps)):
            self.assertFalse(mod.passed(steps[:i] + steps[i + 1:]))


if __name__ == "__main__":
    unittest.main()
