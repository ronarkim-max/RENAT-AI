"""L2 synthesis loop mechanics with a SCRIPTED backend (test-only; never counted as model capability)."""
import json
import tempfile
import unittest
from pathlib import Path

from genesis import modules, sandbox, synth
from genesis.util import ContractError

ISOLATED = sandbox.probe().get("level") == "strong"

GOOD = {
    "class_name": "Leaky", "module_id_suffix": "leaky_integrator", "title": "Leaky integrator", "capabilities": ["signal.filter"],
    "ports": [{"id": "x", "direction": "in", "type": "signal", "unit": "1", "time_domain": "control"},
              {"id": "y", "direction": "out", "type": "signal", "unit": "1", "time_domain": "control"}],
    "parameters": [{"id": "tau", "type": "number", "default": 0.1, "range": [0.001, 10], "unit": "s", "update": "live"}],
    "lifecycle": ["init", "step", "reset"],
    "self_tests": [{"id": "dc", "params": {"tau": 0.05}, "inputs": {"x": [1.0] * 400}, "n": 400, "rate_hz": 200,
                    "expect": {"y": [{"check": "final_approx", "value": 1.0, "atol": 1e-3}, {"check": "finite"}]}}],
    "module_py": (
        "import numpy as np\n\nclass Leaky:\n    def init(self, params, seed):\n        self.tau = params['tau']; self.s = 0.0; return {}\n"
        "    def step(self, inputs, n, rate_hz):\n        x = inputs.get('x', np.zeros(n)); a = 1 - np.exp(-1.0 / (rate_hz * self.tau)); y = np.empty(n)\n"
        "        for i in range(n):\n            self.s += a * (x[i] - self.s); y[i] = self.s\n        return {'y': y}\n"
        "    def reset(self):\n        self.s = 0.0; return {}\n"),
}
BAD = dict(GOOD, module_py=GOOD["module_py"].replace("return {'y': y}", "return {'y': y, 'z': y}"))


class Scripted:
    """Test double: returns pre-written answers in order. Labelled so it can never pass as a model run."""
    label = "scripted-test-only"

    def __init__(self, answers):
        self.answers, self.seen, self.usage = list(answers), [], {"prompt": 0, "completion": 0}

    def chat(self, messages, max_tokens=800, temperature=0.7):
        self.seen.append(messages[-1]["content"])
        return "```json\n" + json.dumps(self.answers.pop(0)) + "\n```"


@unittest.skipUnless(ISOLATED, "OS isolation unavailable here")
class TestLoop(unittest.TestCase):
    def test_repair_then_creative_ready(self):
        be = Scripted([BAD, GOOD])
        r = synth.synthesize("integrate x with time constant tau into y", be, out_root=Path(tempfile.mkdtemp()),
                             model_label=be.label)
        self.assertEqual(r.status, "creative-ready", r.errors)
        self.assertEqual(r.attempts, 2)
        self.assertIn("undeclared output ports", be.seen[1])  # concrete error fed back
        man = modules.load(r.module_dir)
        self.assertEqual(man["rights"]["trust"], "ai-generated")

    def test_budget_and_failure_recorded(self):
        r = synth.synthesize("x", Scripted([BAD, BAD]), max_attempts=2, out_root=Path(tempfile.mkdtemp()))
        self.assertEqual(r.status, "failed")
        self.assertEqual(len(r.errors), 2)

    def test_ai_generated_never_unisolated(self):
        r = synth.synthesize("x", Scripted([GOOD]), out_root=Path(tempfile.mkdtemp()))
        from unittest import mock
        with mock.patch.object(sandbox, "run", lambda *a, **k: {"status": "no_isolation"}):
            with self.assertRaisesRegex(ContractError, "no OS isolation"):
                modules.run_session(r.module_dir, [{"op": "init", "params": {"tau": 0.1}, "seed": 0}], allow_unisolated=True)


class TestEnv(unittest.TestCase):
    def test_library_spec_rejected(self):
        with self.assertRaises(ContractError):
            synth.prepare_env("numpy; rm -rf /")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(ISOLATED, "OS isolation unavailable here")
class TestObservedFeedback(unittest.TestCase):
    def test_wrong_self_test_gets_observed_value(self):
        wrong = json.loads(json.dumps(GOOD))
        wrong["self_tests"][0]["expect"]["y"] = [{"check": "final_approx", "value": 5.0, "atol": 1e-3}]
        be = Scripted([wrong])
        r = synth.synthesize("x", be, max_attempts=1, out_root=Path(tempfile.mkdtemp()))
        msgs = r.errors[0]["problems"]
        self.assertTrue(any(m.startswith("observed y = [") and "last=1" in m for m in msgs), msgs)


class TestV4PortHint(unittest.TestCase):
    def test_skeleton_has_no_concrete_xy_ports(self):
        from genesis import synth
        self.assertNotIn('inputs.get("x"', synth.CONTRACT_BRIEF)
        self.assertNotIn('{"y":', synth.CONTRACT_BRIEF)
        self.assertEqual(synth.HARNESS_VERSION, "synth-v4")
