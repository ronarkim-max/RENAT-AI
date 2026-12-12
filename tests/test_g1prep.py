"""G1-prep contract tests: extended world, compiler, Bench V2, DSL, approvals, sandbox, corpus, adapters."""
import copy
import http.server
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from genesis import approval, bench, corpus, plandsl, planners, sandbox  # noqa: E402
from genesis.backends import OpenAICompatBackend, manifest_template  # noqa: E402
from genesis.compile import compile_plan  # noqa: E402
from genesis.experience import ExperienceRegistry  # noqa: E402
from genesis.model import ModelManifest  # noqa: E402
from genesis.util import ContractError  # noqa: E402
from genesis.world import execute  # noqa: E402

# Never load sealed inputs just to collect unrelated contract tests.


def _ref(fam_prefix):
    CASES, REFS, _ = bench.load_v2()
    c = next(c for c in CASES if c["id"].startswith(fam_prefix))
    return c, copy.deepcopy(REFS[c["id"]])


class TestCompiler(unittest.TestCase):
    def test_rejections(self):
        _, p = _ref("F02")
        bad = [
            dict(p, laws=[{"id": "x", "kind": "telepathy"}]),
            dict(p, routes=p["routes"] + [["lv.nope", "snd.density"]]),
            dict(p, routes=p["routes"][:1]),                              # lamp unconnected
            dict(p, routes=p["routes"] + [["lv.prey", "lamp.intensity"]]),  # target driven twice
            dict(p, media=[]),
            dict(p, laws=[{"id": f"l{i}", "kind": "linear_map"} for i in range(9)]),
            dict(p, laws=[{"id": "lv", "kind": "lotka_volterra", "params": {"evil": 1}}]),
        ]
        for b in bad:
            with self.assertRaises(ContractError):
                compile_plan(b)

    def test_physical_mode_guards(self):
        _, p = _ref("F09")
        p["laws"][0]["mode"] = "physical"
        execute(compile_plan(p))  # SIR conserves population
        _, q = _ref("F02")
        q["laws"][0].update(mode="physical", params={"alpha": -1.0})
        with self.assertRaises(ContractError):
            execute(compile_plan(q))


class TestWorldPrinciples(unittest.TestCase):
    def test_kuramoto_coupling_increases_order(self):
        _, p = _ref("F10")
        o = execute(compile_plan(p, duration_s=6))["outputs"]["sync.order"]
        p["laws"][0]["params"]["k_scale"] = 0.0
        o0 = execute(compile_plan(p, duration_s=6))["outputs"]["sync.order"]
        self.assertGreater(o[-200:].mean(), o0[-200:].mean() + 0.2)

    def test_oscillator_energy(self):
        plan = {"sources": [{"id": "f", "shape": "zero"}], "laws": [{"id": "o", "kind": "damped_oscillator", "mode": "physical",
                                                                    "params": {"zeta": 0.0}}],
                "media": [{"id": "l", "type": "light"}], "routes": [["f.out", "o.force"], ["o.energy", "l.intensity"]]}
        e = execute(compile_plan(plan))["outputs"]["o.energy"]
        self.assertEqual(float(e.max()), 0.0)  # no force, no energy from nothing

    def test_new_media_render(self):
        c, p = _ref("F10")
        res = execute(compile_plan(p, duration_s=2))
        self.assertEqual(res["outputs"]["pc.points"].shape[1], 3)
        c, p = _ref("F06")
        res = execute(compile_plan(p, duration_s=2))
        self.assertEqual(res["outputs"]["st.audio"].ndim, 2)


class TestBenchV2(unittest.TestCase):
    def test_lock_intact_and_tamper_detected(self):
        CASES, _, LOCK = bench.load_v2()
        self.assertEqual(len(CASES), LOCK["n"])
        with tempfile.TemporaryDirectory() as d:
            bench.lock_v2("agent:test", root=Path(d))
            f = Path(d) / bench.BENCH_NAME / "references.json"
            f.write_text(f.read_text().replace("0.035", "0.036"))
            with self.assertRaises(ContractError):
                bench.load_v2(root=Path(d))

    def test_reference_beats_null_and_invalid_scores_zero(self):
        CASES, REFS, _ = bench.load_v2()
        sub = [c for c in CASES if c["id"].endswith("v0")][:4]
        ref = bench.summarize(bench.run(lambda b: REFS[next(c["id"] for c in sub if c["brief"] == b)], sub))["score"]
        null = bench.summarize(bench.run(planners.null_planner, sub))["score"]
        self.assertGreater(ref, null + 0.3)
        self.assertEqual(bench.grade(sub[0], {"laws": []})["score"], 0.0)

    def test_decorative_principle_gets_no_causal_credit(self):
        c, p = _ref("F02")
        p["sources"] = [{"id": "k", "shape": "sine", "base": 0.0, "peak": 1.0, "hz": 0.5}]
        p["routes"] = [["k.out", "snd.density"], ["k.out", "lamp.intensity"]]  # law present but drives nothing
        g = bench.grade(c, p)
        self.assertTrue(g["valid"])
        self.assertEqual(g["causal"], 0.0)

    def test_family_cluster_bootstrap(self):
        a = [{"family": f"f{i % 4}", "score": 0.8} for i in range(12)]
        b = [{"family": f"f{i % 4}", "score": 0.5} for i in range(12)]
        r = bench.cluster_bootstrap(a, b)
        self.assertEqual(r["families"], 4)
        self.assertAlmostEqual(r["delta"], 0.3)


class TestDSL(unittest.TestCase):
    def test_round_trip_and_leak_check(self):
        CASES, _, _ = bench.load_v2()
        for _, p in plandsl.training_pairs(50, seed=3):
            self.assertEqual(plandsl.from_tokens(plandsl.to_tokens(p)), plandsl.from_tokens(plandsl.to_tokens(plandsl.from_tokens(plandsl.to_tokens(p)))))
            compile_plan(plandsl.from_tokens(plandsl.to_tokens(p)))
        with self.assertRaises(ContractError):
            plandsl.leak_check([CASES[0]["brief"]], [c["brief"] for c in CASES])
        with self.assertRaises(ContractError):
            plandsl.from_tokens(["L", "x"])

    def test_latent_task_generator(self):
        rng = np.random.default_rng(0)
        from genesis.latent import problem
        p, cot, a = problem(rng, 3)
        self.assertTrue(p.endswith("?d>") and len(cot) == 6 and cot[-1] == a)


class TestApproval(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.pub = approval.keygen(self.d / "k.pem", "human:alice")
        self.trust = {"human:alice": self.pub["public_key"]}
        self.comp = {"pass": True}

    def test_valid_and_bound(self):
        a = approval.sign(self.d / "k.pem", "human:alice", approval.payload("m1", "abc", self.comp))
        self.assertEqual(approval.verify(a, self.trust, release_id="m1", checkpoint_sha256="abc", comparison=self.comp,
                                         used_nonces=set()), "human:alice")
        for kw in ({"release_id": "m2"}, {"checkpoint_sha256": "zzz"}, {"comparison": {"pass": True, "x": 1}}):
            args = dict(release_id="m1", checkpoint_sha256="abc", comparison=self.comp, used_nonces=set(), **{})
            args.update(kw)
            with self.assertRaises(ContractError):
                approval.verify(a, self.trust, **args)
        with self.assertRaises(ContractError):  # replay
            approval.verify(a, self.trust, release_id="m1", checkpoint_sha256="abc", comparison=self.comp,
                            used_nonces={a["payload"]["nonce"]})

    def test_forged_untrusted_expired(self):
        a = approval.sign(self.d / "k.pem", "human:alice", approval.payload("m1", "abc", self.comp))
        forged = copy.deepcopy(a)
        forged["payload"]["checkpoint_sha256"] = "evil"
        with self.assertRaises(ContractError):
            approval.verify(forged, self.trust, release_id="m1", checkpoint_sha256="evil", comparison=self.comp, used_nonces=set())
        approval.keygen(self.d / "m.pem", "agent:mallory")
        b = approval.sign(self.d / "m.pem", "agent:mallory", approval.payload("m1", "abc", self.comp))
        with self.assertRaises(ContractError):
            approval.verify(b, self.trust, release_id="m1", checkpoint_sha256="abc", comparison=self.comp, used_nonces=set())
        body = approval.payload("m1", "abc", self.comp)
        body["issued_at"], body["expires_at"] = int(time.time()) - 7200, int(time.time()) - 3600
        e = approval.sign(self.d / "k.pem", "human:alice", body)
        with self.assertRaises(ContractError):
            approval.verify(e, self.trust, release_id="m1", checkpoint_sha256="abc", comparison=self.comp, used_nonces=set())
        with self.assertRaises(ContractError):
            approval.keygen(self.d / "k.pem", "human:alice")  # never overwrite a key


class TestSandbox(unittest.TestCase):
    def test_probe_strong(self):
        r = sandbox.probe()
        self.assertEqual(r["level"], "strong", r)

    def test_keys_unreadable_inside(self):
        with tempfile.TemporaryDirectory() as d:
            secret = Path(d) / "keys"
            secret.mkdir()
            (secret / "approver.pem").write_text("SECRET")
            r = sandbox.run([sys.executable, "-I", "-c", f"import os;print(os.listdir({str(secret)!r}))"], hide=[secret],
                            timeout_s=30, cpu_s=10, mem_mb=512)
            # hidden (empty) or absent: either way the key material must not be readable
            self.assertNotIn("approver.pem", r["stdout"] + r["stderr"])
            self.assertIn(r["stdout"].strip(), ("[]", ""))


class TestCorpus(unittest.TestCase):
    def test_rights_and_training_exclusion(self):
        with tempfile.TemporaryDirectory() as d:
            reg = ExperienceRegistry(Path(d) / "e.jsonl")
            for s in corpus.SEED_SOURCES:
                corpus.add_source(reg, s)
            with self.assertRaises(ContractError):
                corpus.add_source(reg, {"id": "x", "title": "t", "license": "unknown", "uses": ["train"]})
            c, p = _ref("F02")
            g = bench.grade(c, p)
            corpus.add_creation(reg, "cr1", plan=p, ir_hash="h", artifacts={}, grade=g, author="model:seq", brief=c["brief"],
                                family=c["family"])
            st = corpus.corpus_stats(reg)
            self.assertEqual(st["train_eligible"], 0)
            pub = approval.keygen(Path(d) / "k.pem", "human:alice")
            trust = {"human:alice": pub["public_key"]}
            rec = next(r for r in reg.records() if r["id"] == "cr1")
            with self.assertRaises(ContractError):  # unsigned
                corpus.curate_for_training(reg, "cr1", approval={}, trust=trust, note="good cycle")
            sig = approval.sign(Path(d) / "k.pem", "human:alice", approval.curation_payload(rec["hash"], "approve_train", "good cycle"))
            corpus.curate_for_training(reg, "cr1", approval=sig, trust=trust, note="good cycle")
            self.assertEqual(corpus.corpus_stats(reg)["train_eligible"], 1)

    def test_blind_kit_and_ratings(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            files = {}
            for k in "ABC":
                files[k] = d / f"{k}.wav"
                files[k].write_bytes(k.encode() * 10)
            info = corpus.blind_kit(files, d / "kit", seed=1)
            self.assertEqual(info["n_pairs"], 3)
            sheet = list((d / "kit" / "for_raters" / "pairs.csv").read_text().splitlines())
            self.assertFalse(any(k in "".join(sheet[1:]).replace("left", "").replace("right", "") for k in ("A.wav",)))
            key = json.loads((d / "kit" / "KEY_DO_NOT_SHARE.json").read_text())
            hdr = sheet[0]
            rows = [r.split(",") for r in sheet[1:]]
            out = [hdr] + [",".join(r[:3] + ["left", "left", "tie", "r1", "yes"]) for r in rows]
            (d / "ratings.csv").write_text("\n".join(out) + "\n")
            reg = ExperienceRegistry(d / "e.jsonl")
            res = corpus.import_ratings(reg, d / "kit", d / "ratings.csv")
            self.assertEqual(res["ratings"], 3)
            self.assertEqual(len(key), 3)


class _Stub(http.server.BaseHTTPRequestHandler):
    plan = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send({"data": [{"id": "stub"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["response_format"]["type"] == "json_schema"
        self._send({"choices": [{"message": {"content": json.dumps(_Stub.plan)}}], "usage": {"prompt_tokens": 5, "completion_tokens": 7}})

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


class TestOpenAIAdapter(unittest.TestCase):
    def test_stub_roundtrip_and_gate(self):
        srv = http.server.HTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        mf = ModelManifest("stub", "external", "stub/stub@rev", "stub", "none", "MIT", None, "stub", "n/a", ["text"], {})
        be = OpenAICompatBackend(mf, f"http://127.0.0.1:{srv.server_port}/v1", "stub")
        be.load()
        _, _Stub.plan = _ref("F02")
        self.assertEqual(be.infer({"task": "plan_v2", "brief": "x"})["status"], "ok")
        self.assertEqual(be.health()["usage"]["completion"], 7)
        _Stub.plan = {"laws": [{"id": "x", "kind": "magic"}], "media": [], "routes": []}
        with self.assertRaises(ContractError):
            be.infer({"task": "plan_v2", "brief": "x"})
        srv.shutdown()

    def test_remote_requires_approval_and_templates_validate(self):
        mf = manifest_template("qwen3.8-27b")
        with self.assertRaises(ContractError):
            OpenAICompatBackend(mf, "https://api.example.com/v1", "m")
        manifest_template("nemotron-bolt-74b").validate()


if __name__ == "__main__":
    unittest.main()
