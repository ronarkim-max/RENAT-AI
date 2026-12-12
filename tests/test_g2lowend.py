"""G2-lowend tests: 1660S planner, calibration parser, trust-root safety, signed curation, UCR contract,
self-analysis/revision, CC0 dataset import, data export gate, studio security."""
import copy
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pc"))

from genesis import analyze, approval, bench, compute, corpus, datasets, ir, planners, tasks, ucr  # noqa: E402
from genesis.experience import ExperienceRegistry  # noqa: E402
from genesis.util import ContractError  # noqa: E402

# Never load sealed inputs just to collect unrelated contract tests.


class TestLowEndPlanner(unittest.TestCase):
    def test_fits(self):
        p = compute.plan_model("qwen3.5-4b", "Q4_K_M", ctx=16384)
        self.assertTrue(p["fits"] and p["placement"] == "fully on GPU" and p["gpu_gb"] < 5.2)
        self.assertFalse(compute.plan_model("qwen3.6-35b-a3b", "Q3_K_M")["fits"])   # 16 GB RAM limit
        self.assertIn("--n-cpu-moe", compute.plan_model("qwen3.6-35b-a3b", "IQ2_XXS")["flags"])
        self.assertIn("rest CPU", compute.plan_model("qwen3-14b", "Q4_K_M", ctx=4096)["placement"])
        self.assertLess(compute.qlora_vram_estimate(4.7)["est_vram_gb"], 6.0)
        self.assertGreater(compute.qlora_vram_estimate(9.7, hidden=4096)["est_vram_gb"], 6.0)
        self.assertFalse(compute.HARDWARE["gtx1660s-6g"]["bf16"])

    def test_calibration_parser(self):
        import calibrate
        sample = [{"n_prompt": 512, "n_gen": 0, "avg_ts": 610.2, "gpu_info": "GTX 1660 SUPER", "build_commit": "abc", "n_gpu_layers": 99,
                   "model_size": 2900000000}, {"n_prompt": 0, "n_gen": 128, "avg_ts": 61.7}]
        m = calibrate.parse(sample)
        self.assertEqual((m["decode_tok_s"], m["prompt_tok_s"], m["gpu"]), (61.7, 610.2, "GTX 1660 SUPER"))


class TestTrustRoot(unittest.TestCase):
    def test_rejects_agent_writable_and_loose(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "approvers.json"
            f.write_text('{"approvers": []}')
            self.assertIn("inside agent-writable area /tmp", " ".join(approval.trust_root_problems(f)))
            with self.assertRaises(ContractError):
                approval.load_trust_root(f)
        self.assertTrue(any("agent-writable" in x for x in approval.trust_root_problems(ROOT / "trust" / "approvers.json")))

    def test_accepts_pinned_private_root_and_detects_tamper(self):
        d = Path.home() / f".renat-test-{os.getpid()}"
        d.mkdir(mode=0o700)
        try:
            os.chmod(d, 0o700)
            f = d / "approvers.json"
            f.write_text('{"approvers": [{"approver_id": "human:a", "public_key": "AA=="}]}')
            os.chmod(f, 0o600)
            import hashlib
            os.environ["RENAT_TRUST_ROOT_SHA256"] = hashlib.sha256(f.read_bytes()).hexdigest()
            self.assertEqual(approval.load_trust_root(f), {"human:a": "AA=="})
            f.write_text('{"approvers": [{"approver_id": "agent:evil", "public_key": "AA=="}]}')
            with self.assertRaises(ContractError):
                approval.load_trust_root(f)
        finally:
            os.environ.pop("RENAT_TRUST_ROOT_SHA256", None)
            shutil.rmtree(d)


class TestSignedCuration(unittest.TestCase):
    def test_binding_and_replay(self):
        CASES, REFS, _ = bench.load_v2()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            reg = ExperienceRegistry(d / "e.jsonl")
            c, p = next((c, REFS[c["id"]]) for c in CASES if c["id"].startswith("F02"))
            for cid in ("a", "b"):
                corpus.add_creation(reg, cid, plan=p, ir_hash="h", artifacts={}, grade=bench.grade(c, p), author="model:x",
                                    brief=c["brief"], family=c["family"])
            pub = approval.keygen(d / "k.pem", "human:alice")
            trust = {"human:alice": pub["public_key"]}
            ha = next(r for r in reg.records() if r["id"] == "a")["hash"]
            sig = approval.sign(d / "k.pem", "human:alice", approval.curation_payload(ha, "approve_train", "ok"))
            with self.assertRaises(ContractError):  # signature for record a cannot curate record b
                corpus.curate_for_training(reg, "b", approval=sig, trust=trust, note="ok")
            with self.assertRaises(ContractError):  # note changed after signing
                corpus.curate_for_training(reg, "a", approval=sig, trust=trust, note="different")
            corpus.curate_for_training(reg, "a", approval=sig, trust=trust, note="ok")
            with self.assertRaises(ContractError):  # replay (also duplicate id)
                corpus.curate_for_training(reg, "a", approval=sig, trust=trust, note="ok")
            rej = approval.sign(d / "k.pem", "human:alice", approval.curation_payload(ha, "reject", "ok"))
            with self.assertRaises(ContractError):  # a reject decision cannot be used to approve
                corpus.curate_for_training(reg, "b", approval=rej, trust=trust, note="ok")


class TestUCR(unittest.TestCase):
    def test_roundtrip_schema_extensions_and_edits(self):
        w = ir.Work.create(tasks.build_rai("A", "video_step"))
        w.edit([{"op": "add", "path": "protected.-", "value": "nodes.audio.params.freq"}], "human")
        u = ucr.export(w)
        ucr.validate_schema(u, "work")
        u2 = copy.deepcopy(u)
        u2["table_layout"] = {"canvas": [1, 2]}             # Table-only field
        u2["objects"][0]["params"]["base"] = 0.7            # Table edited a param in the typed view
        doc, ext = ucr.import_(u2)
        self.assertEqual(ext["table_layout"], {"canvas": [1, 2]})
        self.assertEqual(doc["nodes"][u["objects"][0]["id"]]["params"]["base"], 0.7)
        doc0, _ = ucr.import_(u)
        self.assertEqual(ir.doc_hash(doc0), w.hash)
        txn = {"txn_id": "t", "base_revision": w.hash, "author": "model:x",
               "ops": [{"op": "set", "path": "nodes.audio.params.freq", "value": 1}]}
        ucr.validate_schema(txn, "edit")
        with self.assertRaises(ContractError):
            ucr.edit_transaction(w, txn)                    # protected range
        txn["author"] = "human:table-user"
        r = ucr.edit_transaction(w, txn)
        self.assertEqual(r["forward_diff"], ["nodes.audio.params.freq"])
        with self.assertRaises(ContractError):
            ucr.edit_transaction(w, txn)                    # stale base
        for c in ucr.CAPABILITIES:
            ucr.validate_schema(c, "capability")
        from genesis.world import execute
        rec = ucr.execution_record(w, execute(w.doc), {"a.wav": "x"})
        ucr.validate_schema(rec, "execution")


class TestSelfAnalysis(unittest.TestCase):
    def test_dead_law_detected_and_revised(self):
        CASES, REFS, _ = bench.load_v2()
        c, p = next((c, copy.deepcopy(REFS[c["id"]])) for c in CASES if c["id"].startswith("F02"))
        p["sources"] = [{"id": "k", "shape": "sine", "base": 0.0, "peak": 1.0, "hz": 0.5}]
        p["routes"] = [["k.out", "snd.density"], ["k.out", "lamp.intensity"]]
        rep = analyze.analyze(p)
        self.assertEqual(rep["dead_laws"], ["lv"])
        r = analyze.revise(p)
        self.assertGreater(r["quality"], rep["quality"])
        self.assertIn("reroute", " ".join(t["edit"] for t in r["trace"]))
        self.assertGreater(bench.grade(c, r["plan"])["causal"], bench.grade(c, p)["causal"])

    def test_studio_planner_valid(self):
        from genesis.compile import compile_plan
        for b in ("두 물질이 서로 다른 빠르기로 번지며 무늬가 자란다. 영상과 빛.", "clocks fall into step as sound and a 3D sculpture"):
            compile_plan(planners.studio_planner(b))


class TestDatasets(unittest.TestCase):
    def test_medium_and_import_and_export_gate(self):
        CASES, _, _ = bench.load_v2()
        self.assertEqual(datasets.classify_medium("Watercolour on paper"), [])
        self.assertEqual(sorted(datasets.classify_medium("Video, projection, colour and sound")), ["image", "sound"])
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.csv").write_text("id,accession_number,artist,title,year,medium,url\n1,T1,X,Glow,2001,\"Neon and motor\",u\n"
                                     "2,T2,Y,Field,1990,Oil paint on canvas,u\n", encoding="utf-8")
            reg = ExperienceRegistry(d / "e.jsonl")
            self.assertEqual(datasets.import_tate(d / "a.csv", reg, source_commit="abc")["kept_time_based"], 1)
            r = reg.records()[0]
            self.assertEqual((r["rights"]["license"], "train" in r["rights"]["uses"]), ("CC0-1.0", True))
            self.assertIn("images are NOT included", r["rights"]["note"])
            seeds = datasets.brief_seeds(reg, 3)
            st = datasets.data_engine(reg, planners.studio_planner, seeds, author="agent:test", revise_steps=1)
            self.assertEqual(st["valid"], 3)
            with self.assertRaises(ContractError):  # nothing curated → nothing exported
                datasets.export_training_jsonl(reg, d / "t.jsonl", [c["brief"] for c in CASES])
            cid = next(x["id"] for x in reg.records() if x["kind"] == "creation")
            h = next(x["hash"] for x in reg.records() if x["id"] == cid)
            pub = approval.keygen(d / "k.pem", "human:alice")
            sig = approval.sign(d / "k.pem", "human:alice", approval.curation_payload(h, "approve_train", ""))
            corpus.curate_for_training(reg, cid, approval=sig, trust={"human:alice": pub["public_key"]})
            out = datasets.export_training_jsonl(reg, d / "t.jsonl", [c["brief"] for c in CASES],
                                                  trust={"human:alice": pub["public_key"]})
            self.assertEqual(out["examples"], 1)
            row = json.loads((d / "t.jsonl").read_text().splitlines()[0])
            self.assertEqual([m["role"] for m in row["messages"]], ["system", "user", "assistant"])

    def test_principle_library_does_not_leak(self):
        CASES, _, _ = bench.load_v2()
        from genesis.plandsl import leak_check
        leak_check([t for v in datasets.PRINCIPLES.values() for t in v], [c["brief"] for c in CASES])


class TestStudio(unittest.TestCase):
    def test_endpoints_and_security(self):
        from genesis import studio
        from http.server import ThreadingHTTPServer
        with tempfile.TemporaryDirectory() as d:
            st = studio.Studio(d)
            srv = ThreadingHTTPServer(("127.0.0.1", 0), studio.make_handler(st))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{srv.server_port}"
            # The owner's live model may be serving on the default port.
            # Ask our own test server for a missing endpoint instead.
            local = next(m for m in st.models if m["id"] == "local-llm")
            local["url"] = base + "/unavailable"
            html = urllib.request.urlopen(base + "/").read().decode()
            tok = re.search(r'const TOKEN = "([^"]+)"', html).group(1)

            def post(path, body, t=tok):
                req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json", "X-RENAT-Token": t}, method="POST")
                try:
                    return 200, json.loads(urllib.request.urlopen(req, timeout=300).read())
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read())
            self.assertEqual(post("/api/plan", {"brief": "x"}, t="wrong")[0], 403)
            code, p = post("/api/plan", {"brief": "먹잇감이 늘면 사냥꾼이 불어난다. 소리와 빛."})
            self.assertEqual(code, 200)
            code, r = post("/api/render", {"plan": p["plan"], "brief": "eco"})
            self.assertEqual(code, 200)
            self.assertTrue((Path(d) / "works" / r["work_id"] / "mix.wav").exists())
            self.assertEqual(post("/api/model", {"id": "local-llm"})[0], 400)  # unreachable model → stays offline
            self.assertEqual(st.active, "offline-keyword")
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(urllib.request.Request(base + "/api/status", headers={"Host": "attacker.example"}))
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()


class TestStreamingTier(unittest.TestCase):
    def test_large_models_bracketed(self):
        for m in compute.LARGE:
            p = compute.plan_streaming(m, ssd_gbs=2.0)
            self.assertLessEqual(p["uniform"]["est_tok_s"], p["hot_experts"]["est_tok_s"])
            self.assertEqual(p["uniform"]["bottleneck"], "ssd")          # 16 GB RAM: all three need SSD streaming
            fast = compute.plan_streaming(m, ssd_gbs=6.0)["uniform"]["est_tok_s"]
            self.assertGreater(fast, p["uniform"]["est_tok_s"])          # faster SSD ⇒ faster, monotone
        r = compute.min_ram_for_residency("nemotron-3.5-bolt-74b-a9b-24gb")
        self.assertEqual(r["next_standard_size_gb"], 24)
        self.assertEqual(r["est_at_that_ram"]["bottleneck"], "ram")
        self.assertGreaterEqual(compute.min_ram_for_residency("edge0-145b-q3k")["next_standard_size_gb"], 48)
