"""CLI: `python -m genesis g0 [--out DIR]` runs the full G0 vertical; `replay WORK.json` re-executes."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__, compute, evaluate, experiment, oracle, tasks, train as T, world
from .experience import ExperienceRegistry
from .ir import Work
from .model import PLAN_LAWS, ModelManifest, RuleBackend, TinyPlannerBackend
from .nn import ARCH, TinyNet
from .release import ReleaseRegistry
from .util import ContractError, sha256_bytes, sha256_file, sha256_obj

ROOT = Path(__file__).resolve().parent.parent
PREREG = {"min_law_acc_gain": 0.10, "smooth_mae_margin": 0.05,
          "note": "registered before first training run (G0); bootstrap over cases, families listed separately"}


def output_hashes(res: dict) -> dict:
    return {k: sha256_bytes(np.ascontiguousarray(v).tobytes()) for k, v in sorted(res["outputs"].items())}


def cmd_replay(path: str) -> None:
    w = Work.load(path)  # verifies whole chain
    res = world.execute(w.doc)
    print(json.dumps({"work_hash": w.hash, "outputs": output_hashes(res)}))


def inventory() -> dict:
    man = json.loads((ROOT / "knowledge/manifest.json").read_text(encoding="utf-8"))
    checks = {p: sha256_file(ROOT / p) == h for p, h in man.items()}
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", str(ROOT), "branch", "--show-current"], capture_output=True, text=True).stdout.strip()
    return {"git_head": head, "branch": branch, "knowledge_manifest_ok": checks,
            "fixtures": {p.name: sha256_file(p) for p in sorted((ROOT / "research/fixtures").glob("*")) if p.is_file()}}


def g0(out: Path, steps: int) -> dict:
    t_start = time.time()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rep: dict = {"genesis": __version__, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    env = compute.measure()
    rep["compute"] = {"measured": env, "profile": compute.select_profile(env)}
    rep["inventory"] = inventory()

    # ---- Experience: one registry, derived training manifest
    reg = ExperienceRegistry(out / "experience.jsonl")
    for split in ("train", "dev"):
        for i, c in enumerate(oracle.cases(split)):
            reg.append({"id": f"oracle-{split}-{i}", "kind": "evidence", "origin": "oracle", "task": c["intent"],
                        "principle": c["target"]["law_kind"], "family": c["family"], "split": split,
                        "target": c["target"], "rights": {"license": "self-generated", "consent": True},
                        "verification": {"status": "passed", "by": "oracle-construction"}})
    reg.append({"id": "dream-0", "kind": "dream", "origin": "dream", "task": "경쟁 법칙에 피드백 루프를 추가하면?",
                "family": "dream", "split": "train", "rights": {"license": "self-generated", "consent": True},
                "verification": {"status": "unverified"}})
    reg.append({"id": "modelout-0", "kind": "evidence", "origin": "model_output", "task": "model generated brief",
                "family": "tpl-T1", "split": "train", "rights": {"license": "self-generated", "consent": True},
                "verification": {"status": "passed", "by": "none"}})
    manifest = reg.training_manifest()
    included = set(manifest["records"])
    recs = reg.records()
    train_cases = [{"intent": r["task"], "target": r["target"], "family": r["family"]} for r in recs
                   if r["hash"] in included]
    dev_cases = [{"intent": r["task"], "target": r["target"], "family": r["family"]} for r in recs
                 if r["split"] == "dev" and r["kind"] == "evidence"]
    rep["experience"] = {"records": reg.verify(), "train_included": len(train_cases), "excluded": manifest["excluded"],
                         "manifest_hash": manifest["manifest_hash"],
                         "content_hash": manifest["content_hash"], "leak_audit": reg.leak_audit()}

    # ---- Locked evaluation (write-once)
    for name, split in (("plan-rai-v1", "locked"), ("plan-rai-probe-v1", "probe")):
        if not (evaluate.EVAL_ROOT / name / "LOCK.json").exists():
            evaluate.lock_eval(name, oracle.cases(split), PREREG, locked_by="agent:claude-genesis-g0")
    locked, lock = evaluate.load_locked("plan-rai-v1")
    probe, _ = evaluate.load_locked("plan-rai-probe-v1")
    rep["locked_eval"] = {"name": lock["name"], "n": lock["n"], "cases_sha256": lock["cases_sha256"],
                          "evaluator_sha256": lock["evaluator_sha256"], "human_review": lock["human_review"]}

    # ---- Training path: smoke, then the run
    rep["train_smoke"] = T.smoke(train_cases, out / "smoke")
    X, y, r = T.arrays(train_cases)
    net = TinyNet(len(PLAN_LAWS), 1, seed=0)
    t0 = time.perf_counter()
    log = T.train(net, X, y, r, steps, seed=0, log_every=50)
    train_s = time.perf_counter() - t0
    ckpt = out / "genesis-tiny-0001.npz"
    meta = {"data_content_hash": manifest["content_hash"], "data_hash": T.data_hash(train_cases), "steps": steps}
    w_hash = net.save(ckpt, meta)
    mf = ModelManifest("renat-genesis-tiny-0001", "self-initialized", None, ARCH, "hashed-char-ngram-1024",
                       "self-generated (RENAT)", w_hash, "numpy " + np.__version__, "float64", ["text"],
                       {"ram_mb": round(sum(v.nbytes for v in net.p.values()) * 3 / 1e6, 2), "gpu": None},
                       data_manifest=manifest["content_hash"],
                       notes="G0 pipeline-proof model on self-generated oracle task; not a creativity claim")
    mf.validate()
    rep["training"] = {"steps": steps, "seconds": round(train_s, 2), "first": log[0], "last": log[-1],
                       "checkpoint_sha256": w_hash, "param_sha256": net.param_hash(), "manifest": mf.to_dict()}

    # ---- Evaluation: same cases, same task, rule baseline vs trained
    rule, tiny = RuleBackend(), TinyPlannerBackend(TinyNet.load(ckpt, expect_sha256=w_hash), mf)
    rule.load()
    tiny.load()
    ev = {}
    for nm, cs in (("dev", dev_cases), ("locked", locked), ("probe", probe)):
        sr, st = evaluate.score(rule, cs), evaluate.score(tiny, cs)
        ev[nm] = {"rule": evaluate.public(sr), "tiny": evaluate.public(st),
                  "comparison": evaluate.compare(st, sr, lock["prereg"])}
    ev["latency"] = {"rule": rule.health(), "tiny": tiny.health()}
    rep["evaluation"] = ev

    # ---- Release: candidate only. Promotion needs human approval (never automatic).
    rel = ReleaseRegistry(out / "releases.json")
    rel.register_candidate(mf.model_id, ckpt, mf.to_dict(), {"locked": ev["locked"]["comparison"]}, parent=None,
                           rights_gate=True)
    try:
        rel.promote(mf.model_id, comparison=ev["locked"]["comparison"], approval=None)
        auto = "PROMOTED (bug)"
    except ContractError as e:
        auto = f"refused: {e}"
    rep["release"] = {"candidate": mf.model_id, "active": rel.active, "auto_promotion_attempt": auto}

    # ---- Creative World: RAI-R001 A/B/C
    rai = {}
    for c in "ABC":
        for s in tasks.SCENARIOS:
            doc = tasks.build_rai(c, s)
            res = world.execute(doc)
            rai[f"{c}/{s}"] = tasks.rai_metrics(res, s)
            if s == "video_ramp":
                rai[f"{c}/{s}"]["artifacts"] = world.render_artifacts(res, doc, out / "media" / f"rai-{c}")
    A, B, C = rai["A/video_ramp"], rai["B/video_ramp"], rai["C/video_ramp"]
    rep["rai_r001"] = {"runs": rai, "criteria": {
        "sum_never_exceeds_budget": all(v["max_share_sum"] <= 1 + 1e-9 for k, v in rai.items() if not k.startswith("C")),
        "A_cross_effect_audio_drops": A["audio_grains_per_s_last_q"] < A["audio_grains_per_s_first_q"] * 0.75,
        "B_no_cross_effect": abs(B["share_a_delta"]) < 1e-9,
        "C_ignores_demand": abs(C["video_spawn_last_q"] - C["video_spawn_first_q"]) < 2.0,
        "step_latency_matches_tau_ln10": bool(abs(rai["A/video_step"]["response_latency_s"] - 0.1 * np.log(10)) < 0.02),
        "blind_aesthetic_eval": "NOT RUN — requires human raters"}}

    # ---- Intelligence Core → World: planner output drives the IR
    intent = "I want sound and image that fight over scarcity and change abruptly"
    plan = tiny.infer({"task": "plan_rai", "intent": intent})["plan"]
    inv = {v: k for k, v in tasks.CONDITIONS.items()}
    doc = tasks.build_rai(inv[plan["law_kind"]], "video_step", smoothing_s=plan["smoothing_s"], intent=intent)
    res = world.execute(doc)
    rep["planned_work"] = {"intent": intent, "plan": plan, "rule_plan": rule.infer({"task": "plan_rai", "intent": intent})["plan"],
                           "metrics": tasks.rai_metrics(res, "video_step")}

    # ---- UCE-002 physical chain + counterfactual
    phys = world.execute(tasks.build_uce002())
    try:
        world.execute(tasks.build_uce002(cp=0.9))
        betz = "accepted (bug)"
    except ContractError as e:
        betz = f"refused: {e}"
    art = world.execute(tasks.build_uce002(cp=0.9, mode="artistic"))
    still = world.execute(tasks.build_uce002(seed=3, cp=0.35))
    world.render_artifacts(phys, tasks.build_uce002(), out / "media" / "uce002")
    pm = tasks.uce002_metrics(phys)
    rep["uce_002"] = {"physical": pm, "physical_cp_0.9": betz, "artistic_cp_0.9": tasks.uce002_metrics(art),
                      "deterministic_rerun": output_hashes(phys) == output_hashes(still),
                      "energy_within_betz": pm["efficiency"] <= 16 / 27}

    # ---- Edit round trip (UCE-004 mini): protection, undo/redo, chain, separate-process replay
    wk = Work.create(tasks.build_rai("A", "video_step"))
    wk.edit([{"op": "add", "path": "protected.-", "value": "nodes.audio.params.freq"}], "human")
    edits = {}
    try:
        wk.edit([{"op": "set", "path": "nodes.audio.params.freq", "value": 880}], "model:renat-genesis-tiny-0001")
        edits["model_edit_protected"] = "accepted (bug)"
    except ContractError as e:
        edits["model_edit_protected"] = f"refused: {e}"
    try:
        wk.edit([{"op": "remove", "path": "protected.0"}], "model:renat-genesis-tiny-0001")
        edits["model_unprotect"] = "accepted (bug)"
    except ContractError as e:
        edits["model_unprotect"] = f"refused: {e}"
    wk.edit([{"op": "set", "path": "laws.alloc.params.smoothing_s", "value": 0.3}], "model:renat-genesis-tiny-0001")
    h_model = wk.hash
    wk.edit([{"op": "set", "path": "nodes.audio.params.freq", "value": 220}], "human")
    edits["diff_last"] = wk.diff(2, 3)
    wk.undo()
    edits["undo_ok"] = wk.hash == h_model
    wk.redo()
    wk_path = out / "work-edit-roundtrip.json"
    wk.save(wk_path)
    in_proc = output_hashes(world.execute(wk.doc))
    proc = subprocess.run([sys.executable, "-m", "genesis", "replay", str(wk_path)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)
    other = json.loads(proc.stdout.strip().splitlines()[-1])
    edits["revisions"] = len(wk.revisions)
    edits["separate_process_replay_equal"] = other["outputs"] == in_proc and other["work_hash"] == wk.hash
    rep["edit_roundtrip"] = edits

    # ---- Bounded research experiment (evaluator protected, cannot promote)
    trp, dvp = out / "exp_train.jsonl", out / "exp_dev.jsonl"
    trp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in train_cases), encoding="utf-8")
    dvp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in dev_cases), encoding="utf-8")
    cand = ROOT / "genesis/candidates/hidden_width.py"
    protected = [evaluate.EVAL_ROOT / n / f for n in ("plan-rai-v1", "plan-rai-probe-v1")
                 for f in ("cases.jsonl", "LOCK.json")] + evaluate.EVALUATOR_FILES
    base_run = json.loads(subprocess.run([sys.executable, str(cand), str(trp), str(dvp), "64", "150"],
                                         env={"RENAT_SANDBOX": "1", "PATH": "/usr/bin:/bin"}, capture_output=True,
                                         text=True, timeout=600).stdout.strip().splitlines()[-1])
    exp = experiment.run_experiment(exp_id="H-G0-01", hypothesis="hidden 128 > 64 on dev law_acc at 150 steps",
                                    baseline=base_run, argv=[str(cand), str(trp), str(dvp), "128", "150"],
                                    budget_s=600, protected=protected, registry=reg,
                                    code_hash=experiment.code_hash_of([cand]))
    rep["experiment"] = {k: exp[k] for k in ("id", "task", "baseline", "observation", "decision", "failure")}
    rep["experience"]["records_final"] = reg.verify()
    rep["seconds_total"] = round(time.time() - t_start, 1)
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return rep


def cmd_bench(a) -> dict:
    from . import bench, planners
    cases, refs, lock = bench.load_v2()
    if a.planner == "null":
        pl = planners.null_planner
    elif a.planner == "keyword":
        pl = planners.keyword_planner
    elif a.planner == "reference":
        by_brief = {c["brief"]: refs[c["id"]] for c in cases}
        pl = by_brief.__getitem__
    elif a.planner == "seq":
        from . import plandsl, seq
        params, cfg, vocab, _ = seq.load_params(a.checkpoint, a.sha256)
        sp = seq.SeqPlanner(params, cfg, vocab)
        outs = dict(zip([c["brief"] for c in cases], sp.generate_batch([c["brief"] for c in cases])))
        pl = lambda b: plandsl.from_tokens(outs[b])  # noqa: E731
    elif a.planner in ("openai", "cli"):
        from .backends import OpenAICompatBackend, manifest_template
        if a.planner == "cli":  # frontier comparison through a subscription CLI (genesis.frontier)
            from .frontier import CLIBackend
            be = CLIBackend(a.cli, a.cli_model, a.cli_effort)
        else:
            be = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, allow_remote=a.allow_remote,
                                     chat_template_kwargs={"enable_thinking": False} if a.no_think else None,
                                     max_tokens=a.max_tokens)
        be.load()
        be.typed_dag = getattr(a, "typed_dag", False)
        be.typed_cycle = getattr(a, "typed_cycle", False)
        be.typed_lite = getattr(a, "typed_lite", False)
        pl = be.planner(rules=a.rules, repair=a.repair, schema=not a.no_schema, typed=getattr(a, "typed", False), cps=getattr(a, "cps", False))
    else:
        raise SystemExit(f"unknown planner {a.planner}")
    t_bench = time.perf_counter()
    grader_exceptions = []

    def run_guarded(planner, cs):
        """bench.run per case, but a grader exception on one case (locked-grader robustness gap, e.g.
        'object too deep' in envelopes) is recorded as an invalid 0-score row instead of aborting the run."""
        out = []

        def budgeted(brief):  # harness compute budget (12-12): a plan whose gray_scott grid would take hours or
            plan = planner(brief)  # exhaust RAM (size^2 x steps x frames) is refused before the grader executes it
            for lw in (plan or {}).get("laws", []):
                if lw.get("kind") == "gray_scott":
                    pr = lw.get("params") or {}
                    try:
                        n, st = float(pr.get("size", 64)), float(pr.get("steps_per_frame", 12))
                    except (TypeError, ValueError):
                        continue
                    if n * n * st * 300 > 4e9 or n * n * 300 * 4 > 1.5e9:
                        from .util import ContractError
                        raise ContractError(f"compute budget: gray_scott size {n:g} x steps {st:g} exceeds the harness budget")
            return plan
        for c in cs:
            try:
                out += bench.run(budgeted, [c])
            except Exception as e:  # noqa: BLE001
                row = dict(bench.grade(c, None), error=f"grader: {type(e).__name__}: {e}"[:300])
                grader_exceptions.append(c["id"])
                out.append(row)
        return out
    rows = run_guarded(pl, cases)
    rep = {"bench": lock["name"], "grader_sha256": lock["grader_sha256"], "planner": a.planner,
           "summary": bench.summarize(rows), "rows": rows, "wall_s": round(time.perf_counter() - t_bench, 1),
           "grader_exceptions": grader_exceptions}
    if a.planner in ("openai", "cli"):
        rep["conditions"] = {"model": a.model, "thinking": not a.no_think, "schema": not a.no_schema,
                             "rules": a.rules, "repair": a.repair, "max_tokens": a.max_tokens}
        rep["backend"] = {"cli_calls": getattr(be, "calls_log", None), "usage": be.usage, "calls": be.calls, "repair_log": be.repair_log, "typed_log": getattr(be, "typed_log", None), "cps_log": getattr(be, "cps_log", None),
                          "latency_ms_p50": sorted(be.latency_ms)[len(be.latency_ms) // 2] if be.latency_ms else None}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(rep["summary"], ensure_ascii=False))
    return rep


def main(argv=None):
    import sys as _sys
    _argv = list(_sys.argv[1:] if argv is None else argv)
    if _argv[:1] == ["table"]:  # Renat Table V2 link (LCE-01): inspect / propose
        from .table_link import cli as _table_cli
        return _table_cli(_argv[1:])
    ap = argparse.ArgumentParser(prog="genesis")
    ap.add_argument("--lora", default=None, help="per-request LoRA scales for llama-server, e.g. 0:1,1:0 (adapter routing)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("g0")
    g.add_argument("--out", default=str(ROOT / "var" / "g0"))
    g.add_argument("--steps", type=int, default=400)
    rp = sub.add_parser("replay")
    rp.add_argument("work")
    b = sub.add_parser("bench", help="Creative Bench V2 (execution-graded)")
    b.add_argument("--planner", default="keyword", choices=["null", "keyword", "reference", "seq", "openai", "cli"])
    b.add_argument("--checkpoint")
    b.add_argument("--sha256")
    b.add_argument("--url", default="http://127.0.0.1:8080/v1")
    b.add_argument("--model", default="local")
    b.add_argument("--no-think", action="store_true", help="send chat_template_kwargs.enable_thinking=false")
    b.add_argument("--rules", action="store_true", help="openai planner: append generic plan rules (condition D)")
    b.add_argument("--repair", type=int, default=0, help="openai planner: repairs from IR gate + dry run (condition E)")
    b.add_argument("--cli", choices=["claude", "codex"], help="frontier CLI backend (subscription auth, no API billing)")
    b.add_argument("--cli-model")
    b.add_argument("--cli-effort")
    b.add_argument("--cps", action="store_true", help="openai planner: compact plan surface + GBNF (condition C)")
    b.add_argument("--typed-lite", action="store_true", help="with --typed: stage 2 sees the brief and the node declarations only (Tl)")
    b.add_argument("--typed-cycle", action="store_true", help="with --typed: up to 2 re-decodes with cycle-closing choices removed (Tc)")
    b.add_argument("--typed-dag", action="store_true", help="with --typed: declaration-order (acyclic) wiring enums (condition T2)")
    b.add_argument("--typed", action="store_true", help="openai planner: type-constrained wiring stage on invalid plans (condition T)")
    b.add_argument("--no-schema", action="store_true", help="openai planner: no constrained decoding (condition C off)")
    b.add_argument("--max-tokens", type=int, default=1200, help="openai planner: output token budget (thinking shares it)")
    b.add_argument("--manifest", default="qwen3.8-27b")
    b.add_argument("--allow-remote", action="store_true")
    b.add_argument("--out")
    r = sub.add_parser("rft-sample", help="FC-02 T1: student samples on dev families, graded by the execution oracle")
    r.add_argument("--url", default="http://127.0.0.1:8080/v1")
    r.add_argument("--model", default="local")
    r.add_argument("--k", type=int, default=8)
    r.add_argument("--temperature", type=float, default=0.8)
    r.add_argument("--rules", action="store_true")
    r.add_argument("--no-think", action="store_true")
    r.add_argument("--max-tokens", type=int, default=1200)
    r.add_argument("--only", default="", help="comma-separated family prefixes")
    r.add_argument("--cases", default="", help="comma-separated case ids")
    r.add_argument("--typed", action="store_true", help="sample through the typed wiring harness (condition T); output is model+harness")
    r.add_argument("--min-variant", type=int, default=0, help="only briefs with variant index >= this (A1 extra briefs: 2)")
    r.add_argument("--train-only", action="store_true", help="skip held-out families")
    r.add_argument("--repair", type=int, default=0, help="student self-repair from IR gate + dry run (no grader signal)")
    r.add_argument("--manifest", default="qwen3.8-27b")
    r.add_argument("--out", required=True)
    rs = sub.add_parser("rft-select", help="FC-02 T1: best verified sample per dev case -> chat SFT rows")
    rs.add_argument("--samples", required=True, nargs="+")
    rs.add_argument("--threshold", type=float, default=0.6)
    rs.add_argument("--per-case", type=int, default=1)
    rs.add_argument("--rules", action="store_true", help="system prompt with generic plan rules (condition D)")
    rs.add_argument("--out", required=True)
    re_ = sub.add_parser("rft-eval", help="FC-02 T1: held-out dev families (oracle) + general forgetting probe")
    re_.add_argument("--url", default="http://127.0.0.1:8080/v1")
    re_.add_argument("--model", default="local")
    re_.add_argument("--rules", action="store_true")
    re_.add_argument("--no-think", action="store_true")
    re_.add_argument("--manifest", default="qwen3.8-27b")
    re_.add_argument("--out", required=True)
    re_.add_argument("--probe-v2", action="store_true", help="also run the 120-item forgetting probe v2")
    re_.add_argument("--probe-only", action="store_true", help="skip the held-out dev cases")
    cu = sub.add_parser("curriculum", help="FC-02 T1b: oracle-verified procedural (brief, plan) pairs from the IR spec")
    cu.add_argument("--n", type=int, default=500)
    cu.add_argument("--seed", type=int, default=0)
    cu.add_argument("--rules", action="store_true")
    cu.add_argument("--out", required=True, help="training rows JSONL; raw samples go to <out>.samples.jsonl")
    le = sub.add_parser("law-eval", help="T3: model proposes new laws for held-out behaviour targets, verified by the oracle")
    le.add_argument("--url", default="http://127.0.0.1:8080/v1")
    le.add_argument("--model", default="local")
    le.add_argument("--targets", required=True)
    le.add_argument("--n", type=int, default=60)
    le.add_argument("--no-think", action="store_true")
    le.add_argument("--manifest", default="qwen3.8-27b")
    le.add_argument("--grammar", action="store_true", help="baseline: constrain decoding to the bounded form (llama.cpp GBNF)")
    le.add_argument("--grammar-version", type=int, default=2, choices=[2, 3], help="3 = with frac/sign (adopted by experience)")
    le.add_argument("--repair", type=int, default=0, help="revisions allowed after the first attempt, with the oracle's observation")
    le.add_argument("--cli", choices=["claude", "codex"], help="frontier CLI backend (subscription auth, no API billing)")
    le.add_argument("--cli-model")
    le.add_argument("--cli-effort")
    le.add_argument("--out", required=True)
    oe = sub.add_parser("obs-edit", help="observation-format experiment: Table edits from full content (F) or digest (G)")
    oe.add_argument("--url", default="http://127.0.0.1:8080/v1")
    oe.add_argument("--model", default="local")
    oe.add_argument("--task-dir", required=True)
    oe.add_argument("--cond", required=True, choices=["F", "G"])
    oe.add_argument("--no-think", action="store_true")
    oe.add_argument("--manifest", default="qwen3.8-27b")
    oe.add_argument("--cli", choices=["claude", "codex"], help="frontier CLI backend (subscription auth, no API billing)")
    oe.add_argument("--cli-model")
    oe.add_argument("--cli-effort")
    oe.add_argument("--out", required=True)
    pe = sub.add_parser("percept-eval", help="S-PERCEPT: perception of synthetic clips with known structure (text digest / spectrogram image / both)")
    pe.add_argument("--url", default="http://127.0.0.1:8080/v1")
    pe.add_argument("--model", default="local")
    pe.add_argument("--items", required=True, help="directory written by scripts/percept_build.py")
    pe.add_argument("--cond", required=True, choices=["text", "image", "both", "audio", "audio+text"])
    pe.add_argument("--no-think", action="store_true")
    pe.add_argument("--manifest", default="qwen3.8-27b")
    pe.add_argument("--out", required=True)
    ce = sub.add_parser("causal-eval", help="S-CAUSAL: pick the edit that causes a wanted change (truth: Table-rendered causal map)")
    ce.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ce.add_argument("--model", default="local")
    ce.add_argument("--items", required=True, help="items.json written by scripts/causal_items.py")
    ce.add_argument("--cond", required=True, choices=["graph", "map"])
    ce.add_argument("--no-think", action="store_true")
    ce.add_argument("--manifest", default="qwen3.8-27b")
    ce.add_argument("--out", required=True)
    li = sub.add_parser("law-invent", help="TC-01 adopted invention search (v3: Stitch + optional model seeds + optional int8 scorer)")
    li.add_argument("--budget", type=int, default=15000)
    li.add_argument("--seed", type=int, default=0)
    li.add_argument("--version", type=int, default=3, choices=[2, 3])
    li.add_argument("--proposals", help="law-sample JSONL whose grammatical answers seed the search")
    li.add_argument("--no-stitch", action="store_true")
    li.add_argument("--scorer", action="store_true")
    li.add_argument("--out", required=True)
    al = sub.add_parser("art-loop", help="A2 pilot: critique->edit loop on a real Table work (conditions A, B, C)")
    al.add_argument("--condition", required=True, choices=["A", "B", "C"])
    al.add_argument("--base", help="Table work directory to copy")
    al.add_argument("--out", required=True)
    al.add_argument("--critic-only", help="messages JSON prepared elsewhere (renders made where the Table engine runs): write the critique to --out")
    al.add_argument("--rounds", type=int, default=3)
    al.add_argument("--table-dir", help="Renat Table source (sets RENAT_TABLE_DIR)")
    al.add_argument("--ckpt", help="optional Audiobox Aesthetics checkpoint for the sensory digest")
    al.add_argument("--intent", default="")
    al.add_argument("--intent-file", help="intent text from a file (runner arguments cannot carry spaces)")
    al.add_argument("--url", default="http://127.0.0.1:8080/v1")
    al.add_argument("--model", default="local")
    al.add_argument("--no-think", action="store_true")
    al.add_argument("--manifest", default="qwen3.8-27b")
    al.add_argument("--cli", choices=["claude", "codex"])
    al.add_argument("--cli-model")
    al.add_argument("--cli-effort")
    fp = sub.add_parser("frontier-probe", help="which frontier CLIs exist and how they are signed in; --smoke makes one tiny call each")
    fp.add_argument("--smoke", action="store_true")
    fp.add_argument("--claude-model", default="opus")
    fp.add_argument("--codex-model", default="gpt-6.3-astra")
    fl = sub.add_parser("frontier-launch", help="start a frontier run (bench/law-eval/obs-edit with --cli) detached, so the GPU queue is not blocked")
    fl.add_argument("--log", required=True)
    fl.add_argument("rest", nargs=argparse.REMAINDER)
    ls_ = sub.add_parser("law-sample", help="T3 loop: free proposals from training-split prompts (seeds for the invention search)")
    ls_.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ls_.add_argument("--model", default="local")
    ls_.add_argument("--prompts", required=True, help="JSONL rows (chat format); the user turn is the prompt")
    ls_.add_argument("--n", type=int, default=300)
    ls_.add_argument("--seed", type=int, default=0)
    ls_.add_argument("--temperature", type=float, default=0.8)
    ls_.add_argument("--vs", type=int, default=0, help="Verbalized Sampling: laws per call (0 = off)")
    ls_.add_argument("--no-think", action="store_true")
    ls_.add_argument("--manifest", default="qwen3.8-27b")
    ls_.add_argument("--grammar-version", type=int, default=2, choices=[2, 3])
    ls_.add_argument("--grammar", action="store_true")
    ls_.add_argument("--out", required=True)
    rg = sub.add_parser("replay-gen", help="T1e: base model's own greedy answers on general prompts -> self-distillation replay rows")
    rg.add_argument("--url", default="http://127.0.0.1:8080/v1")
    rg.add_argument("--model", default="local")
    rg.add_argument("--n", type=int, default=160)
    rg.add_argument("--seed", type=int, default=7)
    rg.add_argument("--no-think", action="store_true")
    rg.add_argument("--manifest", default="qwen3.8-27b")
    rg.add_argument("--out", required=True)
    k = sub.add_parser("keygen", help="HUMAN ONLY: create an approver key on your own machine")
    k.add_argument("--out", required=True)
    k.add_argument("--id", required=True)
    sg = sub.add_parser("approve", help="HUMAN ONLY: sign a promotion for a registered candidate")
    sg.add_argument("--registry", required=True)
    sg.add_argument("--release", required=True)
    sg.add_argument("--key", required=True)
    sg.add_argument("--id", required=True)
    sg.add_argument("--comparison", required=True, help="JSON file of the comparison report being approved")
    sg.add_argument("--out", required=True)
    sub.add_parser("probe-sandbox")
    stp = sub.add_parser("studio", help="RENAT Studio — standalone creative runtime (127.0.0.1)")
    stp.add_argument("--workspace", default="~/.renat/studio")
    stp.add_argument("--port", type=int, default=7860)
    stp.add_argument("--allow-remote", action="store_true")
    stp.add_argument("--open", action="store_true")
    pc = sub.add_parser("pc-plan", help="low-end hardware plan (default gtx1660s-6g)")
    pc.add_argument("--hw", default="gtx1660s-6g")
    pc.add_argument("--model")
    pc.add_argument("--quant", default="Q4_K_M")
    pc.add_argument("--ctx", type=int, default=8192)
    pc.add_argument("--gguf", default="model.gguf")
    lc = sub.add_parser("lce-check", help="LCE-01 module conformance on shared fixtures (or given module dirs)")
    lc.add_argument("dirs", nargs="*")
    lc.add_argument("--out")
    lc.add_argument("--allow-unisolated", action="store_true", help="first-party modules only; report says isolation=none")
    gr = sub.add_parser("grade", help="trusted grader for an untrusted plans file")
    gr.add_argument("--plans", required=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--lora" in argv[1:]:  # also accepted after the subcommand (the PC runner puts the subcommand first)
        i = argv.index("--lora", 1)
        argv = ["--lora", argv[i + 1]] + argv[:i] + argv[i + 2:]
    a = ap.parse_args(argv)
    if a.lora is not None:
        import os
        os.environ["RENAT_LORA"] = a.lora
    if a.cmd == "replay":
        cmd_replay(a.work)
    elif a.cmd == "bench":
        cmd_bench(a)
    elif a.cmd == "keygen":
        from . import approval
        print(json.dumps(approval.keygen(a.out, a.id)))
    elif a.cmd == "approve":
        from . import approval
        rec = ReleaseRegistry(a.registry).get(a.release)
        comp = json.loads(Path(a.comparison).read_text())
        signed = approval.sign(a.key, a.id, approval.payload(a.release, rec["checkpoint_sha256"], comp))
        Path(a.out).write_text(json.dumps(signed, indent=1))
        print(json.dumps({"written": a.out, "expires_at": signed["payload"]["expires_at"]}))
    elif a.cmd == "studio":
        from . import studio
        studio.serve(a.workspace, a.port, a.allow_remote, a.open)
    elif a.cmd == "pc-plan":
        if a.model:
            p = compute.plan_model(a.model, a.quant, a.hw, a.ctx)
            flags = " ".join(x if x != "<sweep>" else ("24" if "moe" in " ".join(p["flags"]) else "28") for x in p["flags"])
            p["llama_server"] = f"llama-server -m {a.gguf} -c {a.ctx} {flags} --host 127.0.0.1 --port 8080 --jinja"
            p["sweep_hint"] = "replace the swept value: run llama-bench over it and keep the fastest that loads"
            print(json.dumps(p, indent=1))
        else:
            print(json.dumps({"hardware": compute.HARDWARE[a.hw], "shortlist": compute.lowend_shortlist(a.hw)}, indent=1))
    elif a.cmd == "grade":
        from . import evalproc
        r = evalproc.grade_plans_file(a.plans)
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}, ensure_ascii=False))
    elif a.cmd == "lce-check":
        from . import modules
        dirs = [Path(x) for x in a.dirs] or sorted(d for d in modules.FIXTURES.iterdir() if (d / "fixture.json").exists())
        reps = [modules.conformance(d, allow_unisolated=a.allow_unisolated) for d in dirs]
        summary = {"lce": modules.LCE_VERSION, "passed": all(r["passed"] for r in reps),
                   "fixtures": {r["fixture"]: r["passed"] for r in reps}}
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(reps, indent=1, ensure_ascii=False), "utf-8")
        print(json.dumps(summary))
    elif a.cmd == "rft-sample":
        from . import rft
        from .backends import OpenAICompatBackend, manifest_template
        cases = rft.dev_cases()
        if a.only:
            cases = [c for c in cases if any(c["family"].startswith(x) for x in a.only.split(","))]
        if a.cases:
            cases = [c for c in cases if c["id"] in a.cases.split(",")]
        if a.min_variant:
            cases = [c for c in cases if int(c["id"].rsplit("-v", 1)[1]) >= a.min_variant]
        if a.train_only:
            cases = [c for c in cases if c["family"] not in rft.HELDOUT_FAMILIES]
        print(json.dumps(rft.check_disjoint(cases)))
        be = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, temperature=a.temperature, max_tokens=a.max_tokens,
                                 chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
        be.load()
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        rows = rft.sample(be, cases, a.k, rules=a.rules, out_path=Path(a.out), repair=a.repair, typed=a.typed)
        print(json.dumps({"samples": len(rows), "valid": sum(r["grade"]["valid"] for r in rows),
                          "mean_score": round(sum(r["grade"]["score"] or 0 for r in rows) / max(1, len(rows)), 4), "usage": be.usage}))
    elif a.cmd == "rft-eval":
        from . import rft
        from .backends import OpenAICompatBackend, manifest_template
        be = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, temperature=0.0, max_tokens=1200,
                                 chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
        be.load()
        rep = {"heldout": None if a.probe_only else rft.eval_heldout(be, rules=a.rules),
               "general": rft.eval_general(be, rft.general_probe()),
               "heldout_families": list(rft.HELDOUT_FAMILIES), "rules": a.rules}
        if a.probe_v2:
            rep["general_v2"] = rft.eval_general(be, rft.general_probe_v2())
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), "utf-8")
        print(json.dumps({"heldout_score": rep["heldout"] and rep["heldout"]["score"],
                          "heldout_valid": rep["heldout"] and rep["heldout"]["valid_rate"], "general_acc": rep["general"]["accuracy"],
                          "general_v2_acc": rep.get("general_v2", {}).get("accuracy")}))
    elif a.cmd == "curriculum":
        from . import curriculum
        from .backends import SYSTEM, OpenAICompatBackend
        from .util import sha256_file
        smp = curriculum.generate(a.n, seed=a.seed)
        rows = curriculum.to_rows(smp, SYSTEM + (OpenAICompatBackend.PLAN_RULES if a.rules else ""))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out + ".samples.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in smp), "utf-8")
        Path(a.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), "utf-8")
        import collections
        print(json.dumps({"rows": len(rows), "sha256": sha256_file(a.out), "families": len({x["family"] for x in smp}),
                          "props": collections.Counter(x["prop"]["type"] for x in smp),
                          "principles": collections.Counter(p for x in smp for p in x["principles"])}))
    elif a.cmd == "law-eval":
        from . import law_task
        from .backends import OpenAICompatBackend, manifest_template
        if getattr(a, "cli", None):
            from .frontier import CLIBackend
            be = CLIBackend(a.cli, a.cli_model, a.cli_effort)
        else:
            be = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, temperature=0.0, max_tokens=600,
                                     chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
        be.load()
        targets = [json.loads(x) for x in Path(a.targets).read_text("utf-8").splitlines() if x.strip()]
        rep = law_task.run_eval(be, targets, a.n, grammar=a.grammar, version=a.grammar_version, repair=a.repair)
        rep["grammar_constrained"] = a.grammar
        rep["grammar_version"] = a.grammar_version
        rep["cli_calls"] = getattr(be, "calls_log", None)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), "utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "rows"}))
    elif a.cmd == "art-loop":
        import os as _os
        from . import art_loop
        if a.table_dir:
            _os.environ["RENAT_TABLE_DIR"] = _os.path.abspath(a.table_dir)
        critic = None
        if a.condition == "C":
            if a.cli:
                from .frontier import CLIBackend
                critic = CLIBackend(a.cli, a.cli_model, a.cli_effort)
            else:
                from .backends import OpenAICompatBackend, manifest_template
                critic = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, temperature=0.0, max_tokens=900,
                                             chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
            critic.load()
        intent = Path(a.intent_file).read_text("utf-8").strip() if a.intent_file else a.intent
        if a.critic_only:
            msgs = json.loads(Path(a.critic_only).read_text("utf-8"))
            import time as _t
            t0 = _t.perf_counter()
            try:
                res = {"critique": art_loop.critique(critic, msgs), "s": round(_t.perf_counter() - t0, 2), "usage": critic.usage,
                       "cli_calls": getattr(critic, "calls_log", None)}
            except Exception as e:  # noqa: BLE001
                res = {"error": f"{type(e).__name__}: {str(e)[:400]}", "cli_calls": getattr(critic, "calls_log", None)}
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
            print(json.dumps({"critic_only": True, "ok": "error" not in res}))
            return 0
        log = art_loop.run(a.condition, a.base, a.out, rounds=a.rounds, critic=critic, intent=intent, ckpt=a.ckpt)
        if critic is not None and getattr(critic, "calls_log", None) is not None:
            log["cli_calls"] = critic.calls_log
            Path(a.out, "log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
        print(json.dumps({"condition": a.condition, "rounds": len(log["rounds"]) - 1}))
    elif a.cmd == "frontier-probe":
        from . import frontier
        rep = frontier.probe()
        if a.smoke:
            for kind, model in (("claude", a.claude_model), ("codex", a.codex_model)):
                try:
                    be = frontier.CLIBackend(kind, model)
                    be.load()
                    txt = be.chat([{"role": "system", "content": "Answer with one word."}, {"role": "user", "content": "Reply OK."}])
                    rep[kind]["smoke"] = {"reply": txt[:40], **be.calls_log[-1]}
                except Exception as e:  # noqa: BLE001
                    rep[kind]["smoke"] = f"error: {type(e).__name__}: {str(e)[:300]}"
        print(json.dumps(rep, indent=1))
    elif a.cmd == "frontier-launch":
        import subprocess as sp
        import sys as _sys
        rest = [x for x in a.rest if x != "--"]
        # art-loop approved by the user 12-12 15:03
        if not rest or rest[0] not in ("bench", "law-eval", "obs-edit", "art-loop") or "--cli" not in rest and "cli" not in rest:
            raise SystemExit("frontier-launch only starts bench/law-eval/obs-edit runs with a --cli backend")
        Path(a.log).parent.mkdir(parents=True, exist_ok=True)
        flags = getattr(sp, "DETACHED_PROCESS", 0) | getattr(sp, "CREATE_NEW_PROCESS_GROUP", 0)
        with open(a.log, "ab") as lf:
            p = sp.Popen([_sys.executable, "-m", "genesis", *rest], stdout=lf, stderr=lf, stdin=sp.DEVNULL, creationflags=flags)
        print(json.dumps({"launched": rest[:2], "pid": p.pid, "log": a.log}))
    elif a.cmd == "law-invent":
        from . import invent_system
        props = invent_system.load_proposals(a.proposals, a.version) if a.proposals else None
        res = invent_system.system_search(a.budget, a.seed, version=a.version, stitch=not a.no_stitch, proposals=props, scorer=a.scorer)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({"cells": len(res["archive"]), "skipped": res["skipped"], "seeds": len(props or [])}))
    elif a.cmd == "obs-edit":
        from . import obs_edit
        from .backends import OpenAICompatBackend, manifest_template
        if getattr(a, "cli", None):
            from .frontier import CLIBackend
            be = CLIBackend(a.cli, a.cli_model, a.cli_effort)
        else:
            be = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, temperature=0.0, max_tokens=400,
                                     chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
        be.load()
        rep = obs_edit.generate(be, a.task_dir, a.cond, a.out)
        print(json.dumps({"cond": a.cond, "n": len(rep["rows"]), "errors": sum(r["error"] is not None for r in rep["rows"])}))
    elif a.cmd == "percept-eval":
        from . import percept
        from .backends import OpenAICompatBackend, manifest_template
        if not a.url.startswith(("http://127.0.0.1", "http://localhost")):  # approval 12-12 22:32: local only
            raise SystemExit("percept-eval runs against the local server only")
        be = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, temperature=0.0, max_tokens=200,
                                 chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
        be.load()
        rep = percept.run(be, a.items, a.cond, a.out)
        print(json.dumps({"cond": a.cond, "n": len(rep["rows"]), "errors": sum(r["error"] is not None for r in rep["rows"])}))
    elif a.cmd == "causal-eval":
        from . import causal_eval
        from .backends import OpenAICompatBackend, manifest_template
        if not a.url.startswith(("http://127.0.0.1", "http://localhost")):
            raise SystemExit("causal-eval runs against the local server only")
        be = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, temperature=0.0, max_tokens=300,
                                 chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
        be.load()
        items = json.loads(Path(a.items).read_text())
        root = Path(a.items).parent
        for it in items:
            it["map_path"] = str(root / it["map_path"])
        rep = causal_eval.run(be, items, a.cond, a.out)
        print(json.dumps({k: rep[k] for k in ("cond", "n", "mean_percentile", "top10_rate")}))
    elif a.cmd == "law-sample":
        from . import law_task
        from .backends import OpenAICompatBackend, manifest_template
        be = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, temperature=a.temperature, max_tokens=600,
                                 chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
        be.load()
        prompts = [json.loads(x)["messages"][1]["content"] for x in Path(a.prompts).read_text("utf-8").splitlines() if x.strip()]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps(law_task.sample_proposals(be, prompts, a.n, a.seed, a.temperature, a.out, grammar=a.grammar,
                                                    version=a.grammar_version, vs=a.vs)))
    elif a.cmd == "replay-gen":
        from . import replay
        from .backends import OpenAICompatBackend, manifest_template
        be = OpenAICompatBackend(manifest_template(a.manifest), a.url, a.model, temperature=0.0, max_tokens=400,
                                 chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
        be.load()
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        rep = replay.generate(be, a.n, a.seed, a.out)
        print(json.dumps({**rep, "sha256": sha256_file(a.out)}))
    elif a.cmd == "rft-select":
        from . import rft
        from .backends import SYSTEM, OpenAICompatBackend
        rows = [json.loads(x) for f in a.samples for x in Path(f).read_text("utf-8").splitlines() if x.strip()]
        sel = rft.select(rows, threshold=a.threshold, system=SYSTEM + (OpenAICompatBackend.PLAN_RULES if a.rules else ""),
                         per_case=a.per_case)
        from .plandsl import leak_check
        from . import bench
        locked, _, _ = bench.load_v2()
        leak_check([r["messages"][1]["content"] + " " + r["messages"][2]["content"] for r in sel], [c["brief"] for c in locked])
        Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sel), "utf-8")
        from .util import sha256_file
        print(json.dumps({"rows": len(sel), "families": len({r["provenance"]["family"] for r in sel}), "sha256": sha256_file(a.out)}))
    elif a.cmd == "probe-sandbox":
        from . import sandbox
        print(json.dumps(sandbox.probe()))
    else:
        rep = g0(Path(a.out), a.steps)
        print(json.dumps({"report": str(Path(a.out) / "report.json"), "seconds": rep["seconds_total"]}))


if __name__ == "__main__":
    main()
