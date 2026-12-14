"""WM-3 internalization data: the cross-work world model (WM-2 GNN) plans edits for natural-language intents on fresh
procedural works; each chosen edit is VERIFIED by one real Table render; verified (work digest + intent -> ops) pairs
become SFT rows for the RENAT policy (expert iteration: search = policy improvement, SFT = distillation).
Test works get obs-edit task dirs (the allowlisted genesis subcommand) + a scoring key; the planner's own test
choices are rendered too (the teacher's score on the same items).

  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/wm3_build.py train <model_dir> <out.jsonl> <seed_from> <seed_to>
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/wm3_build.py test  <model_dir> <out_dir> <seed_from> <seed_to>
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/wm3_build.py score <test_dir> <cond=obs-edit-output.json|planner|random> ...
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm2_data as D  # noqa: E402
import wm2_model as M  # noqa: E402
import wm2_plan as PL  # noqa: E402
from genesis import art_loop, obs_edit, table_digest  # noqa: E402

INTENTS = {
    "level_moves": ("level_range_db", +1, {"level_db": 2.0}, 1.0,
                    "Make the loudness move more over time (stronger swells and dips), keeping the overall loudness within about 2 dB."),
    "steadier": ("level_range_db", -1, {"level_db": 2.0}, 1.0,
                 "Make the loudness steadier over time (smaller swells and dips), keeping the overall loudness within about 2 dB."),
    "brighter": ("bright_hz", +1, {"level_db": 1.0}, 150.0, "Make it brighter, keeping the overall loudness within about 1 dB."),
    "darker": ("bright_hz", -1, {"level_db": 1.0}, 150.0, "Make it darker, keeping the overall loudness within about 1 dB."),
    "wider": ("lr_corr", -1, {"level_db": 1.0}, 0.02, "Make the stereo image wider, keeping the overall loudness within about 1 dB."),
    "rising_brightness": ("bright_slope_oct", +1, {"level_db": 2.0}, 0.1,
                          "Make the brightness rise over the course of the piece, keeping the overall loudness within about 2 dB."),
}
FI = {f: i for i, f in enumerate(M.FEATS)}


def plan_one(m, norm, seed, g, ctrls, base, intent, rng, n=3000, kmax=3):
    feat, sign, cons, _, _ = INTENTS[intent]
    C = [PL.rand_ops(ctrls, rng, kmax) for _ in range(n)]
    pb = M.predict(m, norm, [(seed, g, [], None)])[0]
    bl = M.label(base)  # model space (level clipped, brightness in octaves)
    P = M.predict(m, norm, [(seed, g, o, None) for o in C]) - pb + bl
    ok = np.ones(len(C), bool)
    for c, lim in cons.items():
        ok &= np.abs(P[:, FI[c]] - bl[FI[c]]) <= lim * 0.8  # margin
    score = np.where(ok, sign * (P[:, FI[feat]] - bl[FI[feat]]), -np.inf)
    return [C[i] for i in np.argsort(-score)[:2]]


def judge(s, base, intent):
    feat, sign, cons, thr, _ = INTENTS[intent]
    g = sign * (s[feat] - base[feat])
    okc = all(abs(s[c] - base[c]) <= lim for c, lim in cons.items())
    return round(float(g), 4), okc, bool(okc and g >= thr)


ACT_TABLE = os.environ.get("RENAT_ACT_TABLE_DIR", "/home/claude/table-new")  # Table with Act (src/core/act.ts)
SYSTEM_B = ("You edit a RENAT Table audio work. The work is given in Table's Act notation (one node or connection per line). "
            "Reply with JSON only: {\"ops\": [{\"op\": \"setParam\", \"node\": id, \"param\": name, \"value\": number}, ...]} "
            "— the smallest change that does what is asked.\n\n")


def act_text(work):
    import subprocess
    env = dict(os.environ, RENAT_TABLE_DIR=ACT_TABLE)
    p = subprocess.run([D.NODE, "scripts/table/act_tool.ts", "render", work], capture_output=True, text=True, env=env, timeout=120)
    if p.returncode:
        raise RuntimeError(p.stderr[-300:])
    return p.stdout


def size(ops, ctrls):
    """Parsimony: number of parameters, then total log-size of the change (smaller = simpler, more learnable)."""
    tot = 0.0
    for o in ops:
        c = next((c for c in ctrls if c[0] == o["node"] and c[1] == o["param"]), None)
        if c and c[2] > 0 and o["value"] > 0:
            tot += abs(np.log2(o["value"] / c[2]))
        elif c:
            tot += abs(o["value"] - c[2]) / max(1e-9, c[4] - c[3]) * 4
    return (len(ops), tot)


def train_b(model_dir, out, a, b, pool=48):
    """WM-3b teacher: Act representation; render-verified pool (48 random <=3-param edits + 2 GNN picks per intent);
    among ALL verified successes the most parsimonious edit is the label (not the luckiest)."""
    m, norm = M.load_model(model_dir)
    rng = np.random.default_rng(23 + a)
    done = {json.loads(l)["seed"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for seed in range(a, b):
            if seed in done:
                continue
            d = tempfile.mkdtemp(prefix="wm3b-")
            try:
                w, g, ctrls = PL.make_work(seed, d)
                actx = act_text(w)
                base, _ = D.render(w, [])
                rops = [PL.rand_ops(ctrls, rng, 3) for _ in range(pool)]
                gops = {i: plan_one(m, norm, seed, g, ctrls, base, i, rng, n=1000) for i in INTENTS}
                flat = rops + [o for i in INTENTS for o in gops[i]]
                S = D.render_many(w, flat)
                rows = []
                for intent in INTENTS:
                    succ = [(o, judge(s_, base, intent)) for o, s_ in zip(flat, S) if s_ and judge(s_, base, intent)[2]]
                    if succ:
                        o, j = min(succ, key=lambda t: size(t[0], ctrls))
                        rows.append({"intent": intent, "ops": o, "gain": j[0], "success": True, "n_success": len(succ)})
                    else:
                        rows.append({"intent": intent, "success": False, "n_success": 0})
                f.write(json.dumps({"seed": seed, "act": actx, "base": base, "rows": rows}) + "\n"); f.flush()
                print(seed, sum(r["success"] for r in rows), flush=True)
            finally:
                shutil.rmtree(d, ignore_errors=True)


def sft_b(train_jsonl, out):
    n = 0
    with open(out, "w") as f:
        for l in open(train_jsonl):
            r = json.loads(l)
            for x in r["rows"]:
                if x["success"]:
                    msgs = [{"role": "system", "content": obs_edit.SYSTEM + r["act"]}, {"role": "user", "content": INTENTS[x["intent"]][4]},
                            {"role": "assistant", "content": json.dumps({"ops": x["ops"]})}]
                    f.write(json.dumps({"messages": msgs, "provenance": {"seed": r["seed"], "intent": x["intent"], "teacher": "wm3b render-verified parsimonious",
                                                                       "source": "wm3b world-model search (render-verified)", "curator": "table-render-verified"}}) + "\n")
                    n += 1
    print(json.dumps({"rows": n}))


def test_b(test_dir, out_dir):
    """Same test works / tasks / KEY, with the work given as Act (digest.txt = Act text) — obs-edit's prompt is
    obs_edit.SYSTEM + digest.txt, exactly the training prompt of sft_b."""
    out_dir = Path(out_dir)
    for td in sorted(Path(test_dir).glob("w*")):
        d = tempfile.mkdtemp(prefix="wm3tb-")
        try:
            w, _, _ = PL.make_work(int(td.name[1:]), d)
            (out_dir / td.name).mkdir(parents=True, exist_ok=True)
            (out_dir / td.name / "digest.txt").write_text(act_text(w))
            shutil.copy(td / "tasks.jsonl", out_dir / td.name / "tasks.jsonl")
        finally:
            shutil.rmtree(d, ignore_errors=True)
    shutil.copy(Path(test_dir) / "KEY.json", out_dir / "KEY.json")


def work_and_digest(seed, d):
    w, g, ctrls = PL.make_work(seed, d)
    v = art_loop.view(w)
    return w, g, ctrls, table_digest.digest(v, kinds=True)


def train(model_dir, out, a, b):
    m, norm = M.load_model(model_dir)
    rng = np.random.default_rng(11)
    done = {json.loads(l)["seed"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for seed in range(a, b):
            if seed in done:
                continue
            d = tempfile.mkdtemp(prefix="wm3-")
            try:
                w, g, ctrls, dig = work_and_digest(seed, d)
                base, _ = D.render(w, [])
                rows = []
                # render-verified search pool: 24 random <=3-parameter edits shared by all intents + 2 GNN picks per intent
                rops = [PL.rand_ops(ctrls, rng, 3) for _ in range(24)]
                gops = {intent: plan_one(m, norm, seed, g, ctrls, base, intent, rng, n=1000) for intent in INTENTS}
                flat = rops + [o for intent in INTENTS for o in gops[intent]]
                sounds = D.render_many(w, flat)
                pool = [(o, s_, "random") for o, s_ in zip(rops, sounds[:24]) if s_]
                k = 24
                gs = {}
                for intent in INTENTS:
                    gs[intent] = [(o, s_, "gnn") for o, s_ in zip(gops[intent], sounds[k:k + len(gops[intent])]) if s_]
                    k += len(gops[intent])
                for intent in INTENTS:
                    cand = pool + gs[intent]
                    judged = [(judge(s, base, intent), ops, src) for ops, s, src in cand]
                    best = max(judged, key=lambda t: (t[0][2], t[0][1], t[0][0]))
                    (gn, okc, succ), ops, src = best
                    rows.append({"intent": intent, "ops": ops, "gain": gn, "ok": okc, "success": succ, "source": src,
                                 "gnn_success": any(j[2] for j, _, sr in judged if sr == "gnn")})
                f.write(json.dumps({"seed": seed, "digest": dig, "base": base, "rows": rows}) + "\n"); f.flush()
                print(seed, sum(r["success"] for r in rows), flush=True)
            finally:
                shutil.rmtree(d, ignore_errors=True)


def sft(train_jsonl, out):
    n = 0
    with open(out, "w") as f:
        for l in open(train_jsonl):
            r = json.loads(l)
            for x in r["rows"]:
                if x["success"]:
                    msgs = [{"role": "system", "content": obs_edit.SYSTEM + r["digest"]}, {"role": "user", "content": INTENTS[x["intent"]][4]},
                            {"role": "assistant", "content": json.dumps({"ops": x["ops"]})}]
                    f.write(json.dumps({"messages": msgs, "provenance": {"seed": r["seed"], "intent": x["intent"], "teacher": "wm2-gnn+render", "source": "wm3 world-model search (render-verified)", "curator": "table-render-verified"}}) + "\n")
                    n += 1
    print(json.dumps({"rows": n}))


def test(model_dir, out_dir, a, b):
    m, norm = M.load_model(model_dir)
    rng = np.random.default_rng(13)
    key = {}
    for seed in range(a, b):
        d = tempfile.mkdtemp(prefix="wm3t-")
        try:
            w, g, ctrls, dig = work_and_digest(seed, d)
            base, _ = D.render(w, [])
            td = Path(out_dir) / f"w{seed}"
            td.mkdir(parents=True, exist_ok=True)
            (td / "digest.txt").write_text(dig)
            (td / "tasks.jsonl").write_text("".join(json.dumps({"id": f"{seed}:{i}", "instruction": INTENTS[i][4]}) + "\n" for i in INTENTS))
            plan = {}
            for intent in INTENTS:
                ops = plan_one(m, norm, seed, g, ctrls, base, intent, rng)[0]
                s, _ = D.render(w, ops)
                plan[intent] = {"ops": ops, "judge": judge(s, base, intent)}
                ro = PL.rand_ops(ctrls, rng, 1)
                s2, _ = D.render(w, ro)
                plan[intent]["random"] = {"ops": ro, "judge": judge(s2, base, intent)}
            key[str(seed)] = {"base": base, "planner": plan}
            print(seed, sum(p["judge"][2] for p in plan.values()), sum(p["random"]["judge"][2] for p in plan.values()), flush=True)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        Path(out_dir, "KEY.json").write_text(json.dumps(key, indent=1))


def score(test_dir, *conds):
    key = json.load(open(Path(test_dir) / "KEY.json"))
    res = {}
    for c in conds:
        succ, gains, valid, n, items = 0, [], 0, 0, {}
        for seed, k in key.items():
            for intent in INTENTS:
                n += 1
                if c in ("planner", "random"):
                    j = k["planner"][intent]["judge"] if c == "planner" else k["planner"][intent]["random"]["judge"]
                    valid += 1
                else:
                    fp = Path(test_dir) / c.replace("{seed}", seed)
                    if not fp.exists():  # a condition run on a subset of works: skip, n counts only covered items
                        n -= 1; continue
                    rep = json.load(open(fp))
                    row = next((r for r in rep["rows"] if r["id"] == f"{seed}:{intent}"), None)
                    if not row or not row["ops"]:
                        gains.append(0.0); items[f"{seed}:{intent}"] = 0; continue
                    d = tempfile.mkdtemp(prefix="wm3s-")
                    try:
                        w, _, _ = PL.make_work(int(seed), d)
                        try:
                            s, _ = D.render(w, row["ops"])
                            j = judge(s, k["base"], intent); valid += 1
                        except Exception:  # noqa: BLE001  (invalid ops: Table refused)
                            gains.append(0.0); items[f"{seed}:{intent}"] = 0; continue
                    finally:
                        shutil.rmtree(d, ignore_errors=True)
                succ += j[2]; gains.append(j[0] / INTENTS[intent][3]); items[f"{seed}:{intent}"] = int(j[2])
        gains_a = np.array(gains)
        if os.environ.get("WM3_ITEMS"):
            Path(os.environ["WM3_ITEMS"] + "." + str(len(res)) + ".json").write_text(json.dumps(items))
        res[c] = {"median_norm_gain": round(float(np.median(gains_a)), 3), "n": n, "valid": valid, "success": succ, "success_rate": round(succ / n, 3), "mean_norm_gain": round(float(np.mean(gains)), 3)}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "sft":
        sft(sys.argv[2], sys.argv[3])
    elif cmd == "train_b":
        train_b(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "sft_b":
        sft_b(sys.argv[2], sys.argv[3])
    elif cmd == "test_b":
        test_b(sys.argv[2], sys.argv[3])
    elif cmd == "test":
        test(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        score(sys.argv[2], *sys.argv[3:])
