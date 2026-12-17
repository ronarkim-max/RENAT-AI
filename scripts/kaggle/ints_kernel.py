"""INT-S (research/genesis/ints-2026-12-17/PREREG-INTS-draft.md, DRAFT): scale vs internalised experience.
Does a much larger pretrained LLM WITHOUT our fine-tuning, given in-context examples only, write 2-state ODE laws for
unseen 6-attribute targets as well as INT-1's 0.5B LoRA model (L0) that internalised RENAT's law-search experience?
No training. Kaggle T4, internet off. Inputs: the existing private dataset ronarkim/renat-int1 (no new upload) and official
Kaggle models qwen-lm/qwen2.5 (3b-instruct: the model under test; 0.5b-instruct: read only for its generation_config,
so the sampler matches what INT-1's generate() effectively used).
Protocol = INT-1 (dev_new, 105 unseen combinations, budget 100 executions per search, chunks of 25, temperature 1.0,
every sample counts, hit = all 6 attributes match). Execution pool, parity check, run_search and summarize are INT-1's
own functions: int1_kernel.py is imported unchanged (the builder embeds its exact source, sha256 logged).
Arms:
  FS-k  k-shot chat prompt: grammar description + K training pairs (target -> law) drawn from the training combinations
        nearest to the target (Hamming agreement on the 6 attributes, as INT-1 arm R; best agreement level first, then the
        next level if fewer than K laws); a fresh draw per chunk (key: target, search seed, samples done).
  FS-0  zero-shot: the same grammar description, no examples (lower bound).
  Smoke only: FS-k-nopen = FS-k with repetition_penalty 1.0 (diagnostic for the in-context penalty confound, see prereg).
The assistant turn is prefilled with "scale=" (both arms); the law is the first line of "scale=" + completion.
Order: passes of (arm, one search seed) over all combinations, primary first; a pass that the measured throughput says
cannot finish before the self-deadline (30 min before 12 h) is skipped, never started half (the first pass always runs).
Modes: smoke (Kaggle, tiny), full (Kaggle), dry (local CPU: tiny random Qwen2, no downloads; `INTS_LOCAL=1`).
  python scripts/kaggle/ints_kernel.py compare <int1 rows.jsonl> <ints rows.jsonl>   -> primary test (offline)"""
import glob
import json
import os
import random
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MODE = os.environ.get("INTS_MODE", "full")
VARIATION = "3b-instruct"  # Kaggle variation of qwen-lm/qwen2.5/transformers/<variation>/1 (builder may override)
CFG = {"dry": dict(n_dev=2, chunk=4, budget=8, k=3, maxnew=48, gen_group=2, passes=[("FS-k", 0), ("FS-0", 0)]),
       "smoke": dict(n_dev=4, chunk=25, budget=50, k=16, maxnew=200, gen_group=2, passes=[("FS-k", 0), ("FS-0", 0), ("FS-k-nopen", 0)]),
       "full": dict(n_dev=105, chunk=25, budget=100, k=16, maxnew=200, gen_group=1,  # retry after OOM in full v1 (12-18 07:59), per PREREG-INTS failure handling
                    passes=[("FS-k", 0), ("FS-k", 1), ("FS-k", 2), ("FS-0", 0), ("FS-0", 1), ("FS-0", 2)])}[MODE]
LOCAL = os.environ.get("INTS_LOCAL") == "1"
WORK = Path(os.environ.get("INTS_WORK", "/kaggle/working/ints")); T0 = time.time()
DEADLINE = 12 * 3600 - 1800  # self-deadline: 30 min before Kaggle's 12 h limit
FS_PENALTY = "matched"  # "matched": INT-1's effective repetition_penalty (0.5B generation_config); "1.0": none. Prereg rule, decided on smoke parse rates
INT1_SRC = None  # Kaggle: the builder puts int1_kernel.py's exact source here

SYSTEM = "You write dynamical laws in a small expression language. Reply with the law only, on one line."
GRAMMAR = """A law is a 2-state system. States x0, x1 start at 0; input u is in [0,1]. Each time step:
x_i <- x_i + 0.01*scale*f_i(x0,x1,u). The output is out(x0,x1,u).
Write it on ONE line exactly as:  scale=S ; f0=E ; f1=E ; out=E
S is a number in [0.05,100] (typical 1, 3, 10, 30). E is an expression in prefix form:
  x0 | x1 | u | a number | (OP1 E) | (OP2 E E)
  OP1: tanh sin neg sq abs frac sign   (frac(x) = x - floor(x); sign(x) in -1,0,1)
  OP2: add sub mul min max
The law must stay finite and alive, respond to u, not just copy u, and stay stable over a long run.
Its behaviour is measured under constant, ramp, step and sine inputs and summarised by 6 attributes:
  pace: slow|moderate|fast (dominant oscillation frequency)
  regularity: regular|somewhat|irregular (spectral entropy)
  memory: short|medium|long (autocorrelation at long lags)
  gain: down|loose|up (output follows the input level: falls / loosely / rises)
  step: down|flat|up (level after a step up in the input)
  drift: down|none|up (slow drift of the output under a constant input)"""


def log(*a):
    print(f"[{round(time.time() - T0)}s]", *a, flush=True)


def load_int1():
    """Import int1_kernel unchanged (repo copy locally, embedded exact source on Kaggle)."""
    import hashlib
    if INT1_SRC is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent)); src = (Path(__file__).resolve().parent / "int1_kernel.py").read_text()
    else:
        src = INT1_SRC; WORK.mkdir(parents=True, exist_ok=True); (WORK / "int1_kernel.py").write_text(src); sys.path.insert(0, str(WORK))
    import int1_kernel as K1
    return K1, hashlib.sha256(src.encode()).hexdigest()


def target_line(combo, keys):
    return "target: " + " ".join(f"{k}={v}" for k, v in zip(keys, combo))


def build_messages(want, examples, keys):
    """examples: list of (combo, law). Same 'target: ...\\nlaw: ...' text form as INT-1's training pairs."""
    u = GRAMMAR + "\n\n"
    if examples:
        u += "Examples (each law was executed and measured; its measured attributes are its target):\n\n"
        u += "\n\n".join(target_line(c, keys) + "\nlaw: " + l for c, l in examples) + "\n\n"
    u += "Write one law whose measured attributes match this target exactly.\n" + target_line(want, keys)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}]


def make_shots(by, keys):
    """FS-k example draw: training combos ranked by Hamming agreement with the target (INT-1 arm R), levels taken best-first
    until K laws are available; shuffled per (target, search seed, samples done); then K taken."""
    def shots(want, s, done):
        agree = lambda k: sum(a == b for a, b in zip(k, want))
        levels = sorted({agree(k) for k in by}, reverse=True); cand = []
        for lv in levels:
            lvl = [(k, l) for k in sorted(by) if agree(k) == lv for l in by[k]]
            random.Random(f"FS|{want}|{s}|{done}|{lv}").shuffle(lvl); cand += lvl
            if len(cand) >= CFG["k"]:
                break
        ex = cand[:CFG["k"]]; random.Random(f"FSo|{want}|{s}|{done}").shuffle(ex); return ex
    return shots


def load_model():
    import torch
    from transformers import AutoTokenizer
    info = {}
    if MODE == "dry":  # tiny random Qwen2 on CPU; a local Qwen-family tokenizer (no download)
        from transformers import Qwen2Config, Qwen2ForCausalLM
        tdir = sorted(glob.glob("/mnt/user-data/uploads/renat-models/*/tokenizer.json"))[0].rsplit("/", 1)[0]
        tok = AutoTokenizer.from_pretrained(tdir); torch.manual_seed(0)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                             num_key_value_heads=2, tie_word_embeddings=True)).eval()
        info.update(model_dir="random-tiny-qwen2 (tokenizer " + tdir + ")", gen05=None, cards_used=0, device_map=None)
        return tok, model, info
    from transformers import AutoModelForCausalLM
    cfgs = sorted(glob.glob("/kaggle/input/**/config.json", recursive=True))
    mdir = Path([c for c in cfgs if f"/{VARIATION}/" in c][0]).parent
    g05 = [c for c in glob.glob("/kaggle/input/**/generation_config.json", recursive=True) if "/0.5b-instruct/" in c]
    info["model_dir"] = str(mdir); info["gen05"] = json.load(open(g05[0])) if g05 else None
    info["weights_gb"] = round(sum(os.path.getsize(f) for f in glob.glob(str(mdir / "*.safetensors"))) / 1e9, 2)
    tok = AutoTokenizer.from_pretrained(mdir)
    multi = info["weights_gb"] > 12 and torch.cuda.device_count() >= 2  # 7B fp16 does not fit one T4: split over both cards
    model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float16, device_map="auto" if multi else {"": 0}).eval()
    info["cards_used"] = 2 if multi else 1; info["device_map"] = "auto" if multi else "cuda:0"
    info["mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    return tok, model, info


def sampler_kwargs(info, arm):
    """INT-1 passed temperature=1.0, top_p=1.0 and left top_k / repetition_penalty to the 0.5B model's generation_config
    (HF defaults top_k 50, penalty 1.0 if absent). FS arms copy those effective values from the attached 0.5B config."""
    g = info.get("gen05") or {}
    kw = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=g.get("top_k", 50), repetition_penalty=g.get("repetition_penalty", 1.0))
    if arm == "FS-k-nopen" or FS_PENALTY == "1.0":
        kw["repetition_penalty"] = 1.0
    return kw


def main():
    import torch
    K1, int1_sha = load_int1()
    K1.CFG = CFG; K1.T0 = T0; K1.DEADLINE = DEADLINE  # INT-1's run_search reads chunk/budget/deadline from its module globals
    if LOCAL:
        code = Path(__file__).resolve().parents[2]; data = code / "var/int1/data"
    else:
        code = K1.setup(); data = code / "data"
    K1._init(code); keys = K1.KEYS
    cuda = torch.cuda.is_available() and MODE != "dry"; dev = "cuda" if cuda else "cpu"
    rep = {"mode": MODE, "variation": VARIATION, "fs_penalty": FS_PENALTY, "cfg": CFG, "int1_kernel_sha256": int1_sha, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if cuda else None, "t4_cards_visible": torch.cuda.device_count(),
           "precision": "FP16 weights and generation, no training" if cuda else "FP32 CPU (dry run)"}
    import transformers
    rep["transformers"] = transformers.__version__
    pairs = [json.loads(l) for l in open(data / "pairs.jsonl")]
    train_combos = {tuple(k) for k in json.load(open(data / "train_combos.json"))}
    dev_c = [tuple(k) for k in json.load(open(data / "dev_new.json"))][:CFG["n_dev"]]
    assert not (set(dev_c) & train_combos)
    seen_laws = {p["law"] for p in pairs}
    pool = ProcessPoolExecutor(1 if MODE == "dry" else 4, initializer=K1._init, initargs=(code,))
    chk = pairs[:20 if MODE == "dry" else 200]; got = list(pool.map(K1._exec, [p["law"] for p in chk]))
    rep["parity"] = sum(g.get("cats") == p["combo"] for g, p in zip(got, chk)) / len(chk); log("parity", rep["parity"]); assert rep["parity"] >= 0.97, rep["parity"]

    tok, model, info = load_model(); rep.update(info); rep["t4_cards_used"] = info["cards_used"]
    log("ENV", json.dumps({k: rep[k] for k in ("mode", "variation", "gpu", "t4_cards_visible", "t4_cards_used", "precision", "torch", "transformers",
                                               "model_dir", "device_map", "int1_kernel_sha256", "fs_penalty") if k in rep} | {"gen05": info.get("gen05")}))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    by = {}
    for p in pairs:
        by.setdefault(tuple(p["combo"]), []).append(p["law"])
    shots = make_shots(by, keys); stats = {"prompt_tokens": [], "shared_prefix": None, "fallback_reason": None}

    def prompt_text(arm, want, s, done):
        ex = shots(want, s, done) if arm.startswith("FS-k") else []
        return tok.apply_chat_template(build_messages(want, ex, keys), tokenize=False, add_generation_prompt=True) + "scale="

    def generate(prompts, n, seed_key, kw):
        """n samples per prompt. Shared-prefix path: one prefill per prompt, KV cache repeated n times (prompts are 2-3k
        tokens, identical within a chunk); falls back to plain generate on any API mismatch (logged once)."""
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        ids, att = enc["input_ids"], enc["attention_mask"]; stats["prompt_tokens"] += att.sum(1).tolist()
        torch.manual_seed(zlib.crc32(repr(seed_key).encode()))
        gkw = dict(max_new_tokens=CFG["maxnew"], pad_token_id=tok.pad_token_id) | kw
        with torch.no_grad():
            o = None
            if stats["shared_prefix"] is not False:
                try:
                    pos = (att.cumsum(-1) - 1).clamp(min=0)
                    out = model(input_ids=ids[:, :-1], attention_mask=att[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1)
                    cache = out.past_key_values; cache.batch_repeat_interleave(n); del out
                    o = model.generate(input_ids=ids.repeat_interleave(n, 0), attention_mask=att.repeat_interleave(n, 0), past_key_values=cache, **gkw)
                    stats["shared_prefix"] = True
                except Exception as e:  # noqa: BLE001
                    stats["shared_prefix"] = False; stats["fallback_reason"] = repr(e)[:300]; log("shared-prefix fallback:", stats["fallback_reason"])
                    torch.manual_seed(zlib.crc32(repr(seed_key).encode()))
            if o is None:
                o = model.generate(input_ids=ids.repeat_interleave(n, 0), attention_mask=att.repeat_interleave(n, 0), **gkw)
        txt = tok.batch_decode(o[:, ids.shape[1]:], skip_special_tokens=True)
        return [("scale=" + t).split("\n")[0].strip().strip("`").strip() for t in txt]

    def sampler(arm):
        kw = sampler_kwargs(info, arm)

        def f(reqs):
            out = []; g = CFG["gen_group"]
            for i in range(0, len(reqs), g):
                grp = reqs[i:i + g]; txt = generate([prompt_text(arm, w, s, d) for w, s, d in grp], CFG["chunk"], (arm, [(w, s, d) for w, s, d in grp]), kw)
                out += [txt[j * CFG["chunk"]:(j + 1) * CFG["chunk"]] for j in range(len(grp))]
            return out
        return f

    if MODE == "dry":  # the shared-prefix path must equal plain generation (greedy, FP32, left-padded prompts of different lengths)
        ps = [prompt_text("FS-k", dev_c[0], 0, 0), prompt_text("FS-0", dev_c[1], 0, 0)]
        a = generate(ps, 3, "eq", dict(do_sample=False)); sp = stats["shared_prefix"]; stats["shared_prefix"] = False
        b = generate(ps, 3, "eq", dict(do_sample=False)); stats["shared_prefix"] = None
        rep["shared_prefix_equals_plain"] = a == b; rep["shared_prefix_ran"] = sp; log("shared-prefix == plain:", a == b, "(shared path ran:", sp, ")")
        assert sp and a == b
        stats["prompt_tokens"] = []
        rep["prompt_example"] = ps[0][:1500]

    rows = []; rep["passes"] = []; rate = None
    for arm, s in CFG["passes"]:
        n_samples_max = len(dev_c) * CFG["budget"]; left = DEADLINE - (time.time() - T0)
        if rate and n_samples_max / rate > left:
            rep["passes"].append({"arm": arm, "sseed": s, "skipped_for_time": True, "est_s": round(n_samples_max / rate), "left_s": round(left)}); log("skip", rep["passes"][-1]); continue
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t = time.time(); r, _ = K1.run_search(arm, dev_c, sampler(arm), pool, [s]); dt = time.time() - t
        n = sum(x["sims"] for x in r); rate = n / max(dt, 1e-9) if arm != "FS-k-nopen" else rate
        p = {"arm": arm, "sseed": s, "complete": all(x["hit"] or x["sims"] >= CFG["budget"] for x in r), "seconds": round(dt), "samples": n,
             "samples_per_s": round(n / max(dt, 1e-9), 3), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
             "used_hours": round((time.time() - T0) / 3600, 3)} | K1.summarize(r, seen_laws)
        rep["passes"].append(p); rows += r; log("pass", p)
        with open(WORK / "rows.jsonl", "w") as fo:  # checkpoint after every pass
            for x in rows:
                fo.write(json.dumps(x) + "\n")
        json.dump(rep, open(WORK / "ints.json", "w"), indent=1)
    pt = stats["prompt_tokens"]
    rep["prompt_tokens"] = {"n": len(pt), "mean": round(sum(pt) / max(1, len(pt)), 1), "max": max(pt, default=0)}
    rep["shared_prefix"] = stats["shared_prefix"]; rep["fallback_reason"] = stats["fallback_reason"]
    for arm in sorted({a for a, _ in CFG["passes"]}):  # per arm over COMPLETE passes only
        done = [p for p in rep["passes"] if p["arm"] == arm and p.get("complete")]; rr = [x for x in rows if x["arm"] == arm and x["sseed"] in {p["sseed"] for p in done}]
        if rr:
            sm = K1.summarize(rr, seen_laws); gh = sum(p["seconds"] for p in done) / 3600 * rep["t4_cards_used"]
            rep[arm] = sm | {"sseeds": [p["sseed"] for p in done], "gpu_hours": round(gh, 3), "gpu_hours_per_hit": round(gh / sm["hits"], 3) if sm["hits"] else None}
            log(arm, rep[arm])
    if "FS-k" in rep and "FS-0" in rep:
        rep["FSk_vs_FS0"] = paired_test([x for x in rows if x["arm"] == "FS-0"], [x for x in rows if x["arm"] == "FS-k"], one_sided="b>a")
    rep["total_s"] = round(time.time() - T0); rep["used_hours"] = round(rep["total_s"] / 3600, 3)
    log("USED", rep["used_hours"], "h on", rep["t4_cards_used"], "T4 of", rep["t4_cards_visible"], "visible, precision", rep["precision"])
    json.dump(rep, open(WORK / "ints.json", "w"), indent=1); print(json.dumps({k: v for k, v in rep.items() if k != "prompt_example"}, indent=1))
    pool.shutdown()


def paired_test(rows_a, rows_b, n_perm=20000, seed=0, one_sided="b>a"):
    """One-sided paired sign-flip permutation over combinations (as INT-1/INT-2): per-combination hit fraction,
    H1 mean(b - a) > 0 ("b>a") or mean(b - a) >= 0 tested as non-inferiority is NOT done here."""
    import numpy as np

    def frac(rows):
        d = {}
        for r in rows:
            d.setdefault(tuple(r["combo"]), []).append(r["hit"])
        return {k: sum(v) / len(v) for k, v in d.items()}
    fa, fb = frac(rows_a), frac(rows_b); ks = sorted(set(fa) & set(fb)); diff = np.array([fb[k] - fa[k] for k in ks]); obs = diff.mean()
    rng = np.random.default_rng(seed); sg = rng.choice([-1.0, 1.0], size=(n_perm, len(ks)))
    return {"combos": len(ks), "mean_b": round(float(np.mean([fb[k] for k in ks])), 4), "mean_a": round(float(np.mean([fa[k] for k in ks])), 4),
            "mean_diff": round(float(obs), 4), "p_one_sided": round(float(((sg * diff).mean(1) >= obs - 1e-12).mean()), 5)}


def compare(int1_rows, ints_rows, arm="FS-k"):
    """Primary (prereg): L0 vs FS-k on the search seeds where FS-k has complete passes, matched by (combo, sseed)."""
    a = [json.loads(l) for l in open(ints_rows)]; a = [r for r in a if r["arm"] == arm]; seeds = {r["sseed"] for r in a}
    l0 = [json.loads(l) for l in open(int1_rows)]; l0 = [r for r in l0 if r["arm"] == "L0" and r["sseed"] in seeds]
    res = {"sseeds": sorted(seeds), "L0_ge_FS": paired_test(a, l0), "FS_gt_L0": paired_test(l0, a)}  # b>a: L0 > FS-k ; FS-k > L0
    print(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        main()
