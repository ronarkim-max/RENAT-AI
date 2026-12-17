"""INT-3 (research/genesis/int3-2026-12-17/PREREG-INT3.md, FINAL): test-time hindsight self-improvement on dev_new,
one Kaggle T4, internet off. Derived from int1_kernel.py / int2_kernel.py (same execution, search, sampler and logging).
Inputs:
  - private dataset ronarkim/renat-int1 (unchanged: genesis law simulator subset + Rust binary + INT-1 pairs, training combos, dev_new)
  - INT-1's L0 adapter (lora0), ONLY from the private dataset ronarkim/renat-int1-lora0: renat-int1-lora0.tar.gz
    (lora0/adapter_config.json + lora0/adapter_model.safetensors; no int1.json), or Kaggle's auto-extracted copy of it.
    No kernel_sources (runner unchanged). The safetensors sha256 must equal L0_SHA256.
  - private dataset ronarkim/renat-unsloth-wheels (27 pinned wheels, offline install as INT-2)
  - official model qwen-lm/qwen2.5/transformers/0.5b-instruct/1
Protocol: worlds = search seeds 10-14; each world = 105 dev_new searches, budget 100 executions, chunks of 25, stop at the
first exact 6-attribute hit, every sample counts. Round 1 (first R1 samples, L0) runs ONCE and is shared by every arm.
Pool of world s = valid laws executed in world s's round 1, relabelled with the combination they achieved (hindsight).
Round 2 arms (only still-unhit searches): S = more L0 samples; P = re-execute up to LOOKUP_EXACT pool laws whose achieved
combination equals the target, then L0; TP = for each world, 1 epoch LoRA fit from L0 on that world's pool (+ equal replay of
INT-1 training pairs), then P's lookup, then samples from the world adapter. Information never crosses worlds.
Modes: smoke / full (Kaggle), dry (local CPU, tiny random Qwen2, INT3_LOCAL=1; HF path; fake L0 adapter built locally)."""
import glob
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MODE = os.environ.get("INT3_MODE", "full")
CFG = {"dry": dict(n_dev=3, worlds=[10, 11], chunk=4, r1=8, budget=16, maxnew=48, gen_group=2, ttt_cap=4, workers=1),
       "smoke": dict(n_dev=6, worlds=[10, 11], chunk=10, r1=20, budget=40, maxnew=200, gen_group=16, ttt_cap=40, workers=4),
       "full": dict(n_dev=105, worlds=[10, 11, 12, 13, 14], chunk=25, r1=50, budget=100, maxnew=200, gen_group=16, ttt_cap=40, workers=4)}[MODE]
SEED = 3407; LR = 2e-4; R = 32; BS = 16; TTT_EPOCHS = 1
LOOKUP_EXACT = 3       # pool laws whose achieved combination == target, re-executed first (P and TP)
LOOKUP_HAMMING1 = 0    # draft said 3; 0 because the simulator is deterministic (parity 1.0): re-executing a law measured at
                       # Hamming 1 can never hit, it only spends budget. Hamming-1 pool laws still enter TP's fit (relabelled).
MIN_L0_VALID = 0.30    # prereg [FIX]: INT-1 L0 valid rate on dev_new below this -> round-1 pool too thin, do not run (full mode)
INT1_L0_VALID = 0.636  # measured, fixed: INT-1 full, arm L0, valid rate on dev_new
INT1_L0_VALID_SRC = "RESULTS-INT1.md (int1.json not uploaded)"
L0_SHA256 = "0348446857150503e46dd23b9e5d7df370596859f134c45d3efe252dd4a6b20b"  # INT-1 L0 adapter_model.safetensors (dataset renat-int1-lora0)
KEYS = ["pace", "regularity", "memory", "gain", "step", "drift"]
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LOCAL = os.environ.get("INT3_LOCAL") == "1"
USE_UNSLOTH = True and os.environ.get("INT3_UNSLOTH", "1") == "1" and MODE != "dry"
CHILD = len(sys.argv) > 1 and sys.argv[1] == "child"
TRANSFORMERS_PINNED = "5.18.0"
INPUT = Path(os.environ.get("INT3_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("INT3_WORK", "/kaggle/working/int3")); T0 = float(os.environ.get("INT3_T0", time.time()))
DEADLINE = 12 * 3600 - 1800  # self-deadline 30 min before Kaggle's 12 h; every loop checks it; results written after each phase
ADAPTER_KERNELS = ("renat-int1-full", "renat-int1-smoke")


def log(*a):
    print(f"[{round(time.time() - T0)}s]", *a, flush=True)


def late():
    return time.time() - T0 > DEADLINE


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ---------------- inputs ----------------
def setup():
    """-> (code root, data dir). Kaggle: renat-int1.tar.gz (or its auto-extracted copy). Never reads INT-1's output code copy."""
    WORK.mkdir(parents=True, exist_ok=True)
    if LOCAL:
        root = Path(__file__).resolve().parents[2]; d = WORK / "data"; d.mkdir(exist_ok=True)
        for f in ("pairs.jsonl", "train_combos.json", "dev_new.json"):
            (d / f).write_bytes((root / "var/int1/data" / f).read_bytes())
        return root, d
    tgz = [p for p in sorted(glob.glob(str(INPUT / "**/renat-int1.tar.gz"), recursive=True)) if not any(k in p for k in ADAPTER_KERNELS)]
    code = WORK / "code"
    if tgz:
        with tarfile.open(tgz[0]) as t:
            t.extractall(code, filter="data")
    elif not code.exists():
        c = [p for p in sorted(glob.glob(str(INPUT / "**/scripts/laws/int1_data.py"), recursive=True)) if not any(k in p for k in ADAPTER_KERNELS)]
        shutil.copytree(Path(c[0]).parents[2], code)
    os.chmod(code / "rust/renat-core/target/release/renat", 0o755)
    return code, code / "data"


def find_adapter():
    """-> (adapter dir, source tag, candidates). Only the private dataset renat-int1-lora0 (tar, or Kaggle's extracted copy);
    any lora0 under a kernel-output path is ignored (no kernel_sources are attached)."""
    cands = []
    for tg in sorted(glob.glob(str(INPUT / "**/renat-int1-lora0.tar.gz"), recursive=True)):
        d = WORK / "lora0_ds"
        with tarfile.open(tg) as t:
            names = sorted(m.name for m in t.getmembers() if m.isfile())
            assert names == ["lora0/adapter_config.json", "lora0/adapter_model.safetensors"], f"unexpected tar content {names}"
            t.extractall(d, filter="data")
        cands.append((d / "lora0", "dataset_tar"))
    for p in sorted(glob.glob(str(INPUT / "**/lora0/adapter_config.json"), recursive=True)):
        if not any(k in p for k in ADAPTER_KERNELS):
            cands.append((Path(p).parent, "dataset_extracted"))
    if not cands:
        return None, None, []
    allc = [{"dir": str(c[0]), "source": c[1], "sha256": sha((c[0] / "adapter_model.safetensors").read_bytes())
             if (c[0] / "adapter_model.safetensors").exists() else None} for c in cands]
    adir, tag = cands[0]
    return adir, tag, allc


def model_dir():
    c = [Path(p).parent for p in glob.glob(str(INPUT / "**/config.json"), recursive=True)
         if (Path(p).parent / "generation_config.json").exists() and not any(k in p for k in ADAPTER_KERNELS + ("lora0",))]
    return sorted(c, key=lambda p: len(str(p)))[0]


# ---------------- execution (CPU pool; each worker has its own Rust law-sim process) — as int1/int2 ----------------
def _init(code):
    sys.path[:0] = [str(code), str(code / "scripts/laws")]


def _exec(text):
    import int1_data as D
    from genesis import invent, law_task
    try:
        law = D.parse(text)
    except Exception:
        return {"parse": False}
    try:
        d = invent.diagnose(law)
    except Exception:
        return {"parse": True, "valid": False}
    if not d.get("accept"):
        return {"parse": True, "valid": False}
    c = law_task.categories(d["desc"]); return {"parse": True, "valid": True, "cats": [c[k] for k in KEYS]}


def sample_prompt(combo):  # == int1_kernel.prompt
    return "target: " + " ".join(f"{k}={v}" for k, v in zip(KEYS, combo)) + "\nlaw: "


def ham(a, b):
    return sum(x != y for x, y in zip(a, b))


def lookup(pool, want, s):
    """P / TP lookup: up to LOOKUP_EXACT pool laws whose achieved combo == target, then LOOKUP_HAMMING1 at Hamming 1, each
    group in a seeded order (all Hamming-1 laws have the same match count 5/6)."""
    want = tuple(want); ex = [t for t, c in pool.items() if tuple(c) == want]; h1 = [t for t, c in pool.items() if ham(c, want) == 1]
    rng = random.Random(f"L|{want}|{s}"); rng.shuffle(ex); rng.shuffle(h1)
    return ex[:LOOKUP_EXACT] + h1[:LOOKUP_HAMMING1]


def new_state():
    return {"sims": 0, "hit": False, "first": None, "hit_by": None, "parse": 0, "valid": 0, "log": [],
            "r2": {"sims": 0, "parse": 0, "valid": 0, "match": 0, "model": 0, "copy": 0, "lookup": 0, "lookup_hit": 0}, "looked": False}


def run_search(states, keys, want_list, gen, pool_exec, stop, plan, rnd, pools=None):
    """Advance searches `keys` (in `states`, mutated) until hit or `stop` samples. plan(ci, s, st) -> (prefix laws, seed key, tag).
    gen(list of (seed key, [prompt]*n)) -> list of [text]*n. Prefix laws (lookup) are executed before the model's samples."""
    while True:
        todo = [k for k in keys if not states[k]["hit"] and states[k]["sims"] < stop]
        if not todo or late():
            return
        reqs, prefs = [], []
        for ci, s in todo:
            st = states[(ci, s)]; pre, key = plan(ci, s, st); prefs.append(pre)
            n = max(0, min(CFG["chunk"], stop - st["sims"]) - len(pre)) if pre else CFG["chunk"]
            reqs.append((key, [sample_prompt(want_list[ci])] * n))
        texts = gen([r for r in reqs if r[1]]); it = iter(texts)
        outs = [list(pre) + (next(it) if r[1] else []) for pre, r in zip(prefs, reqs)]
        flat = [t for ts in outs for t in ts]; res = list(pool_exec.map(_exec, flat, chunksize=8)); i = 0
        for (ci, s), ts, pre in zip(todo, outs, prefs):
            st = states[(ci, s)]; want = list(want_list[ci]); pool = pools[s] if pools else {}
            for j, t in enumerate(ts):
                r = res[i]; i += 1
                if st["hit"] or st["sims"] >= stop:
                    continue
                st["sims"] += 1; st["parse"] += r["parse"]; st["valid"] += r.get("valid", False); c = r.get("cats")
                st["log"].append([t, c])
                if rnd == 2:
                    q = st["r2"]; q["sims"] += 1; q["parse"] += r["parse"]; q["valid"] += r.get("valid", False)
                    q["match"] += (6 - ham(c, want)) if c else 0
                    if j < len(pre):
                        q["lookup"] += 1
                    else:
                        q["model"] += 1; q["copy"] += t in pool
                if c == want:
                    st["hit"] = True; st["first"] = t
                    st["hit_by"] = "r1" if rnd == 1 else ("lookup" if j < len(pre) else "model")
                    if rnd == 2 and j < len(pre):
                        st["r2"]["lookup_hit"] += 1


# ---------------- statistics (identical to scripts/laws/int1_score.py signflip_p) ----------------
def signflip_p(d, n_perm=100_000, seed=0, chunk=10_000):
    import numpy as np
    d = np.asarray(d, dtype=np.float64); t_obs = d.mean(); rng = np.random.default_rng(seed); ge = 0
    for start in range(0, n_perm, chunk):
        k = min(chunk, n_perm - start)
        s = rng.integers(0, 2, size=(k, d.size), dtype=np.int8).astype(np.float64) * 2.0 - 1.0
        ge += int(np.count_nonzero(s @ d / d.size >= t_obs - 1e-12))
    return (1 + ge) / (1 + n_perm), float(t_obs)


def paired(rows_x, rows_y, margin):
    def frac(rows):
        d = {}
        for r in rows:
            d.setdefault(tuple(r["combo"]), []).append(r["hit"])
        return {k: sum(v) / len(v) for k, v in d.items()}
    fx, fy = frac(rows_x), frac(rows_y); ks = sorted(set(fx) & set(fy))
    diff = [fx[k] - fy[k] for k in ks]; p, _ = signflip_p([x - margin for x in diff])
    return {"n": len(ks), "diff": round(sum(diff) / max(1, len(ks)), 4), "margin": margin, "p": round(p, 5)}


# ---------------- model ----------------
def load_model(tok_dir=None):
    import torch
    if USE_UNSLOTH:
        assert "transformers" not in sys.modules, "transformers imported before unsloth"
        import unsloth  # noqa: F401
        from unsloth import FastLanguageModel
        mdir = model_dir()
        model, tok = FastLanguageModel.from_pretrained(str(mdir), max_seq_length=1024, dtype=torch.float16, load_in_4bit=False, local_files_only=True)
        torch.manual_seed(SEED)
        model = FastLanguageModel.get_peft_model(model, r=R, lora_alpha=R, lora_dropout=0.0, bias="none", use_gradient_checkpointing="unsloth",
                                                 random_state=SEED, target_modules=TARGETS)
    else:
        from peft import LoraConfig, get_peft_model
        if MODE == "dry":
            from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
            tok = AutoTokenizer.from_pretrained(tok_dir); torch.manual_seed(SEED)
            model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                                 num_key_value_heads=2, tie_word_embeddings=True)); mdir = "random-tiny-qwen2"
        else:
            import peft.import_utils as _piu
            import peft.tuners.lora.torchao as _pta
            _piu.is_torchao_available = _pta.is_torchao_available = lambda: False  # as INT-1
            from transformers import AutoModelForCausalLM, AutoTokenizer
            mdir = model_dir(); tok = AutoTokenizer.from_pretrained(mdir)
            model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float16).cuda()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
        torch.manual_seed(SEED)
        model = get_peft_model(model, LoraConfig(r=R, lora_alpha=R, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok, model, str(mdir)


def load_adapter(model, adir):
    """Load INT-1's saved PEFT adapter into the (HF or Unsloth) PEFT model; strict on LoRA keys; returns a log."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    cfg = json.loads((adir / "adapter_config.json").read_text())
    assert cfg.get("r") == R and cfg.get("lora_alpha") == R and set(cfg.get("target_modules") or []) == set(TARGETS), \
        f"adapter config differs from INT-1 L0 settings: r {cfg.get('r')} alpha {cfg.get('lora_alpha')} targets {cfg.get('target_modules')}"
    raw = (adir / "adapter_model.safetensors").read_bytes()
    want = os.environ.get("INT3_DRY_EXPECT_SHA") if MODE == "dry" else L0_SHA256  # dry: the fake adapter's own sha, same check
    assert sha(raw) == want, f"adapter sha256 {sha(raw)} != expected {want}"
    sd = load_file(str(adir / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    miss = [k for k in getattr(res, "missing_keys", []) if "lora_" in k]; unexp = list(getattr(res, "unexpected_keys", []))
    assert not miss and not unexp, f"adapter keys mismatch: missing lora {miss[:3]} ({len(miss)}), unexpected {unexp[:3]} ({len(unexp)})"
    tsum = float(sum(v.double().abs().sum() for v in sd.values()))
    msum = float(sum(p.detach().double().abs().sum() for n, p in model.named_parameters() if "lora_" in n))
    assert abs(tsum - msum) <= 1e-3 * max(1.0, tsum), f"adapter weights not in model: file {tsum} model {msum}"
    return {"dir": str(adir), "sha256": sha(raw), "tensors": len(sd), "abs_sum": round(tsum, 4), "base_model_name_or_path": cfg.get("base_model_name_or_path"),
            "r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha"), "peft_version": cfg.get("peft_version")}


GC_KEYS = ["do_sample", "temperature", "top_p", "top_k", "min_p", "typical_p", "repetition_penalty", "no_repeat_ngram_size", "eos_token_id", "pad_token_id", "bos_token_id"]


def sampler(model, mdir):
    """As INT-2: temperature 1.0, top_p 1.0 explicit, top_k / repetition_penalty / eos from generation_config.json, logged."""
    f = Path(mdir) / "generation_config.json"; raw = json.loads(f.read_text()) if f.exists() else {}
    kw = {"do_sample": True, "temperature": 1.0, "top_p": 1.0}
    for k in ("top_k", "repetition_penalty", "eos_token_id"):
        if k in raw:
            kw[k] = raw[k]
    gc = getattr(model, "generation_config", None); loaded = {k: getattr(gc, k, None) for k in GC_KEYS} if gc is not None else None
    return kw, {"path": str(f) if f.exists() else None, "file_sha256": sha(f.read_bytes()) if f.exists() else None, "file": raw,
                "loaded_model_generation_config": loaded, "explicit_kwargs": kw, "effective": {**(loaded or {}), **kw}}


def image_versions():
    from importlib import metadata
    out = {}
    for p in ("torch", "transformers", "peft", "accelerate", "torchao", "unsloth"):
        try:
            out[p] = metadata.version(p)
        except Exception:
            out[p] = None
    return out


def gpus_visible():
    try:
        return sum(1 for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.startswith("GPU"))
    except Exception:
        return None


def parent():
    """Offline pinned Unsloth install exactly as int2_kernel.parent (proven on renat-int2-smoke), then a fresh child."""
    WORK.mkdir(parents=True, exist_ok=True); iv = image_versions()
    info = {"use_unsloth": True, "image_versions": iv, "transformers_image": iv["transformers"], "transformers_pinned": TRANSFORMERS_PINNED,
            "t4_cards_visible": gpus_visible()}
    log("ENV-PARENT", json.dumps(info))

    def fail(msg):
        info["error"] = msg; json.dump(info, open(WORK / "int3.json", "w"), indent=1); log("ERROR", msg); sys.exit(2)
    tg = sorted(glob.glob(str(INPUT / "**/unsloth-wheels.tar.gz"), recursive=True)); wd = WORK / "wheels"
    if tg:
        with tarfile.open(tg[0]) as t:
            t.extractall(wd, filter="data")
    else:
        locks = sorted(glob.glob(str(INPUT / "**/unsloth-offline-lock.txt"), recursive=True))
        if not locks:
            fail("Unsloth wheels not found: attach private dataset ronarkim/renat-unsloth-wheels (build_int3.py does)")
        wd = Path(locks[0]).parent
    locks = sorted(wd.rglob("unsloth-offline-lock.txt")); whl = sorted(wd.rglob("*.whl")); info["wheels_found"] = len(whl)
    if not locks or not whl:
        fail(f"wheels dataset incomplete: lock files {len(locks)}, wheels {len(whl)}")
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(whl[0].parent), "--no-deps", "--require-hashes", "-r", str(locks[0])],
                       capture_output=True, text=True)
    info["install"] = {"rc": r.returncode, "seconds": round(time.time() - t, 1), "stderr_tail": r.stderr[-1500:], "stdout_tail": r.stdout[-800:]}
    log("install rc", r.returncode, "in", info["install"]["seconds"], "s; wheels", len(whl))
    if r.returncode != 0:
        fail(f"Unsloth offline install failed (pip rc {r.returncode}); nothing was run.")
    env = {**os.environ, "INT3_T0": repr(T0), "INT3_INSTALL": json.dumps(info), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "0"}
    r2 = subprocess.run([sys.executable, os.path.abspath(__file__), "child"], env=env)
    log("child rc", r2.returncode, "; USED", round((time.time() - T0) / 3600, 3), "h")
    if r2.returncode != 0:
        sys.exit(r2.returncode)


def make_dry_adapter(tok_dir):
    """Dry run only: a tiny-Qwen2 'L0' with random non-zero LoRA weights, laid out as the dataset tar (lora0/ only, no int1.json)."""
    import torch
    tok, model, _ = load_model(tok_dir); g = torch.Generator().manual_seed(1)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = torch.randn(p.shape, generator=g) * 0.02
    tmp = WORK / "dry_ds_src"; model.save_pretrained(tmp / "lora0")
    os.environ["INT3_DRY_EXPECT_SHA"] = sha((tmp / "lora0/adapter_model.safetensors").read_bytes())
    (INPUT / "renat-int1-lora0").mkdir(parents=True, exist_ok=True)
    with tarfile.open(INPUT / "renat-int1-lora0/renat-int1-lora0.tar.gz", "w:gz") as t:  # same layout as the real dataset
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            t.add(tmp / "lora0" / f, arcname=f"lora0/{f}")
    del model


def main():
    if USE_UNSLOTH and not CHILD:
        return parent()
    import torch
    code, data = setup(); _init(code)
    cuda = torch.cuda.is_available() and MODE != "dry"; dev = "cuda" if cuda else "cpu"
    if MODE == "dry":
        torch.set_num_threads(1)
    inst = json.loads(os.environ.get("INT3_INSTALL", "{}")) if CHILD else {}
    rep = {"mode": MODE, "cfg": CFG, "lookup_exact": LOOKUP_EXACT, "lookup_hamming1": LOOKUP_HAMMING1, "ttt_epochs": TTT_EPOCHS, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if cuda else None, "t4_cards_visible": inst.get("t4_cards_visible") or (torch.cuda.device_count() if cuda else 0),
           "t4_cards_used": 1 if cuda else 0, "use_unsloth": USE_UNSLOTH,
           "precision": "FP16 autocast forward/backward + GradScaler, LoRA weights FP32, base FP16; eval FP16" if cuda else "FP32 CPU (dry run)"}
    rep.update({k: v for k, v in inst.items() if k not in rep})
    log("ENV", json.dumps(rep))

    def save(rows=None):
        rep["used_hours"] = round((time.time() - T0) / 3600, 3)
        json.dump(rep, open(WORK / "int3.json", "w"), indent=1)
        if rows is not None:
            with open(WORK / "rows.jsonl", "w") as fo:
                for a in rows:
                    for r in rows[a]:
                        fo.write(json.dumps(r) + "\n")

    pairs = [json.loads(l) for l in open(data / "pairs.jsonl")]
    train_combos = {tuple(k) for k in json.load(open(data / "train_combos.json"))}
    dev_c = [tuple(k) for k in json.load(open(data / "dev_new.json"))][:CFG["n_dev"]]
    dev_all = {tuple(k) for k in json.load(open(data / "dev_new.json"))}
    assert not (dev_all & train_combos)
    assert all(tuple(p["combo"]) in train_combos for p in pairs), "training pair outside the training combinations"
    allowed = dev_all | train_combos  # the only labels present in the kernel; no locked set is ever loaded
    seen_laws = {p["law"] for p in pairs}
    pool_exec = ProcessPoolExecutor(CFG["workers"], initializer=_init, initargs=(code,))
    chk = pairs[:20 if MODE == "dry" else 200]; got = list(pool_exec.map(_exec, [p["law"] for p in chk]))
    rep["parity"] = sum(g.get("cats") == p["combo"] for g, p in zip(got, chk)) / len(chk); log("parity", rep["parity"]); assert rep["parity"] >= 0.97, rep["parity"]
    # determinism of the simulator (justifies LOOKUP_HAMMING1 = 0): re-execute the same laws once more
    got2 = list(pool_exec.map(_exec, [p["law"] for p in chk])); rep["sim_deterministic"] = got == got2; assert rep["sim_deterministic"]

    tok_dir = sorted(glob.glob("/mnt/user-data/uploads/renat-models/*/tokenizer.json"))[0].rsplit("/", 1)[0] if MODE == "dry" else None
    if MODE == "dry":
        make_dry_adapter(tok_dir)
    adir, src, allc = find_adapter(); rep["adapter_candidates"] = allc
    if adir is None:
        rep["error"] = "INT-1 L0 adapter not found: attach private dataset ronarkim/renat-int1-lora0"
        save(); log("ERROR", rep["error"]); sys.exit(2)
    rep["adapter_source"] = src
    rep["int1_L0_valid_rate"] = INT1_L0_VALID; rep["int1_L0_valid_rate_source"] = INT1_L0_VALID_SRC; log("ADAPTER", src, adir, "INT-1 L0 valid rate", rep["int1_L0_valid_rate"], "from", INT1_L0_VALID_SRC)
    if MODE == "full" and rep["int1_L0_valid_rate"] < MIN_L0_VALID:
        rep["stopped"] = f"INT-1 L0 valid rate {rep['int1_L0_valid_rate']} < {MIN_L0_VALID}: round-1 pool too thin (prereg); not run"
        save(); log(rep["stopped"]); return

    tok, model, rep["model_dir"] = load_model(tok_dir)
    rep["transformers_run"] = sys.modules["transformers"].__version__; rep["peft_run"] = sys.modules["peft"].__version__
    if USE_UNSLOTH:
        rep["unsloth_run"] = sys.modules["unsloth"].__version__
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    rep["adapter"] = load_adapter(model, adir); log("L0 loaded", json.dumps(rep["adapter"]))
    l0 = {n: p.detach().clone().cpu() for n, p in model.named_parameters() if p.requires_grad}
    l0_sum = float(sum(v.double().abs().sum() for v in l0.values()))

    def restore_l0():
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(l0[n].to(p.device, p.dtype))
        s = float(sum(p.detach().double().abs().sum() for n, p in model.named_parameters() if p.requires_grad))
        assert abs(s - l0_sum) <= 1e-6 * max(1.0, l0_sum), (s, l0_sum)

    gkw, rep["sampler"] = sampler(model, rep["model_dir"]); log("SAMPLER", json.dumps(rep["sampler"]))

    FLM = None
    if USE_UNSLOTH:
        from unsloth import FastLanguageModel as FLM
    rep["gen_path"] = "hf_generate"; rep["mode_switch_errors"] = []

    def to_infer():
        model.eval()
        if FLM is not None and rep["gen_path"] == "unsloth_for_inference":
            FLM.for_inference(model)

    def to_train():
        if FLM is not None:
            try:
                FLM.for_training(model)
            except Exception as e:
                rep["mode_switch_errors"].append(f"for_training: {type(e).__name__}: {str(e)[:200]}")
        model.train()

    if FLM is not None:  # Unsloth fast inference only if a batched-sampling probe passes (as INT-2)
        try:
            FLM.for_inference(model); model.eval()
            enc = tok([sample_prompt(dev_c[0]), sample_prompt(dev_c[-1]) + "scale="], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            torch.manual_seed(0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                o = model.generate(**enc, **gkw, max_new_tokens=16, pad_token_id=tok.pad_token_id)
            assert o.shape[0] == 2 and o.shape[1] > enc["input_ids"].shape[1], tuple(o.shape)
            rep["gen_path"] = "unsloth_for_inference"
        except Exception as e:
            rep["gen_path"] = f"hf_generate_on_unsloth_model (probe failed: {type(e).__name__}: {str(e)[:300]})"
            try:
                FLM.for_training(model)
            except Exception:
                pass
    log("GEN PATH", rep["gen_path"], "kwargs", gkw)

    def gen(reqs):
        to_infer(); out = []; g = CFG["gen_group"]
        for k in range(0, len(reqs), g):
            grp = reqs[k:k + g]; prompts = [p for _, ps in grp for p in ps]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            torch.manual_seed(zlib.crc32(repr([key for key, _ in grp]).encode()))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                o = model.generate(**enc, **gkw, max_new_tokens=CFG["maxnew"], pad_token_id=tok.pad_token_id)
            txt = [t.split("\n")[0].strip() for t in tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
            j = 0
            for _, ps in grp:
                out.append(txt[j:j + len(ps)]); j += len(ps)
        return out

    gen_r1 = gen
    if MODE == "dry":  # a random model writes no valid law: round-1 samples are replaced by training laws so the pool / TTT paths run
        def gen_r1(reqs):
            o = gen(reqs); r = random.Random(0)
            return [[r.choice(pairs)["law"] for _ in ts] for ts in o]

    def train(data, tag):
        rng = random.Random(SEED); t = time.time(); losses = []; ntok = 0; bs = 2 if MODE == "dry" else BS
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0); scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        to_train()
        for ep in range(TTT_EPOCHS):
            data = data[:]; rng.shuffle(data)
            for i in range(0, len(data), bs):
                b = data[i:i + bs]; P = [tok(sample_prompt(x["combo"]), add_special_tokens=False)["input_ids"] for x in b]
                Y = [tok(x["law"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id] for x in b]
                L = max(len(p) + len(y) for p, y in zip(P, Y)); ids = torch.full((len(b), L), tok.pad_token_id); lab = torch.full((len(b), L), -100); att = torch.zeros((len(b), L), dtype=torch.long)
                for j, (p, y) in enumerate(zip(P, Y)):
                    s = p + y; ids[j, :len(s)] = torch.tensor(s); lab[j, len(p):len(s)] = torch.tensor(y); att[j, :len(s)] = 1
                ntok += int(att.sum())
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev)).loss
                scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                losses.append(round(loss.item(), 4))
                if (i // bs) % 100 == 0:
                    log(tag, "step", i // bs, "loss", losses[-1])
                if late() or (MODE == "dry" and len(losses) >= 3):
                    break
        return {"tag": tag, "examples": len(data), "steps": len(losses), "loss_first": losses[:5], "loss_last": losses[-5:], "seconds": round(time.time() - t, 1),
                "tokens_per_s": round(ntok / max(1e-9, time.time() - t)), "nan_steps": sum(1 for x in losses if x != x),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None, "grad_scale_end": scaler.get_scale() if cuda else None}

    worlds = CFG["worlds"]; allkeys = [(ci, s) for s in worlds for ci in range(len(dev_c))]

    # ---------------- round 1 (shared, runs once) ----------------
    t = time.time(); r1 = {k: new_state() for k in allkeys}
    run_search(r1, allkeys, dev_c, gen_r1, pool_exec, CFG["r1"], lambda ci, s, st: ([], ("S", dev_c[ci], s, st["sims"])), 1)
    r1_log = json.dumps([[list(k), r1[k]["log"]] for k in allkeys]).encode()
    pools, pool_drop = {}, {}
    for s in worlds:
        p, drop = {}, 0
        for ci in range(len(dev_c)):
            for tx, c in r1[(ci, s)]["log"]:
                if c is not None:
                    if tuple(c) in allowed:
                        p.setdefault(tx, c)
                    else:
                        drop += 1
        pools[s] = p; pool_drop[s] = drop
    n1 = max(1, sum(r1[k]["sims"] for k in allkeys))
    rep["round1"] = {"sha256_sample_log": sha(r1_log), "searches": len(allkeys), "hits": sum(r1[k]["hit"] for k in allkeys), "samples": n1,
                     "parse_rate": round(sum(r1[k]["parse"] for k in allkeys) / n1, 4), "valid_rate": round(sum(r1[k]["valid"] for k in allkeys) / n1, 4),
                     "pool_size": {str(s): len(pools[s]) for s in worlds},
                     "pool_dropped_outside_dev_or_train_labels": {str(s): pool_drop[s] for s in worlds},
                     "pool_label_kinds": {str(s): {"dev": sum(tuple(c) in dev_all for c in pools[s].values()), "train": sum(tuple(c) in train_combos for c in pools[s].values())} for s in worlds},
                     "seconds": round(time.time() - t, 1), "deadline_hit": late()}
    log("ROUND1", json.dumps(rep["round1"])); save()

    def clone_r1():
        return {k: json.loads(json.dumps(v)) for k, v in r1.items()}

    def rows_of(arm, st):
        out = []
        for (ci, s) in allkeys:
            x = st[(ci, s)]; want = dev_c[ci]; pool = pools[s]
            out.append({"arm": arm, "combo": list(want), "sseed": s, "hit": x["hit"], "sims": x["sims"], "parse": x["parse"], "valid": x["valid"],
                        "hit_law": x["first"], "hit_by": x["hit_by"], "r2": x["r2"],
                        "pool_exact": any(tuple(c) == want for c in pool.values()), "pool_h1": any(ham(c, want) == 1 for c in pool.values()),
                        "hit_law_in_pool": x["first"] in pool if x["first"] else None, "hit_law_in_train": x["first"] in seen_laws if x["first"] else None})
        return out

    def summarize(rows):
        n = len(rows); hits = [r for r in rows if r["hit"]]; sims = max(1, sum(r["sims"] for r in rows)); q = {k: sum(r["r2"][k] for r in rows) for k in rows[0]["r2"]}
        h2 = [r for r in hits if r["hit_by"] in ("lookup", "model")]; per = {}
        for r in rows:
            per.setdefault(tuple(r["combo"]), []).append(r["hit"])
        return {"searches": n, "hit_rate": round(len(hits) / n, 4), "hits": len(hits), "combos_ever_hit": sum(any(v) for v in per.values()), "mean_sims": round(sims / n, 1),
                "parse_rate": round(sum(r["parse"] for r in rows) / sims, 4), "valid_rate": round(sum(r["valid"] for r in rows) / sims, 4),
                "hits_by": {k: sum(r["hit_by"] == k for r in hits) for k in ("r1", "lookup", "model")},
                "novel_hits": sum(1 for r in hits if not r["hit_law_in_train"] and not r["hit_law_in_pool"]),
                "round2": {"samples": q["sims"], "parse_rate": round(q["parse"] / max(1, q["sims"]), 4), "valid_rate": round(q["valid"] / max(1, q["sims"]), 4),
                           "mean_matched_attrs_valid": round(q["match"] / max(1, q["valid"]), 3), "lookup_execs": q["lookup"], "lookup_hits": q["lookup_hit"],
                           "model_samples": q["model"], "pool_copy_rate": round(q["copy"] / max(1, q["model"]), 4),
                           "hits": len(h2), "hits_with_h1_pool_law_frac": round(sum(r["pool_h1"] for r in h2) / max(1, len(h2)), 4)}}

    rows = {}; budget = CFG["budget"]

    def plan_l0(ci, s, st):
        return [], ("S", dev_c[ci], s, st["sims"])

    def plan_lookup(tag):
        def f(ci, s, st):
            pre = []
            if not st["looked"]:
                st["looked"] = True; pre = lookup(pools[s], dev_c[ci], s)
            return pre, (tag, dev_c[ci], s, st["sims"])
        return f

    # ---------------- arm S ----------------
    t = time.time(); st = clone_r1(); run_search(st, allkeys, dev_c, gen, pool_exec, budget, plan_l0, 2, pools)
    arm_st = {"S": st}; rows["S"] = rows_of("S", st); rep["S"] = summarize(rows["S"]); rep["S"]["seconds"] = round(time.time() - t, 1); rep["S"]["deadline_hit"] = late()
    log("S", json.dumps(rep["S"])); save(rows)
    # ---------------- arm P ----------------
    t = time.time(); st = clone_r1(); run_search(st, allkeys, dev_c, gen, pool_exec, budget, plan_lookup("S"), 2, pools)
    arm_st["P"] = st; rows["P"] = rows_of("P", st); rep["P"] = summarize(rows["P"]); rep["P"]["seconds"] = round(time.time() - t, 1); rep["P"]["deadline_hit"] = late()
    log("P", json.dumps(rep["P"])); save(rows)
    # ---------------- arm TP: one fit per world from L0, on that world's pool only ----------------
    t = time.time(); st = clone_r1(); rep["ttt"] = {}
    for s in worlds:
        if late():
            break
        restore_l0()
        by = {}
        for tx, c in pools[s].items():
            by.setdefault(tuple(c), []).append(tx)
        rng = random.Random(SEED + s); own = []
        for c in sorted(by):
            xs = sorted(by[c]); rng.shuffle(xs); own += [{"combo": list(c), "law": x} for x in xs[:CFG["ttt_cap"]]]
        assert all(x["law"] in pools[s] and tuple(pools[s][x["law"]]) == tuple(x["combo"]) for x in own), "TTT data outside world's own pool"
        assert all(tuple(x["combo"]) in allowed for x in own)
        replay = rng.sample(pairs, min(len(pairs), len(own))) if own else []
        data_s = own + [{"combo": p["combo"], "law": p["law"]} for p in replay]
        info = {"world": s, "own": len(own), "replay": len(replay), "combos": len(by), "data_sha256": sha(json.dumps(data_s).encode()),
                "other_worlds_laws_in_data": sum(1 for x in own if any(x["law"] in pools[w] and w != s for w in worlds))}  # same law can recur across worlds: counted, not removed (each world's fit sees only its own pool)
        info["train"] = train(data_s, f"ttt{s}") if data_s else None
        log("TTT", json.dumps(info)); rep["ttt"][str(s)] = info
        keys_s = [k for k in allkeys if k[1] == s]
        run_search(st, keys_s, dev_c, gen, pool_exec, budget, plan_lookup("T"), 2, pools)
        save()
    restore_l0(); to_infer()
    arm_st["TP"] = st; rows["TP"] = rows_of("TP", st); rep["TP"] = summarize(rows["TP"]); rep["TP"]["seconds"] = round(time.time() - t, 1); rep["TP"]["deadline_hit"] = late()
    log("TP", json.dumps(rep["TP"])); save(rows)
    # round 1 identical in every arm: each arm's per-search log starts with exactly the shared round-1 log
    rep["round1_identical_across_arms"] = all(arm_st[a][k]["log"][:len(r1[k]["log"])] == r1[k]["log"] for a in arm_st for k in allkeys)
    assert rep["round1_identical_across_arms"]
    rep["TP_vs_P"] = paired(rows["TP"], rows["P"], 0.03); rep["P_vs_S"] = paired(rows["P"], rows["S"], 0.03); rep["TP_vs_S"] = paired(rows["TP"], rows["S"], 0.0)
    log("TP vs P (m 0.03)", rep["TP_vs_P"], "| P vs S (m 0.03)", rep["P_vs_S"], "| TP vs S (m 0)", rep["TP_vs_S"])
    rep["total_s"] = round(time.time() - T0); log("USED", round(rep["total_s"] / 3600, 3), "h on", rep["t4_cards_used"], "of", rep["t4_cards_visible"], "visible T4, precision", rep["precision"])
    save(rows); print(json.dumps({k: v for k, v in rep.items() if k not in ("sampler",)}, indent=1)[:20000])
    pool_exec.shutdown()


if __name__ == "__main__":
    main()
