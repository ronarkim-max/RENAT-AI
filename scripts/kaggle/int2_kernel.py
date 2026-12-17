"""INT-2 (research/genesis/int2-2026-12-17/PREREG-INT2-draft.md, DRAFT): SOAR's *refinement* operator for laws, on one
Kaggle T4, derived from int1_kernel.py (same execution, search and logging protocol). Internet off, image packages only.
Inputs: private dataset ronarkim/renat-int2 (own code: genesis law simulator subset + Rust law-sim binary + int1/int2 data
modules; own data: INT-1 sampling pairs, INT-2 hindsight refinement pairs, train combos, dev_new) and the official Kaggle
model qwen-lm/qwen2.5 (0.5b-instruct).
One LoRA is trained on BOTH tasks (sampling: target -> law; refinement: target + previous law + measured attributes -> law),
same hyperparameters as INT-1. Arms on dev_new (105 unseen combinations x 5 searches, 100 executions per search, every
sample counts, hit = all 6 attributes match):
  S   sampling only (= INT-1 L0 protocol, with the joint LoRA)
  SR  first SAMPLE_CHUNKS chunk(s) sampled exactly as S (same seeds -> same first chunk), every later chunk refines:
      each of the chunk's samples picks a parent among this search's executed VALID laws by REX (Thompson sampling on the
      parent's fraction of matching attributes, C=20, as SOAR), the prompt shows the parent and its per-attribute ok/x.
      No valid parent yet -> that chunk is sampled.
Modes: smoke (Kaggle, tiny), full (Kaggle), dry (local CPU: tiny random Qwen2, no downloads; `INT2_LOCAL=1`).
USE_UNSLOTH (engineering speed change only; loss, data, LoRA settings, loop and protocol unchanged): the parent process
installs the 27 pinned wheels of private dataset ronarkim/renat-unsloth-wheels offline exactly as
scripts/kaggle/unsloth_offline_smoke.py (--no-index --no-deps --require-hashes), then reruns this file as `child` in a fresh
process (unsloth must be imported before transformers). The child loads with FastLanguageModel (fp16, no 4-bit,
local_files_only) and generates through FastLanguageModel.for_inference if a batched-sampling probe passes.
Sampler parity with INT-1: INT-1 passed only temperature=1.0, top_p=1.0, so top_k / repetition_penalty / eos came from the
model's generation_config.json. INT-2 reads that file, logs it (sha256) and passes those values explicitly on both paths."""
import glob
import hashlib
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MODE = os.environ.get("INT2_MODE", "full")
CFG = {"dry": dict(n_dev=2, searches=1, epochs=1, max_pairs=16, max_refine=16, chunk=4, budget=12, maxnew=48, gen_group=2),
       "smoke": dict(n_dev=6, searches=2, epochs=1, max_pairs=600, max_refine=600, chunk=10, budget=30, maxnew=200, gen_group=16),
       "full": dict(n_dev=105, searches=5, epochs=2, max_pairs=None, max_refine=None, chunk=25, budget=100, maxnew=200, gen_group=16)}[MODE]
SEED = 3407; LR = 2e-4; R = 32; BS = 16; SAMPLE_CHUNKS = 2; PARENT = "rex"; REX_C = 20
KEYS = ["pace", "regularity", "memory", "gain", "step", "drift"]
LOCAL = os.environ.get("INT2_LOCAL") == "1"
USE_UNSLOTH = True  # INT-2 default; env INT2_UNSLOTH=0 selects the plain HF + PEFT path; dry mode (CPU) is always HF
USE_UNSLOTH = USE_UNSLOTH and os.environ.get("INT2_UNSLOTH", "1") == "1" and MODE != "dry"
CHILD = len(sys.argv) > 1 and sys.argv[1] == "child"
TRANSFORMERS_PINNED = "5.18.0"  # transformers version in scripts/kaggle/unsloth-offline-lock.txt
WORK = Path(os.environ.get("INT2_WORK", "/kaggle/working/int2")); T0 = float(os.environ.get("INT2_T0", time.time()))  # child keeps the kernel's start
DEADLINE = 12 * 3600 - 1800  # self-deadline: 30 min before Kaggle's 12 h limit; every loop checks it, results are written per arm


def log(*a):
    print(f"[{round(time.time() - T0)}s]", *a, flush=True)


def setup():
    """-> (code root, data dir). Kaggle: unpack renat-int2.tar.gz. Local dry: repo root, data from var/int1 + var/int2."""
    WORK.mkdir(parents=True, exist_ok=True)
    if LOCAL:
        root = Path(__file__).resolve().parents[2]; d = WORK / "data"; d.mkdir(exist_ok=True)
        for f in ("pairs.jsonl", "train_combos.json", "dev_new.json"):
            (d / f).write_bytes((root / "var/int1/data" / f).read_bytes())
        (d / "refine_pairs.jsonl").write_bytes((root / "var/int2/data/refine_pairs.jsonl").read_bytes())
        return root, d
    tgz = sorted(glob.glob("/kaggle/input/**/renat-int2.tar.gz", recursive=True)); code = WORK / "code"
    if tgz:
        with tarfile.open(tgz[0]) as t:
            t.extractall(code, filter="data")
    elif not code.exists():  # Kaggle may have auto-extracted the archive (read-only input): copy it out
        import shutil
        src = Path(sorted(glob.glob("/kaggle/input/**/scripts/laws/int2_data.py", recursive=True))[0]).parents[2]; shutil.copytree(src, code)
    os.chmod(code / "rust/renat-core/target/release/renat", 0o755)
    return code, code / "data"


# ---------------- execution (CPU pool; each worker has its own Rust law-sim process) — as int1_kernel ----------------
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


# prompts: identical strings to scripts/laws/int2_data.py (sample_prompt == int1_kernel.prompt)
def target_line(combo):
    return "target: " + " ".join(f"{k}={v}" for k, v in zip(KEYS, combo))


def sample_prompt(combo):
    return target_line(combo) + "\nlaw: "


def refine_prompt(target, prev_law, prev_combo):
    m = sum(a == b for a, b in zip(prev_combo, target))
    fb = "measured: " + " ".join(f"{k}={a}({'ok' if a == b else 'x'})" for k, a, b in zip(KEYS, prev_combo, target)) + f" ; {m}/6"
    return target_line(target) + "\nprevious: " + prev_law + "\n" + fb + "\nlaw: "


def pick_parents(cands, n, rng):
    """REX (SOAR): theta_i ~ Beta(1 + C h_i, 1 + C (1 - h_i) + N_i), argmax; h = matching attributes / 6, N = times refined.
    PARENT='best': highest h, ties at random. Mutates N."""
    out = []
    for _ in range(n):
        if PARENT == "best":
            hb = max(c["h"] for c in cands); i = rng.choice([j for j, c in enumerate(cands) if c["h"] == hb])
        else:
            i = max(range(len(cands)), key=lambda j: rng.betavariate(1 + REX_C * cands[j]["h"], 1 + REX_C * (1 - cands[j]["h"]) + cands[j]["N"]))
        cands[i]["N"] += 1; out.append(cands[i])
    return out


def run_search(arm, want_list, gen, pool, seeds, refine):
    """Every search: chunks of CFG['chunk'] samples, executed in order, stops at the first exact hit or the budget.
    refine=False: every chunk sampled (S). refine=True: chunks after SAMPLE_CHUNKS refine executed valid laws (SR).
    gen(list of (seed key, [prompt]*chunk)) -> list of [text]*chunk."""
    state = {(ci, s): {"sims": 0, "hit": False, "first": None, "parse": 0, "valid": 0, "cands": [], "chunks": 0, "ref": [0, 0, 0, 0]}
             for ci in range(len(want_list)) for s in seeds}
    while True:
        todo = [k for k, v in state.items() if not v["hit"] and v["sims"] < CFG["budget"]]
        if not todo or time.time() - T0 > DEADLINE:
            break
        reqs = []; parents = []
        for ci, s in todo:
            st = state[(ci, s)]; want = want_list[ci]
            if refine and st["chunks"] >= SAMPLE_CHUNKS and st["cands"]:
                rng = random.Random(f"P|{want}|{s}|{st['sims']}"); ps = pick_parents(st["cands"], CFG["chunk"], rng)
                reqs.append((("R", want, s, st["sims"]), [refine_prompt(want, p["t"], p["cats"]) for p in ps])); parents.append(ps)
            else:  # the sampling key does not depend on the arm: S and SR draw the same first chunk
                reqs.append((("S", want, s, st["sims"]), [sample_prompt(want)] * CFG["chunk"])); parents.append(None)
        texts = gen(reqs)
        flat = [t for ts in texts for t in ts]; res = list(pool.map(_exec, flat, chunksize=8)); i = 0
        for (ci, s), ts, ps in zip(todo, texts, parents):
            st = state[(ci, s)]; want = list(want_list[ci]); st["chunks"] += 1
            for j, t in enumerate(ts):
                r = res[i]; i += 1
                if st["hit"] or st["sims"] >= CFG["budget"]:
                    continue
                st["sims"] += 1; st["parse"] += r["parse"]; st["valid"] += r.get("valid", False); c = r.get("cats")
                if ps is not None:  # refinement diagnostics: samples, copies of the parent, valid, better than the parent
                    st["ref"][0] += 1; st["ref"][1] += t == ps[j]["t"]
                    if c:
                        st["ref"][2] += 1; st["ref"][3] += sum(a == b for a, b in zip(c, want)) / 6 > ps[j]["h"]
                if c:
                    st["cands"].append({"t": t, "cats": c, "h": sum(a == b for a, b in zip(c, want)) / 6, "N": 0})
                if c == want:
                    st["hit"] = True; st["first"] = t
    rows = [{"arm": arm, "combo": list(want_list[ci]), "sseed": s, "hit": st["hit"], "sims": st["sims"], "parse": st["parse"], "valid": st["valid"],
             "hit_law": st["first"], "best_h": max([c["h"] for c in st["cands"]], default=None), "ref": st["ref"]} for (ci, s), st in state.items()]
    return rows


def summarize(rows, seen):
    n = len(rows); hits = [r for r in rows if r["hit"]]; sims = max(1, sum(r["sims"] for r in rows)); per_combo = {}
    for r in rows:
        per_combo.setdefault(tuple(r["combo"]), []).append(r["hit"])
    ref = [sum(r["ref"][i] for r in rows) for i in range(4)]
    return {"searches": n, "hit_rate": round(len(hits) / n, 4), "combos_ever_hit": sum(any(v) for v in per_combo.values()), "mean_sims": round(sims / n, 1),
            "parse_rate": round(sum(r["parse"] for r in rows) / sims, 4), "valid_rate": round(sum(r["valid"] for r in rows) / sims, 4),
            "hit_laws_novel": sum(1 for r in hits if r["hit_law"] not in seen), "hits": len(hits),
            "refine": {"samples": ref[0], "parent_copy_rate": round(ref[1] / max(1, ref[0]), 4), "valid_rate": round(ref[2] / max(1, ref[0]), 4),
                       "better_than_parent_rate": round(ref[3] / max(1, ref[0]), 4)}}


def paired_test(rows_a, rows_b, n_perm=20000, seed=0):
    """One-sided paired sign-flip permutation over combinations: per-combination hit fraction, H1 mean(b - a) > 0."""
    import numpy as np
    def frac(rows):
        d = {}
        for r in rows:
            d.setdefault(tuple(r["combo"]), []).append(r["hit"])
        return {k: sum(v) / len(v) for k, v in d.items()}
    fa, fb = frac(rows_a), frac(rows_b); ks = sorted(set(fa) & set(fb)); diff = np.array([fb[k] - fa[k] for k in ks]); obs = diff.mean()
    rng = np.random.default_rng(seed); sg = rng.choice([-1.0, 1.0], size=(n_perm, len(ks)))
    return {"combos": len(ks), "mean_diff": round(float(obs), 4), "p_one_sided": round(float(((sg * diff).mean(1) >= obs - 1e-12).mean()), 5)}


TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def model_dir():
    return Path(sorted(glob.glob("/kaggle/input/**/config.json", recursive=True), key=len)[0]).parent


def load_model_unsloth():
    """Same r / alpha / targets / seed as INT-1 and the HF path; Unsloth gradient checkpointing (as the proven offline smoke)."""
    assert "transformers" not in sys.modules, "transformers imported before unsloth"
    import torch
    import unsloth  # noqa: F401  (must precede transformers)
    from unsloth import FastLanguageModel
    mdir = model_dir()
    model, tok = FastLanguageModel.from_pretrained(str(mdir), max_seq_length=1024, dtype=torch.float16, load_in_4bit=False, local_files_only=True)
    torch.manual_seed(SEED)
    model = FastLanguageModel.get_peft_model(model, r=R, lora_alpha=R, lora_dropout=0.0, bias="none", use_gradient_checkpointing="unsloth",
                                             random_state=SEED, target_modules=TARGETS)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok, model, str(mdir)


def load_model(tok_dir=None):
    if USE_UNSLOTH:
        return load_model_unsloth()
    import torch
    from peft import LoraConfig, get_peft_model
    if MODE == "dry":  # tiny random Qwen2 on CPU; a local Qwen-family tokenizer (no download)
        from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
        tok = AutoTokenizer.from_pretrained(tok_dir)
        torch.manual_seed(SEED)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True))
        mdir = "random-tiny-qwen2"
    else:
        import peft.import_utils as _piu
        import peft.tuners.lora.torchao as _pta
        _piu.is_torchao_available = _pta.is_torchao_available = lambda: False  # image torchao 0.10 < peft's 0.16 floor; no torchao layers are used
        from transformers import AutoModelForCausalLM, AutoTokenizer
        mdir = model_dir()
        tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float16).cuda()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(SEED)
    model = get_peft_model(model, LoraConfig(r=R, lora_alpha=R, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"))
    return tok, model, str(mdir)


GC_KEYS = ["do_sample", "temperature", "top_p", "top_k", "min_p", "typical_p", "repetition_penalty", "no_repeat_ngram_size", "eos_token_id", "pad_token_id", "bos_token_id"]


def sampler(model, mdir):
    """-> (generate kwargs, log). INT-1 = generate(do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens, pad_token_id) on
    a model whose generation_config came from <mdir>/generation_config.json. INT-2 passes temperature/top_p as INT-1 and the
    file's top_k / repetition_penalty / eos_token_id explicitly, so the effective sampler equals INT-1's whatever the loader
    (HF or Unsloth) or transformers version does to model.generation_config. The file's sha256 is logged for comparison."""
    f = Path(mdir) / "generation_config.json"; raw = json.loads(f.read_text()) if f.exists() else {}
    kw = {"do_sample": True, "temperature": 1.0, "top_p": 1.0}
    for k in ("top_k", "repetition_penalty", "eos_token_id"):
        if k in raw:
            kw[k] = raw[k]
    gc = getattr(model, "generation_config", None)
    loaded = {k: getattr(gc, k, None) for k in GC_KEYS} if gc is not None else None
    match = None if not raw or loaded is None else {k: loaded.get(k) == raw[k] for k in GC_KEYS if k in raw}
    lg = {"path": str(f) if f.exists() else None, "file_sha256": hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None, "file": raw,
          "loaded_model_generation_config": loaded, "loaded_matches_file": match, "explicit_kwargs": kw,
          "effective": {**(loaded or {}), **kw}}
    return kw, lg


def image_versions():
    from importlib import metadata
    out = {}
    for p in ("torch", "transformers", "peft", "accelerate", "torchao", "unsloth"):
        try:
            out[p] = metadata.version(p)
        except Exception:
            out[p] = None
    return out


def parent():
    """USE_UNSLOTH: offline pinned install (as unsloth_offline_smoke.py, proven on Kaggle internet-off), then a fresh child."""
    WORK.mkdir(parents=True, exist_ok=True); iv = image_versions()
    try:
        gpus = sum(1 for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.startswith("GPU"))
    except Exception:
        gpus = None
    info = {"use_unsloth": True, "image_versions": iv, "transformers_image": iv["transformers"], "transformers_pinned": TRANSFORMERS_PINNED,
            "transformers_image_equals_pinned": iv["transformers"] == TRANSFORMERS_PINNED, "t4_cards_visible": gpus}
    log("ENV-PARENT", json.dumps(info))

    def fail(msg):
        info["error"] = msg; json.dump(info, open(WORK / "int2.json", "w"), indent=1); log("ERROR", msg); sys.exit(2)
    tg = sorted(glob.glob("/kaggle/input/**/unsloth-wheels.tar.gz", recursive=True)); wd = WORK / "wheels"
    if tg:
        with tarfile.open(tg[0]) as t:
            t.extractall(wd, filter="data")
    else:  # Kaggle may have auto-extracted the archive
        locks = sorted(glob.glob("/kaggle/input/**/unsloth-offline-lock.txt", recursive=True))
        if not locks:
            fail("Unsloth wheels not found: attach private dataset ronarkim/renat-unsloth-wheels (build_int2.py does)")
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
        print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
        fail(f"Unsloth offline install failed (pip rc {r.returncode}); no training was run. Set INT2_UNSLOTH=0 only with a recorded decision.")
    env = {**os.environ, "INT2_T0": repr(T0), "INT2_INSTALL": json.dumps(info), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "0"}
    r2 = subprocess.run([sys.executable, os.path.abspath(__file__), "child"], env=env)  # output streams to the kernel log
    log("child rc", r2.returncode, "; USED", round((time.time() - T0) / 3600, 3), "h")
    if r2.returncode != 0:
        sys.exit(r2.returncode)


def main():
    if USE_UNSLOTH and not CHILD:
        return parent()
    import torch
    code, data = setup(); _init(code)
    cuda = torch.cuda.is_available() and MODE != "dry"; dev = "cuda" if cuda else "cpu"
    inst = json.loads(os.environ.get("INT2_INSTALL", "{}")) if CHILD else {}
    rep = {"mode": MODE, "cfg": CFG, "sample_chunks": SAMPLE_CHUNKS, "parent": PARENT, "rex_c": REX_C, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if cuda else None, "t4_cards_visible": inst.get("t4_cards_visible") or torch.cuda.device_count(),
           "t4_cards_used": 1 if cuda else 0, "use_unsloth": USE_UNSLOTH,
           "precision": "FP16 autocast forward/backward + GradScaler, LoRA weights FP32, base FP16; eval FP16" if cuda else "FP32 CPU (dry run)"}
    rep.update({k: v for k, v in inst.items() if k not in rep})
    if not CHILD:
        iv = image_versions(); rep.update({"image_versions": iv, "transformers_image": iv["transformers"], "transformers_pinned": TRANSFORMERS_PINNED,
                                           "transformers_image_equals_pinned": iv["transformers"] == TRANSFORMERS_PINNED})
    log("ENV", json.dumps(rep))
    pairs = [json.loads(l) for l in open(data / "pairs.jsonl")]; refs = [json.loads(l) for l in open(data / "refine_pairs.jsonl")]
    if CFG["max_pairs"]:
        pairs = pairs[:CFG["max_pairs"]]
    if CFG["max_refine"]:
        refs = refs[:CFG["max_refine"]]
    train_combos = {tuple(k) for k in json.load(open(data / "train_combos.json"))}
    dev_c = [tuple(k) for k in json.load(open(data / "dev_new.json"))][:CFG["n_dev"]]
    assert not (set(dev_c) & train_combos)
    assert all(tuple(p["target"]) in train_combos and tuple(p["prev_combo"]) in train_combos for p in refs), "refinement pair outside the training combinations"
    seen_laws = {p["law"] for p in pairs} | {p["law"] for p in refs} | {p["prev"] for p in refs}
    pool = ProcessPoolExecutor(1 if MODE == "dry" else 4, initializer=_init, initargs=(code,))
    chk = pairs[:20 if MODE == "dry" else 200]; got = list(pool.map(_exec, [p["law"] for p in chk]))
    rep["parity"] = sum(g.get("cats") == p["combo"] for g, p in zip(got, chk)) / len(chk); log("parity", rep["parity"]); assert rep["parity"] >= 0.97, rep["parity"]

    tok_dir = sorted(glob.glob("/mnt/user-data/uploads/renat-models/*/tokenizer.json"))[0].rsplit("/", 1)[0] if MODE == "dry" else None
    tok, model, rep["model_dir"] = load_model(tok_dir)
    rep["transformers_run"] = sys.modules["transformers"].__version__; rep["peft_run"] = sys.modules["peft"].__version__
    if USE_UNSLOTH:
        rep["unsloth_run"] = sys.modules["unsloth"].__version__
    gkw, rep["sampler"] = sampler(model, rep["model_dir"]); log("SAMPLER", json.dumps(rep["sampler"]))
    log("ENV versions: transformers image", rep.get("transformers_image"), "run", rep["transformers_run"], "pinned", TRANSFORMERS_PINNED)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0); scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    data_all = [{"p": sample_prompt(x["combo"]), "y": x["law"], "task": "S"} for x in pairs] + \
               [{"p": refine_prompt(x["target"], x["prev"], x["prev_combo"]), "y": x["law"], "task": "R"} for x in refs]

    def train(data, epochs, tag):
        rng = random.Random(SEED); t = time.time(); losses = []; ntok = 0; bs = 2 if MODE == "dry" else BS
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        for ep in range(epochs):
            data = data[:]; rng.shuffle(data); model.train()
            for i in range(0, len(data), bs):
                b = data[i:i + bs]; P = [tok(x["p"], add_special_tokens=False)["input_ids"] for x in b]
                Y = [tok(x["y"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id] for x in b]
                L = max(len(p) + len(y) for p, y in zip(P, Y)); ids = torch.full((len(b), L), tok.pad_token_id); lab = torch.full((len(b), L), -100); att = torch.zeros((len(b), L), dtype=torch.long)
                for j, (p, y) in enumerate(zip(P, Y)):
                    s = p + y; ids[j, :len(s)] = torch.tensor(s); lab[j, len(p):len(s)] = torch.tensor(y); att[j, :len(s)] = 1
                ntok += int(att.sum())
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev)).loss
                scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                losses.append(round(loss.item(), 4))
                if (i // bs) % 200 == 0:
                    log(tag, "ep", ep, "step", i // bs, "loss", losses[-1])
                if time.time() - T0 > DEADLINE or (MODE == "dry" and len(losses) >= 2):
                    break
        return {"tag": tag, "examples": len(data), "steps": len(losses), "loss_first": losses[:5], "loss_last": losses[-5:], "seconds": round(time.time() - t),
                "tokens_per_s": round(ntok / max(1e-9, time.time() - t)), "nan_steps": sum(1 for x in losses if x != x),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None, "grad_scale_end": scaler.get_scale() if cuda else None}

    rep["train_data"] = {"sampling": len(pairs), "refinement": len(refs)}
    rep["train"] = train(data_all, CFG["epochs"], "train"); log(rep["train"]); model.save_pretrained(WORK / "lora")

    rep["gen_path"] = "hf_generate"
    if USE_UNSLOTH:  # Unsloth's fast inference, only if a batched-sampling probe (left padding, different prompt lengths) works
        from unsloth import FastLanguageModel
        try:
            FastLanguageModel.for_inference(model); model.eval()
            x = refs[0] if refs else {"target": dev_c[0], "prev": pairs[0]["law"], "prev_combo": dev_c[0]}
            enc = tok([sample_prompt(dev_c[0]), refine_prompt(x["target"], x["prev"], x["prev_combo"])], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            torch.manual_seed(0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                o = model.generate(**enc, **gkw, max_new_tokens=16, pad_token_id=tok.pad_token_id)
            assert o.shape[0] == 2 and o.shape[1] > enc["input_ids"].shape[1], tuple(o.shape)
            rep["gen_path"] = "unsloth_for_inference"
        except Exception as e:
            rep["gen_path"] = f"hf_generate_on_unsloth_model (for_inference probe failed: {type(e).__name__}: {str(e)[:300]})"
            try:
                FastLanguageModel.for_training(model)
            except Exception:
                pass
    log("GEN PATH", rep["gen_path"], "kwargs", gkw)

    def gen(tag):
        def f(reqs):
            model.eval(); out = []; g = CFG["gen_group"]
            for k in range(0, len(reqs), g):  # g searches x chunk samples per generate call
                grp = reqs[k:k + g]; prompts = [p for _, ps in grp for p in ps]
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                torch.manual_seed(zlib.crc32(repr([key for key, _ in grp]).encode()))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    o = model.generate(**enc, **gkw, max_new_tokens=CFG["maxnew"], pad_token_id=tok.pad_token_id)
                txt = [t.split("\n")[0].strip() for t in tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
                n = CFG["chunk"]; out += [txt[j * n:(j + 1) * n] for j in range(len(grp))]
            return out
        if MODE == "dry":  # a random model writes no valid law: seed sampled chunks with training laws so the refine path runs
            def fd(reqs):
                o = f(reqs); r = random.Random(0)
                return [[r.choice(pairs)["law"] for _ in ts] if key[0] == "S" else ts for (key, _), ts in zip(reqs, o)]
            return fd
        return f

    seeds = list(range(CFG["searches"])); rows = {}
    for arm, refine in (("S", False), ("SR", True)):
        t = time.time(); rows[arm] = run_search(arm, dev_c, gen(arm), pool, seeds, refine); rep[arm] = summarize(rows[arm], seen_laws)
        rep[arm]["seconds"] = round(time.time() - t); rep[arm]["deadline_hit"] = time.time() - T0 > DEADLINE; log(arm, rep[arm])
        with open(WORK / "rows.jsonl", "w") as fo:  # checkpoint after each arm
            for a in rows:
                for r in rows[a]:
                    fo.write(json.dumps(r) + "\n")
        json.dump(rep, open(WORK / "int2.json", "w"), indent=1)
    rep["SR_vs_S"] = paired_test(rows["S"], rows["SR"]); log("SR vs S", rep["SR_vs_S"])
    rep["total_s"] = round(time.time() - T0); rep["used_hours"] = round(rep["total_s"] / 3600, 3)
    log("USED", rep["used_hours"], "h on", rep["t4_cards_used"], "T4, precision", rep["precision"])
    json.dump(rep, open(WORK / "int2.json", "w"), indent=1); print(json.dumps(rep, indent=1))
    pool.shutdown()


if __name__ == "__main__":
    main()
