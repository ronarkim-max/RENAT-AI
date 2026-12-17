"""INT-1 (research/genesis/int1-2026-12-17/PREREG-INT1.md): SOAR-style internalisation of RENAT's law-search experience
into a pretrained LLM, on one Kaggle T4. Internet off. Inputs: private dataset ronarkim/renat-int1 (own code: genesis
law simulator subset + Rust law-sim binary + hindsight pairs + train combos + dev_new) and the official Kaggle model
qwen-lm/qwen2.5 (0.5b-instruct).
Arms on dev_new (105 unseen combinations x 5 searches, 100 executions per search, every sample counts):
  R  retrieval: laws of the training combinations nearest to the target (Hamming on the 6 attributes)
  L0 LoRA-trained LLM writes the law directly (no library, no composition operator)
  L1 L0 after one self-improvement round (own samples on TRAINING prompts, executed, hindsight-relabelled onto
     training combinations only), fresh search seeds 5-9
E1 reference on the same 105 x 5 x 100 protocol: A 0.2286, A0 0.1524, B 0.0914, C 0.0743 (var/e1/dev3-eval.jsonl)."""
import glob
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

MODE = "full"
CFG = {"smoke": dict(n_dev=6, searches=2, epochs=1, max_pairs=600, chunk=10, budget=20, r1_per_combo=4, r1_epochs=1),
       "full": dict(n_dev=105, searches=5, epochs=2, max_pairs=None, chunk=25, budget=100, r1_per_combo=50, r1_epochs=1)}[MODE]
SEED = 3407; LR = 2e-4; R = 32; BS = 16; MAXNEW = 200
WORK = Path("/kaggle/working/int1"); T0 = time.time(); DEADLINE = 11.5 * 3600 - 1800


def log(*a):
    print(f"[{round(time.time() - T0)}s]", *a, flush=True)


def setup():
    WORK.mkdir(parents=True, exist_ok=True)
    tgz = sorted(glob.glob("/kaggle/input/**/renat-int1.tar.gz", recursive=True))
    code = WORK / "code"
    if tgz:
        with tarfile.open(tgz[0]) as t:
            t.extractall(code, filter="data")
    elif not code.exists():  # Kaggle may have auto-extracted the archive (read-only input): copy it out
        import shutil
        src = Path(sorted(glob.glob("/kaggle/input/**/scripts/laws/int1_data.py", recursive=True))[0]).parents[2]; shutil.copytree(src, code)
    os.chmod(code / "rust/renat-core/target/release/renat", 0o755)
    return code


# ---------------- execution (CPU pool; each worker has its own Rust law-sim process) ----------------
_CODE = None


def _init(code):
    global _CODE
    _CODE = code; sys.path[:0] = [str(code), str(code / "scripts/laws")]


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


KEYS = ["pace", "regularity", "memory", "gain", "step", "drift"]


def prompt(combo):
    return "target: " + " ".join(f"{k}={v}" for k, v in zip(KEYS, combo)) + "\nlaw: "


def run_search(arm, want_list, sampler, pool, seeds):
    """Every search: chunks of CFG['chunk'] samples, executed in order, stops at the first exact hit or the budget."""
    rows = []; state = {(ci, s): {"sims": 0, "hit": False, "first": None} for ci in range(len(want_list)) for s in seeds}
    while True:
        todo = [k for k, v in state.items() if not v["hit"] and v["sims"] < CFG["budget"]]
        if not todo or time.time() - T0 > DEADLINE:
            break
        texts = sampler([(want_list[ci], s, state[(ci, s)]["sims"]) for ci, s in todo])
        flat = [t for ts in texts for t in ts]; res = list(pool.map(_exec, flat, chunksize=8)); i = 0
        for (ci, s), ts in zip(todo, texts):
            st = state[(ci, s)]
            for t in ts:
                r = res[i]; i += 1
                if st["hit"] or st["sims"] >= CFG["budget"]:
                    continue
                st["sims"] += 1; st.setdefault("parse", 0); st.setdefault("valid", 0); st["parse"] += r["parse"]; st["valid"] += r.get("valid", False)
                st.setdefault("achieved", []).append((t, r.get("cats")))
                if r.get("cats") == list(want_list[ci]):
                    st["hit"] = True; st["first"] = t
    for (ci, s), st in state.items():
        rows.append({"arm": arm, "combo": list(want_list[ci]), "sseed": s, "hit": st["hit"], "sims": st["sims"], "parse": st.get("parse", 0),
                     "valid": st.get("valid", 0), "hit_law": st["first"]})
    return rows, state


def main():
    import numpy as np
    import torch
    code = setup(); _init(code); import int1_data as D  # noqa: F401
    rep = {"mode": MODE, "cfg": CFG, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "t4_cards_visible": torch.cuda.device_count(), "t4_cards_used": 1, "precision": "FP16 autocast forward/backward, LoRA weights FP32, base FP16; eval FP16"}
    log("ENV", json.dumps(rep))
    pairs = [json.loads(l) for l in open(code / "data/pairs.jsonl")]
    if CFG["max_pairs"]:
        pairs = pairs[:CFG["max_pairs"]]
    train_combos = {tuple(k) for k in json.load(open(code / "data/train_combos.json"))}
    dev = [tuple(k) for k in json.load(open(code / "data/dev_new.json"))][:CFG["n_dev"]]
    assert not (set(dev) & train_combos)
    seen_laws = {p["law"] for p in pairs}
    pool = ProcessPoolExecutor(4, initializer=_init, initargs=(code,))
    # environment parity: re-execute 200 training laws, their measured combos must match the labels
    chk = pairs[:200]; got = list(pool.map(_exec, [p["law"] for p in chk])); rep["parity"] = sum(g.get("cats") == p["combo"] for g, p in zip(got, chk)) / len(chk)
    log("parity", rep["parity"]); assert rep["parity"] >= 0.97, rep["parity"]
    seeds0 = list(range(CFG["searches"]))

    # ---- arm R: nearest-combination retrieval ----
    by = {}
    for p in pairs:
        by.setdefault(tuple(p["combo"]), []).append(p["law"])

    def r_sampler(reqs):
        out = []
        for want, s, done in reqs:
            sc = sorted(by, key=lambda k: -sum(a == b for a, b in zip(k, want))); best = sum(a == b for a, b in zip(sc[0], want))
            cand = [l for k in sc if sum(a == b for a, b in zip(k, want)) == best for l in by[k]]
            rng = random.Random(f"R|{want}|{s}"); rng.shuffle(cand); out.append(cand[done:done + CFG["chunk"]] or ["x"])
        return out
    rowsR, _ = run_search("R", dev, r_sampler, pool, seeds0); rep["R"] = summarize(rowsR, seen_laws); log("R", rep["R"])

    # ---- LoRA training ----
    import peft.import_utils as _piu
    import peft.tuners.lora.torchao as _pta
    _piu.is_torchao_available = _pta.is_torchao_available = lambda: False  # image torchao 0.10 < peft's 0.16 floor; no torchao layers are used
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mdir = Path(sorted(glob.glob("/kaggle/input/**/config.json", recursive=True), key=len)[0]).parent; rep["model_dir"] = str(mdir)
    tok = AutoTokenizer.from_pretrained(mdir); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    torch.manual_seed(SEED)
    model = get_peft_model(model, LoraConfig(r=R, lora_alpha=R, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0); scaler = torch.amp.GradScaler("cuda")

    def train(data, epochs, tag):
        rng = random.Random(SEED); t = time.time(); losses = []; ntok = 0
        for ep in range(epochs):
            data = data[:]; rng.shuffle(data); model.train()
            for i in range(0, len(data), BS):
                b = data[i:i + BS]; P = [tok(prompt(x["combo"]), add_special_tokens=False)["input_ids"] for x in b]
                Y = [tok(x["law"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id] for x in b]
                L = max(len(p) + len(y) for p, y in zip(P, Y)); ids = torch.full((len(b), L), tok.pad_token_id); lab = torch.full((len(b), L), -100); att = torch.zeros((len(b), L), dtype=torch.long)
                for j, (p, y) in enumerate(zip(P, Y)):
                    s = p + y; ids[j, :len(s)] = torch.tensor(s); lab[j, len(p):len(s)] = torch.tensor(y); att[j, :len(s)] = 1
                ntok += int(att.sum())
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
                scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                losses.append(round(loss.item(), 4))
                if (i // BS) % 200 == 0:
                    log(tag, "ep", ep, "step", i // BS, "loss", losses[-1])
                if time.time() - T0 > DEADLINE:
                    break
        return {"tag": tag, "steps": len(losses), "loss_first": losses[:5], "loss_last": losses[-5:], "seconds": round(time.time() - t), "tokens_per_s": round(ntok / max(1, time.time() - t)),
                "nan_steps": sum(1 for x in losses if x != x)}

    rep["train0"] = train(pairs, CFG["epochs"], "train0"); log(rep["train0"])
    model.save_pretrained(WORK / "lora0")

    def l_sampler(tag):
        def f(reqs):
            model.eval(); out = []
            for k in range(0, len(reqs), 16):  # 16 searches x chunk samples per generate call
                grp = reqs[k:k + 16]; prompts = [prompt(w) for w, s, d in grp for _ in range(CFG["chunk"])]
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                torch.manual_seed(zlib.crc32(repr((tag, [(w, s, d) for w, s, d in grp])).encode()))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    o = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=MAXNEW, pad_token_id=tok.pad_token_id)
                txt = tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                txt = [t.split("\n")[0].strip() for t in txt]
                out += [txt[j * CFG["chunk"]:(j + 1) * CFG["chunk"]] for j in range(len(grp))]
            return out
        return f

    t = time.time(); rowsL0, stL0 = run_search("L0", dev, l_sampler("L0"), pool, seeds0); rep["L0"] = summarize(rowsL0, seen_laws); rep["L0"]["seconds"] = round(time.time() - t); log("L0", rep["L0"])

    # ---- self-improvement round (SOAR / CodeIt-style hindsight on TRAINING prompts only) ----
    t = time.time(); tc = sorted(train_combos); reqs = [(c, 100 + s, 0) for c in tc for s in range(-(-CFG["r1_per_combo"] // CFG["chunk"]))]
    texts = l_sampler("R1")(reqs); flat = [x for ts in texts for x in ts]; res = list(pool.map(_exec, flat, chunksize=8))
    new = {}
    for x, r in zip(flat, res):
        if r.get("cats") and tuple(r["cats"]) in train_combos and x not in seen_laws:  # relabel onto TRAINING combinations only
            new.setdefault(x, r["cats"])
    rep["round1_data"] = {"sampled": len(flat), "valid": sum(1 for r in res if r.get("valid")), "relabelled_new": len(new),
                          "achieved_combos": len({tuple(v) for v in new.values()}), "seconds": round(time.time() - t)}
    log("round1 data", rep["round1_data"])
    replay = random.Random(SEED).sample(pairs, min(len(pairs), max(len(new), 1)))
    r1 = [{"combo": v, "law": k} for k, v in new.items()] + replay
    rep["train1"] = train(r1, CFG["r1_epochs"], "train1"); model.save_pretrained(WORK / "lora1")
    seen1 = seen_laws | set(new)
    seeds1 = [5 + s for s in seeds0]
    t = time.time(); rowsL1, _ = run_search("L1", dev, l_sampler("L1"), pool, seeds1); rep["L1"] = summarize(rowsL1, seen1); rep["L1"]["seconds"] = round(time.time() - t); log("L1", rep["L1"])
    rep["total_s"] = round(time.time() - T0); rep["used_hours"] = round(rep["total_s"] / 3600, 3); log("USED", rep["used_hours"], "h on", rep["t4_cards_used"], "T4, precision", rep["precision"])
    with open(WORK / "rows.jsonl", "w") as f:
        for r in rowsR + rowsL0 + rowsL1:
            f.write(json.dumps(r) + "\n")
    json.dump(rep, open(WORK / "int1.json", "w"), indent=1); print(json.dumps(rep, indent=1))
    pool.shutdown()


def summarize(rows, seen):
    n = len(rows); hits = [r for r in rows if r["hit"]]
    per_combo = {}
    for r in rows:
        per_combo.setdefault(tuple(r["combo"]), []).append(r["hit"])
    return {"searches": n, "hit_rate": round(len(hits) / n, 4), "combos_ever_hit": sum(any(v) for v in per_combo.values()), "mean_sims": round(sum(r["sims"] for r in rows) / n, 1),
            "parse_rate": round(sum(r["parse"] for r in rows) / max(1, sum(r["sims"] for r in rows)), 4), "valid_rate": round(sum(r["valid"] for r in rows) / max(1, sum(r["sims"] for r in rows)), 4),
            "hit_laws_novel": sum(1 for r in hits if r["hit_law"] not in seen), "hits": len(hits)}


if __name__ == "__main__":
    main()
