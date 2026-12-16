"""Phrase embeddings from the already-downloaded Gemma-4 (no new download; approved 12-16 13:02 for local execution).
Used to give the EMB-A2 intent resolver language generalisation (unseen Korean paraphrases) and, later, as the teacher
for a small distilled phrase encoder. Inference only, no gradients, revision-pinned like fusion_train.py.
  python scripts/pc/text_embed.py --base MODEL:gemma4-hf --revision <commit> --phrases var/emb/phrases.json --out var/pc/emb/gemma_phrases.npz
Output: npz with `phrases` (list), `mid` (mean-pooled hidden states of the middle layer) and `last` (last layer), float16.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# local only, like fusion_train.py: no Hub calls and no Hub kernels (12-16: the first run lacked these lines and
# transformers contacted the Hub for kernels-community at model load)
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--revision", required=True)
    ap.add_argument("--phrases", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="", help="json list of label phrases: also score log P(label | phrase prompt) per phrase")
    ap.add_argument("--fewshot", default="", help="json list of [phrase, label] training examples put before each question (train split only)")
    ap.add_argument("--eol-prompt", default='소리 편집 지시 "{p}"의 뜻을 한 단어로 말하면:', help="read-out prompt; {p} is the phrase")
    ap.add_argument("--json-prompt", default="", help="if set: also generate (greedy, <= 96 tokens) an answer to this prompt ({p} = phrase); stored as text")
    ap.add_argument("--prompts", default="", help="json file {eol_prompt, json_prompt}: prompts with quotes/newlines (the runner refuses them as arguments)")
    ap.add_argument("--cpu-modules", default="embed_tokens_per_layer,vision_tower,audio_tower,embed_vision,embed_audio")
    a = ap.parse_args(); a.json_chat = False
    if a.prompts:
        pj = json.loads(Path(a.prompts).read_text(encoding="utf-8")); a.eol_prompt = pj.get("eol_prompt", a.eol_prompt); a.json_prompt = pj.get("json_prompt", a.json_prompt); a.json_chat = bool(pj.get("json_chat", False))
    import numpy as np
    import torch
    from accelerate import init_empty_weights
    from accelerate.hooks import remove_hook_from_module
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    rv = Path(a.base, "REVISION.json")
    if not rv.exists():
        sys.exit(json.dumps({"error": "base has no REVISION.json (unpinned snapshot)"}))
    rj = json.loads(rv.read_text())
    if rj.get("commit") != a.revision:
        sys.exit(json.dumps({"error": "revision mismatch", "pinned": rj.get("commit"), "asked": a.revision}))
    for fn, size in rj.get("sizes", {}).items():
        if Path(a.base, fn).stat().st_size != size:
            sys.exit(json.dumps({"error": "size mismatch", "file": fn}))
    t0 = time.time()
    phrases = json.loads(Path(a.phrases).read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(a.base); cfg = AutoConfig.from_pretrained(a.base); cdt = torch.float16
    cpu_mods = [x for x in a.cpu_modules.split(",") if x]
    with init_empty_weights():
        skel = AutoModelForImageTextToText.from_config(cfg)
    dm = {}

    def place(mod, prefix):
        for n_, ch in mod.named_children():
            full = f"{prefix}.{n_}" if prefix else n_
            if n_ in cpu_mods:
                dm[full] = "cpu"
            elif any(k.split(".")[-1] in cpu_mods for k in dict(ch.named_modules())):
                place(ch, full)
            else:
                dm[full] = 0
    place(skel, ""); del skel
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=cdt, bnb_4bit_use_double_quant=True,
                             llm_int8_enable_fp32_cpu_offload=True)
    model = AutoModelForImageTextToText.from_pretrained(a.base, quantization_config=bnb, device_map=dm, dtype=cdt)
    for n_, m_ in model.named_modules():
        if n_.split(".")[-1] in cpu_mods and "embed_tokens" in n_:
            hook = getattr(m_, "_hf_hook", None); w = None
            try:
                w = hook.weights_map["weight"] if hook is not None else None
            except Exception:  # noqa: BLE001
                w = None
            remove_hook_from_module(m_, recurse=True)
            if w is not None:
                m_.weight = torch.nn.Parameter(w.to(cdt), requires_grad=False)
            m_.register_forward_pre_hook(lambda mod, args: tuple(x.to("cpu") if hasattr(x, "to") else x for x in args))
            m_.register_forward_hook(lambda mod, inp, out: out.to("cuda"))
    for tower in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if getattr(model.model, tower, None) is not None:
            setattr(model.model, tower, torch.nn.Identity())
    model.eval()
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8")) if a.labels else []
    shots = "".join(f'소리 편집 지시 "{x}"의 뜻을 한 단어로 말하면: {y}\n' for x, y in json.loads(Path(a.fewshot).read_text(encoding="utf-8"))) if a.fewshot else ""
    mids, lasts, eolm, eoll, LP = [], [], [], [], []
    GEN, GEN_T = [], []
    with torch.no_grad():
        for p in phrases:
            ids = tok(p, return_tensors="pt").to("cuda")
            out = model(**ids, output_hidden_states=True)
            hs = out.hidden_states; m = ids["attention_mask"][0].bool()
            mids.append(hs[len(hs) // 2][0][m].float().mean(0).cpu().numpy()); lasts.append(hs[-1][0][m].float().mean(0).cpu().numpy())
            # PromptEOL-style read-out (12-16): the state at the end of a prompt that asks for the phrase's meaning
            q = shots + a.eol_prompt.replace("{p}", p)
            ids = tok(q, return_tensors="pt").to("cuda"); hs = model(**ids, output_hidden_states=True).hidden_states
            eolm.append(hs[len(hs) // 2][0, -1].float().cpu().numpy()); eoll.append(hs[-1][0, -1].float().cpu().numpy())
            if labels:  # log P(label tokens | prompt), one label at a time, logits only at the label positions (12-16: the
                # first version kept full-vocabulary logits for every position of 10 long few-shot prompts and ran out of VRAM)
                pre = tok(q, return_tensors="pt")["input_ids"][0]; row = []
                for l in labels:
                    tgt = tok(" " + l, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                    x = torch.cat([pre, tgt])[None].to("cuda")
                    lg = model(input_ids=x, logits_to_keep=len(tgt) + 1).logits[0, :-1].float()
                    row.append(float(torch.log_softmax(lg, -1).gather(1, tgt.view(-1, 1).to("cuda")).sum()))
                LP.append(row)
            if a.json_prompt:  # the structured channel: the model writes its reading as text (cost recorded)
                t_g = time.time(); q_ = a.json_prompt.replace("{p}", p)
                if a.json_chat:  # instruction-tuned model: wrap in its own chat template (LAT-1a S-v2)
                    ids_ = tok.apply_chat_template([{"role": "user", "content": q_}], add_generation_prompt=True, return_tensors="pt")
                    ids_ = ids_["input_ids"] if hasattr(ids_, "keys") else ids_
                    jp = {"input_ids": ids_.to("cuda"), "attention_mask": torch.ones_like(ids_).to("cuda")}
                else:
                    jp = tok(q_, return_tensors="pt").to("cuda")
                g = model.generate(**jp, max_new_tokens=96, do_sample=False)
                GEN.append(tok.decode(g[0][jp["input_ids"].shape[1]:], skip_special_tokens=True)); GEN_T.append(time.time() - t_g)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    extra = {"labels": np.array(labels), "label_logp": np.array(LP, dtype=np.float32)} if labels else {}
    if a.json_prompt:
        extra.update({"gen": np.array(GEN), "gen_s": np.array(GEN_T, dtype=np.float32)})
    np.savez(a.out, phrases=np.array(phrases), mid=np.stack(mids).astype(np.float16), last=np.stack(lasts).astype(np.float16),
             eol_mid=np.stack(eolm).astype(np.float16), eol_last=np.stack(eoll).astype(np.float16), **extra)
    print(json.dumps({"n": len(phrases), "dim": int(mids[0].shape[0]), "seconds": round(time.time() - t0, 1),
                      "vram_peak_mib": int(torch.cuda.max_memory_allocated() / 2 ** 20), "revision": a.revision}))


if __name__ == "__main__":
    main()
