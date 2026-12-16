"""LAT-1a (research/genesis/lat-2026-12-16/PREREG-LAT1-DRAFT.md): language model (sender) -> INV-4 (receiver), latent vs structured.
  python scripts/laws/lat1.py <wishes.jsonl> <latent.npz> <structured.npz> <inv4_dir> <out.json>"""
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4  # noqa: E402
from genesis import compose as C  # noqa: E402

KEYS = C.KEYS


def parse_json(t):
    v = np.full(18, 1 / 3, np.float32); got = {}
    m = re.search(r"\{.*?\}", t, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except Exception:  # noqa: BLE001
        d = {}
    for j, k in enumerate(KEYS):
        val = str(d.get(k, "")).strip().lower()
        if val in I4.VALS[k]:
            v[3 * j:3 * j + 3] = 0; v[3 * j + I4.VALS[k].index(val)] = 1; got[k] = val
    return v, got


def train_adapter(Xtr, Ytr, seed=0):
    import torch
    torch.manual_seed(seed); X = torch.tensor(Xtr); Y = torch.tensor(Ytr)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 18)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    for ep in range(300):
        lg = net((X - mu) / sd).view(-1, 6, 3); loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 3), Y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    def f(x):
        with torch.no_grad():
            return torch.softmax(net((torch.tensor(x) - mu) / sd).view(-1, 6, 3), -1).reshape(-1, 18).numpy()
    return f


def search_with(prop, P, vec, want, rng, budget=100):
    """INV-4 conditioned on an arbitrary 18-dim wish vector (soft or one-hot); success is judged against the true wish."""
    orig = I4.cat_vec
    I4.cat_vec = lambda c: vec  # the proposer reads the wish only through cat_vec
    try:
        return I4.inv4_search(prop, P, want, budget, rng)
    finally:
        I4.cat_vec = orig


def main(wishes, latent, structured, inv4_dir, out):
    W = [json.loads(l) for l in open(wishes, encoding="utf-8")]; zl = np.load(latent, allow_pickle=True); zs = np.load(structured, allow_pickle=True)
    lat = {str(p): v for p, v in zip(zl["phrases"], np.concatenate([zl["eol_mid"], zl["eol_last"]], 1).astype(np.float32))}
    gen = {str(p): str(g) for p, g in zip(zs["phrases"], zs["gen"])}; gen_s = float(np.mean(zs["gen_s"]))
    tr = [w for w in W if w["split"] == "train"]; te = [w for w in W if w["split"] == "test"]
    Y = np.array([[I4.VALS[k].index(w["cats"][k]) for k in KEYS] for w in tr])
    ad = train_adapter(np.stack([lat[w["text"]] for w in tr]), Y)
    L = ad(np.stack([lat[w["text"]] for w in te])); res = {"fidelity": {}, "sender_s": {"S_generate": gen_s}}
    S = [parse_json(gen[w["text"]]) for w in te]
    truth = np.array([[I4.VALS[k].index(w["cats"][k]) for k in KEYS] for w in te])
    for name, V in (("S", np.stack([s[0] for s in S])), ("L", L)):
        pred = V.reshape(-1, 6, 3).argmax(-1); res["fidelity"][name] = {"per_key": (pred == truth).mean(0).round(3).tolist(), "all6": float((pred == truth).all(1).mean())}
    res["fidelity"]["S"]["unparsed_keys"] = int(sum(6 - len(s[1]) for s in S))
    laws, _ = C.memory_laws(I4.MEM); P = C.Parts(laws); prop = I4.Proposer(inv4_dir, P); rows = []
    for k, w in enumerate(te):
        r = {"text": w["text"], "lang": w["lang"]}
        vecs = {"oracle": I4.cat_vec(w["cats"]), "S": S[k][0], "L": L[k], "L-deranged": L[(k + 1) % len(te)], "L-zero": np.full(18, 1 / 3, np.float32)}
        for name, v in vecs.items():
            t1 = time.time(); o = search_with(prop, P, np.asarray(v, np.float32), w["cats"], random.Random(k)); r[name] = {"match": o["match"], "used": o["used"], "s": round(time.time() - t1, 3)}
        rows.append(r); print(json.dumps({"k": k, **{n: r[n]["match"] for n in vecs}}), flush=True)
    from scipy.stats import binomtest
    summ = {n: {"exact": sum(r[n]["match"] == 1.0 for r in rows), "mean_match": round(float(np.mean([r[n]["match"] for r in rows])), 3)} for n in ("oracle", "S", "L", "L-deranged", "L-zero")}
    for a, b in (("L", "L-deranged"), ("L", "S")):
        wv = sum(r[a]["match"] == 1 and r[b]["match"] < 1 for r in rows); lv = sum(r[b]["match"] == 1 and r[a]["match"] < 1 for r in rows)
        summ[f"{a}>{b}"] = {"wins": wv, "losses": lv, "p": binomtest(wv, wv + lv).pvalue if wv + lv else 1.0}
    res["summary"] = summ; res["rows"] = rows
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False); print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:6])
