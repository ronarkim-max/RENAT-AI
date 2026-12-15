"""REC-7: one network for both task families, choosing its own computation.
- Whole-mix goals (REC-2 data/test): what matters is the conditioned per-parameter effect (LOCAL was best).
- Voice goals (REC-5 data/test): what matters is port-typed structure reasoning (PORT was best).
ADAPT = a cheap LOCAL path + a port-typed message-passing path whose *depth is chosen per problem* by a learned halting
gate (ACT-style: after each round the gate decides to stop; a ponder cost charges every round used). Compared with the two
specialists and a fixed-depth joint model, at the same data and epochs. Reports rounds used per task family.

  PYTHONPATH=. python3 scripts/rec7.py train <out_dir> --arch ADAPT|JOINT8|JOINTLOCAL|MIX [--epochs 20] [--ponder 0.01]
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/rec7.py eval <model_dir> <rec2|rec5> <test.json> <out.json>
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rec2 as R2  # noqa: E402
import rec5 as R5  # noqa: E402
from rec_model import BINS  # noqa: E402


class Net7(nn.Module):
    def __init__(self, voc, hid=128, T=8, arch="ADAPT"):
        super().__init__()
        self.T, self.arch = T, arch
        self.em = nn.Embedding(len(voc.mod) + 1, hid); self.ed = nn.Embedding(len(voc.dom) + 1, hid)
        self.ep = nn.Embedding(len(voc.par) + 1, hid); self.pv = nn.Linear(1, hid); self.pe = nn.Embedding(len(voc.port) + 1, hid)
        self.ob = nn.Sequential(nn.Linear(13, hid), nn.GELU(), nn.Linear(hid, hid))
        self.mf = nn.Sequential(nn.Linear(3 * hid, hid), nn.GELU(), nn.Linear(hid, hid))
        self.mb = nn.Sequential(nn.Linear(3 * hid, hid), nn.GELU(), nn.Linear(hid, hid))
        self.gru = nn.GRUCell(4 * hid, hid)
        self.halt = nn.Sequential(nn.Linear(3 * hid, hid), nn.GELU(), nn.Linear(hid, 1))  # per-problem stop gate
        self.head = nn.Sequential(nn.Linear(4 * hid + 4, 2 * hid), nn.GELU(), nn.Linear(2 * hid, len(BINS)))

    def readout(self, s, h, gv):
        n = len(s["cn"])
        return self.head(torch.cat([h[s["cn"]], self.ep(s["cp"]), gv.expand(n, -1), h.mean(0, keepdim=True).expand(n, -1), s["cf"]], 1))

    def forward(self, s, o):
        x = self.em(s["mod"]) + self.ed(s["dom"])
        if len(s["pn"]):
            x = x.index_add(0, s["pi"], self.ep(s["pn"]) * torch.tanh(self.pv(s["pv"][:, None])))
        if s.get("tport", 0):
            flag = torch.zeros_like(x); flag[s["tnode"]] = self.pe(torch.tensor(s["tport"])); x = x + flag
        gv = self.ob(o)[None]; go = gv.expand(x.shape[0], -1)
        h = x; src, dst = s["src"], s["dst"]
        psrc, pdst = self.pe(s["sp"]), self.pe(s["dp"])
        out0 = self.readout(s, h, gv)  # round 0 = the LOCAL answer (no message passing)
        if self.arch == "JOINTLOCAL":
            return out0, torch.tensor(0.0)
        outs, ps, rem = [out0], [], torch.tensor(1.0)
        exp_out = 0.0; ponder = torch.tensor(0.0)
        for t in range(self.T):
            if self.arch == "ADAPT":
                p = torch.sigmoid(self.halt(torch.cat([h.mean(0), gv[0], x.mean(0)])))[0]  # stop now?
                if t == 0:
                    p = p  # may stop with the LOCAL answer
                exp_out = exp_out + rem * p * outs[-1]; ponder = ponder + rem; rem = rem * (1 - p)
            z = torch.zeros_like(h)
            mf = z.index_add(0, dst, self.mf(torch.cat([h[src], psrc, pdst], 1))) if len(src) else z
            mb = z.index_add(0, src, self.mb(torch.cat([h[dst], pdst, psrc], 1))) if len(src) else z
            h = self.gru(torch.cat([mf + mb, x, h.mean(0, keepdim=True).expand_as(h), go], 1), h)
            outs.append(self.readout(s, h, gv))
        if self.arch == "ADAPT":
            exp_out = exp_out + rem * outs[-1]
            return exp_out, ponder
        if self.arch == "MIX":  # REC-7b: soft per-problem gate between the LOCAL readout and the 8-round port readout
            gm = torch.sigmoid(self.halt(torch.cat([x.mean(0), gv[0], x.mean(0)])))[0]
            return gm * outs[-1] + (1 - gm) * out0, gm.detach()
        return outs[-1], torch.tensor(0.0)

    def rounds(self, s, o, thr=0.5):
        """inference: number of message-passing rounds actually run (halt when the gate says stop)."""
        with torch.no_grad():
            x = self.em(s["mod"]) + self.ed(s["dom"])
            if len(s["pn"]):
                x = x.index_add(0, s["pi"], self.ep(s["pn"]) * torch.tanh(self.pv(s["pv"][:, None])))
            if s.get("tport", 0):
                flag = torch.zeros_like(x); flag[s["tnode"]] = self.pe(torch.tensor(s["tport"])); x = x + flag
            gv = self.ob(o)[None]; go = gv.expand(x.shape[0], -1); h = x; src, dst = s["src"], s["dst"]
            psrc, pdst = self.pe(s["sp"]), self.pe(s["dp"])
            for t in range(self.T):
                if torch.sigmoid(self.halt(torch.cat([h.mean(0), gv[0], x.mean(0)])))[0] > thr:
                    return t, self.readout(s, h, gv)
                z = torch.zeros_like(h)
                mf = z.index_add(0, dst, self.mf(torch.cat([h[src], psrc, pdst], 1))) if len(src) else z
                mb = z.index_add(0, src, self.mb(torch.cat([h[dst], pdst, psrc], 1))) if len(src) else z
                h = self.gru(torch.cat([mf + mb, x, h.mean(0, keepdim=True).expand_as(h), go], 1), h)
            return self.T, self.readout(s, h, gv)


def enc(g, ctrls, voc, tport):
    s = R5.encode5(g, ctrls, voc, tport if tport else 1)
    if not tport:
        s["tport"] = 0
    return s


def train(out, arch, epochs=20, ponder_w=0.01, seed=0):
    import os
    torch.manual_seed(seed); torch.set_num_threads(int(os.environ.get("REC_THREADS", "1")))
    r2 = [r for r in R2.load("var/rec-all.jsonl") if not (9500 <= r["seed"] < 9600)]
    r5 = [r for r in R5.load5("var/rec5-all.jsonl") if not (15500 <= r["seed"] < 15600)]
    voc = R5.PVocab()
    for r in r2 + r5:
        voc.add(r["graph"], r["ctrls"])
    net = Net7(voc, arch=arch); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = random.Random(seed); cache = {}; log = []; t0 = time.time(); Path(out).mkdir(parents=True, exist_ok=True)
    for ep in range(epochs):
        items = [("2", r) for r in r2] + [("5", r) for r in r5]; rng.shuffle(items); tl = 0.0
        for fam, r in items:
            eps = R2.episodes(r, rng, 4) if fam == "2" else R5.episodes5(r, rng, 6)
            for e in eps:
                if fam == "2":
                    o, y, m = e; k = 0
                else:
                    k, o, y, m = e
                key = (r["seed"], fam, k)
                if key not in cache:
                    cache[key] = enc(r["graph"], r["ctrls"], voc, k)
                lo, pc = net(cache[key], o)
                if net.arch == "MIX":
                    pc = torch.tensor(0.0)
                l = nn.functional.binary_cross_entropy_with_logits(lo, y, pos_weight=torch.tensor(10.0), reduction="none")
                loss = (l * m).sum() / m.sum().clamp(min=1) + ponder_w * pc
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tl += float(loss.detach())
        log.append({"epoch": ep, "loss": round(tl / len(items), 4), "s": round(time.time() - t0, 1)}); print(json.dumps(log[-1]), flush=True)
    torch.save(net.state_dict(), Path(out) / "net.pt")
    Path(out, "meta.json").write_text(json.dumps({"arch": arch, "vocab": voc.to(), "params": sum(p.numel() for p in net.parameters()), "log": log,
                                                   "ponder": ponder_w, "n_rec2": len(r2), "n_rec5": len(r5)}))


def evaluate(model, fam, test, out):
    import shutil
    import tempfile
    import wm2_data as D
    import wm2_plan as PL
    from rec_data import edit_value
    meta = json.loads(Path(model, "meta.json").read_text()); voc = R5.PVocab.frm(meta["vocab"])
    net = Net7(voc, arch=meta["arch"]); net.load_state_dict(torch.load(Path(model) / "net.pt")); net.eval()
    T = json.load(open(test)); by = {}
    for t in T:
        by.setdefault(t["seed"], []).append(t)
    items = []; rounds = []; gates = []
    for sd, ts in by.items():
        d = tempfile.mkdtemp(prefix="rec7-")
        try:
            w, g, ctrls = PL.make_work(sd, d)
            vs = R5.voices(g) if fam == "rec5" else []
            ops_list, idx = [], []
            for ti, t in enumerate(ts):
                k = t.get("voice", 0); base = t["base"][str(k)] if fam == "rec5" else t["base"]
                s = enc(g, ctrls, voc, k); o = R2.obs_vec(base, t["goal"]) if fam == "rec2" else R5.obs5(base, t["goal"])
                if meta["arch"] == "ADAPT":
                    nr, lo = net.rounds(s, o); rounds.append(nr)
                elif meta["arch"] == "MIX":
                    with torch.no_grad():
                        lo, gm = net(s, o)
                    gates.append(round(float(gm), 3))
                else:
                    with torch.no_grad():
                        lo, _ = net(s, o)
                if fam == "rec5":
                    lo = lo.clone(); lo[[i for i, c in enumerate(ctrls) if c[0] == "vmix"]] = -1e9
                ci, bi = divmod(int(lo.reshape(-1).argmax()), len(BINS)); c = ctrls[ci]
                op = {"op": "setParam", "node": c[0], "param": c[1], "value": round(edit_value(c, BINS[bi]), 6)}
                if fam == "rec2":
                    ops_list.append([op]); idx.append((ti, None))
                else:
                    for v in vs:
                        ops_list.append(R5.solo_ops(g, v, [op])); idx.append((ti, v))
            S = D.render_many(w, ops_list); got = {}
            for (ti, v), s_ in zip(idx, S):
                got.setdefault(ti, {})[v] = s_
            for ti, t in enumerate(ts):
                if fam == "rec2":
                    ok = R2.ok_goal(got[ti][None], t["base"], t["goal"])
                else:
                    k = t["voice"]; others = [v for v in vs if v != k]
                    ok = R5.ok5(got[ti].get(k), t["base"][str(k)], t["goal"], [got[ti].get(v) for v in others], [t["base"][str(v)] for v in others])
                items.append({"seed": sd, "i": ti, "top1": bool(ok)})
        finally:
            shutil.rmtree(d, ignore_errors=True)
    rep = {"n": len(items), "top1": sum(x["top1"] for x in items), "mean_rounds": (sum(rounds) / len(rounds)) if rounds else None,
           "rounds_hist": {str(r): rounds.count(r) for r in sorted(set(rounds))},
           "mean_gate": (sum(gates) / len(gates)) if gates else None, "items": items}
    Path(out).write_text(json.dumps(rep)); print(json.dumps({k: v for k, v in rep.items() if k != "items"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("a"); ap.add_argument("b", nargs="?"); ap.add_argument("c", nargs="?"); ap.add_argument("d", nargs="?")
    ap.add_argument("--arch", default="ADAPT"); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--ponder", type=float, default=0.01)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.a, a.arch, a.epochs, a.ponder)
    else:
        evaluate(a.a, a.b, a.c, a.d)
