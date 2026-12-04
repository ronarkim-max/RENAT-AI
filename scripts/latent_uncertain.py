import json, sys, time
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax, numpy as np
from genesis import latent as L
out = {}
test = L.dataset(1200, [2, 3, 4], seed=1234, with_cot=True)
for steps in (300, 600):
    base, cfg, _, info = L.train_base(True, steps, seed=0)
    r = {"train_last": info["log"][-1]}
    for name, kw in {"cot_discrete": dict(mode="discrete"), "soft": dict(mode="soft"),
                     "gumbel_t1.0_vote5": dict(mode="gumbel", tau=1.0, samples=5), "gumbel_t0.5": dict(mode="gumbel", tau=0.5)}.items():
        e = L.eval_decode(base, test, **kw)
        r[name] = {"acc": round(float(np.mean(list(e["acc_by_hops"].values()))), 4), "by_hops": e["acc_by_hops"], "passes": e["forward_passes"]}
    out[f"base_{steps}_steps"] = r
    print(json.dumps({f"base_{steps}": {k: (v["acc"] if isinstance(v, dict) and "acc" in v else v) for k, v in r.items()}}), flush=True)
json.dump(out, open(str(Path(__file__).resolve().parents[1] / "var/g1/latent-uncertain.json"), "w"), indent=1)
