"""Experiment candidate (runs ONLY inside genesis.experiment sandbox).

Hypothesis H-G0-01: a wider hidden layer (128 vs 64) improves dev law accuracy at equal steps.
Reads train/dev cases from paths given on argv; prints one JSON line with metrics.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from genesis.experiment import sandbox_guard  # noqa: E402

sandbox_guard()

from genesis.model import PLAN_LAWS  # noqa: E402
from genesis.nn import TinyNet  # noqa: E402
from genesis.train import arrays, train  # noqa: E402

train_path, dev_path, hidden, steps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
tr = [json.loads(x) for x in Path(train_path).read_text(encoding="utf-8").splitlines()]
dv = [json.loads(x) for x in Path(dev_path).read_text(encoding="utf-8").splitlines()]
X, y, r = arrays(tr)
net = TinyNet(len(PLAN_LAWS), 1, hidden=hidden, seed=0)
train(net, X, y, r, steps, seed=0)
Xd, yd, _ = arrays(dv)
pred, _ = net.predict(Xd)
print(json.dumps({"score": float((pred == yd).mean()), "hidden": hidden, "steps": steps}))
