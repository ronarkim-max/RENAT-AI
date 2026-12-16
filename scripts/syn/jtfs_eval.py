"""Independent perceptual check of sound-matching results with JTFS (joint time-frequency scattering; Kymatio main
50d7461, BSD-3; PNP-style log(1 + S/eps) features, Han/Lostanlen/Lagrange). Not used by any search: it re-scores the
best program each arm already returned, so an arm that only overfits MSS would lose here.
  /home/claude/venv-diff/bin/python scripts/syn/jtfs_eval.py <targets.jsonl> <result.json>[,<result.json>] <out.json>
Signal: mid channel, first 2.048 s, resampled 48 kHz -> 16 kHz.
"""
import json
import sys
from pathlib import Path

sys.path.append("/usr/local/lib/python3.13/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402
from kymatio.scattering1d.frontend.numpy_frontend import TimeFrequencyScatteringNumPy as TFS  # noqa: E402

import search as S  # noqa: E402

N = 2 ** 15
JT = TFS(J=9, shape=(N,), Q=(8, 1), J_fr=3, Q_fr=1, F=8, format="joint", T=2 ** 9)


def feat(a):
    if a is None:
        return None
    m = 0.5 * (a[0] + a[-1]); x = resample_poly(m[: int(48000 * N / 16000) + 48], 1, 3)[:N]
    x = np.pad(x, (0, N - len(x)))
    return np.log1p(np.abs(JT(x)) / 1e-3).ravel()


def main(tp, results, out):
    T = {t["i"]: t for t in (json.loads(l) for l in open(tp)) if t["ok"]}
    items = []
    for f in results.split(","):
        items += json.loads(Path(f).read_text())["items"]
    R = S.Renderer(); res = json.loads(Path(out).read_text())["items"] if Path(out).exists() else []
    done = {r["i"] for r in res}
    for it in items:
        if it["i"] in done:
            continue
        t = T[it["i"]]; ft = feat(R(S.tuple_(t["expr"]), t["width"])); row = {"i": it["i"]}
        for k, v in it.items():
            if k.endswith("_prog"):
                fa = feat(R(S.tuple_(v[0]), v[1]))
                row[k[:-5]] = round(float(np.linalg.norm(ft - fa) / np.sqrt(len(ft))), 4) if fa is not None else None
        res.append(row); print(json.dumps(row), flush=True)
        Path(out).write_text(json.dumps({"metric": "JTFS log1p L2/sqrt(dim)", "kymatio": "50d7461", "items": res}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
