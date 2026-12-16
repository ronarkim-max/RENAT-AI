"""SYN diagnosis: does the learned space rank *near-miss* programs correctly? For each target: take the nearest
remembered program, make 24 one-step mutants, render all, and correlate the predictor's score with the true MSS.
  /home/claude/venv-diff/bin/python scripts/syn/diag_fine.py <model_dir> <targets.jsonl> <first> <n> <out.json>
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import search as S  # noqa: E402

md, tp, first, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
SP = S.Space(md); R = S.Renderer()
T = [json.loads(l) for l in open(tp)]; T = [t for t in T if t["ok"]][first:first + n]
rows = []
for t in T:
    random.seed(t["i"]); tgt = R(S.tuple_(t["expr"]), t["width"]); z = SP.za_audio(tgt)
    a = SP.retrieve(z, 1)[0]; C = [a] + [S.mutate(a) for _ in range(24)]
    pred = (SP.zp(C) @ z).tolist()
    # the audio encoder on the rendered candidate (no program reading): does *perception* rank them right?
    aud = []; true = []
    for p in C:
        x = R(*p); true.append(S.mss(tgt, x)); aud.append(float(SP.za_audio(x) @ z) if x is not None and np.isfinite(x).all() else -1.0)
    ok = [i for i, v in enumerate(true) if v < 90]
    if len(ok) < 6:
        continue
    rp = spearmanr([pred[i] for i in ok], [-true[i] for i in ok]).correlation
    ra = spearmanr([aud[i] for i in ok], [-true[i] for i in ok]).correlation
    rows.append({"i": t["i"], "rho_program_predictor": round(float(rp), 3), "rho_audio_encoder": round(float(ra), 3), "n": len(ok)})
    print(json.dumps(rows[-1]), flush=True)
summ = {"n_targets": len(rows), "median_rho_program_predictor": float(np.median([r["rho_program_predictor"] for r in rows])),
        "median_rho_audio_encoder": float(np.median([r["rho_audio_encoder"] for r in rows]))}
Path(out).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1)); print(json.dumps(summ))
