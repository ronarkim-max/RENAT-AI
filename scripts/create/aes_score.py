"""Independent observation of CREATE pieces with Audiobox Aesthetics (CC-BY-4.0, vendored third_party/, checkpoint
sha256 recorded in research/genesis/absorb-2026-12-16/APPROVED-ITEMS.md). Never an objective: A1 (12-12) showed it hears
defects but rates a boring control highest. Scores 10 s windows of 16 kHz mono and averages them.
  python3 scripts/create/aes_score.py <checkpoint.pt> <out.json> <wav>...
"""
import json
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, "third_party")
from audiobox_aesthetics.infer import initialize_predictor  # noqa: E402

pred = initialize_predictor(sys.argv[1]); out = {}
for p in sys.argv[3:]:
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32); W = [x[i:i + 160000] for i in range(0, len(x) - 80000, 160000)]
    res = pred.forward([{"path": torch.tensor(w)[None], "sample_rate": 16000} for w in W])
    out[p] = {k: round(float(np.mean([r[k] for r in res])), 3) for k in res[0]}
    print(p, out[p], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
