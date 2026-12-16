"""REV-3: staged loss decomposition with full ground truth (PREREG-REV3.md).
render: /home/claude/venv-diff/bin/python scripts/create/rev3.py render <c5gt_dir> <out_dir>   -> per-role true stems
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append("/usr/local/lib/python3.13/site-packages")
for d in ("create", "syn"):
    sys.path.insert(0, str(ROOT / d))
sys.path.insert(0, str(ROOT))


def full_spec(d):
    s = json.load(open(d / "spec.json")); e = json.load(open(d / "events.json")); s["events"] = e["events"]; return s


def render_roles(gt_dir, out_dir):
    import soundfile as sf
    import music4 as M
    import piece4 as P4
    for d in sorted(Path(gt_dir).glob("s*")):
        spec = full_spec(d); o = Path(out_dir) / d.name; o.mkdir(parents=True, exist_ok=True); tot = None
        full = M.program4(spec).replace("ma.tanh, ma.tanh;", "_, _;")
        dry = [ln for ln in full.split("\n") if ln.startswith("dry = (")][0]
        names = {r: ("ground_out" if r == "ground" else r + "_sig") for r in M.ROLES}; names["drums"] = "drums"; names["rise"] = "rise"
        for r in names:  # every signal still computed (ducking keys intact); only the target reaches the output
            line = dry
            for x, nm in names.items():
                if x != r:
                    line = line.replace(f"place({nm},", f"place(0*{nm},")
            a = P4.render(full.replace(dry, line), M.DUR)
            sf.write(o / f"{r}.wav", a.T.astype(np.float32), 48000, subtype="FLOAT"); tot = a if tot is None else tot + a
        mix = sf.read(d / "final.wav", always_2d=True)[0].T
        lin = float(np.sqrt(np.mean((np.tanh(tot[:, :mix.shape[1]]) - mix) ** 2)) / np.sqrt(np.mean(mix ** 2)))
        print(d.name, "relative residual of tanh(sum of role stems) vs final mix:", round(lin, 4), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "render":
        render_roles(sys.argv[2], sys.argv[3])
