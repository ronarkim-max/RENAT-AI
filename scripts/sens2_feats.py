"""SENS-2 explicit features: whole clip plus two non-overlapping halves (crops A/B), per WAV.
  python3 scripts/sens2_feats.py <wav_dir> <out.json>
"""
import json, sys, tempfile, os
from pathlib import Path
import soundfile as sf
sys.path.insert(0, str(Path(__file__).parent))
from sens_features import feats

out = {}
td = tempfile.mkdtemp(prefix="s2f-")
for p in sorted(Path(sys.argv[1]).glob("*.wav")):
    x, sr = sf.read(str(p), always_2d=True)
    h = len(x) // 2
    r = {"whole": feats(str(p))}
    for k, seg in (("A", x[:h]), ("B", x[h:])):
        fp = os.path.join(td, "c.wav"); sf.write(fp, seg, sr); r[k] = feats(fp)
    out[p.stem] = r
Path(sys.argv[2]).write_text(json.dumps(out)); print(len(out))
