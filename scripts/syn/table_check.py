"""SYN-1: are DawDreamer renders the same sounds as Table's own Faust renders? (Table = the canonical engine.)
  RENAT_TABLE_DIR=/home/claude/table-p0 /home/claude/venv-diff/bin/python scripts/syn/table_check.py <targets.jsonl> <n> <out.json>
Renders n programs both ways (Table: Act work with a faust node via scripts/table/act_batch.ts, first 4 s of 15 s);
reports MSS(table, dawdreamer) per program vs the MSS between different programs (scale).
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search as S  # noqa: E402

T = [json.loads(l) for l in open(sys.argv[1])]; T = [t for t in T if t["ok"]][: int(sys.argv[2])]
d = tempfile.mkdtemp(prefix="syntc-")
items = [{"act": S.Q.act_of(S.Q.program(S.tuple_(t["expr"]), t["width"])), "out": str(Path(d, f"{i}.wav"))} for i, t in enumerate(T)]
res = S.Q.render_batch(items, d)
R = S.Renderer(); rows = []
dd = [R(S.tuple_(t["expr"]), t["width"]) for t in T]
for i, (t, it) in enumerate(zip(T, items)):
    r = res.get(it["out"], {})
    if not r.get("ok"):
        rows.append({"i": t["i"], "table_ok": False, "stage": r.get("stage")}); continue
    a, sr = sf.read(it["out"], always_2d=True); a = a.T[:, : int(4 * sr)].astype(np.float64) / 0.7  # Act audio_out gain=0.7
    rows.append({"i": t["i"], "table_ok": True, "mss_same": round(S.mss(dd[i], a), 3),
                 "mss_other": round(S.mss(dd[(i + 1) % len(T)], a), 3), "corr": round(float(np.corrcoef(dd[i][0][: a.shape[1]], a[0])[0, 1]), 4)})
    print(json.dumps(rows[-1]), flush=True)
ok = [r for r in rows if r.get("table_ok")]
summ = {"n": len(rows), "table_ok": len(ok), "median_mss_same": float(np.median([r["mss_same"] for r in ok])) if ok else None,
        "median_mss_other": float(np.median([r["mss_other"] for r in ok])) if ok else None, "rows": rows}
Path(sys.argv[3]).write_text(json.dumps(summ, indent=1)); print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))
