"""REV-3 part 3 scoring (PREREG-REV3)."""
import json
import sys
from pathlib import Path

import numpy as np


def fmeasure(ref, est, tol=0.07):
    ref = np.asarray(ref); est = np.asarray(est); used = set(); tp = 0
    for t in ref:
        c = [i for i in range(len(est)) if i not in used and abs(est[i] - t) <= tol]
        if c:
            used.add(min(c, key=lambda i: abs(est[i] - t))); tp += 1
    P = tp / max(1, len(est)); R = tp / max(1, len(ref)); return 2 * P * R / (P + R) if P + R else 0.0


def bpm_ok(true, est, tol=0.04):
    return any(abs(est - true * m) <= tol * true * m for m in (0.5, 1.0, 2.0))


def main(out_dir, gt_dir, ace_prompts, res_out):
    R = {}; P = {p["id"]: p for p in json.load(open(ace_prompts))}
    for s in range(41, 47):
        r = json.load(open(Path(out_dir) / f"c5s{s}.json")); e = json.load(open(Path(gt_dir) / f"s{s}" / "events.json")); sp = json.load(open(Path(gt_dir) / f"s{s}" / "spec.json"))
        bpm = e["key"]["bpm"]; ref = np.arange(0, 64.0, 60.0 / bpm); bounds = sp["form"][0][1:-1]
        est_b = sorted({round(x["start"], 2) for x in r["segments"]} - {0.0}); est_b = [b for b in est_b if b < 63.5]
        hits = sum(any(abs(b - t) <= 1.5 for b in est_b) for t in bounds)
        R[f"c5s{s}"] = {"true_bpm": bpm, "est_bpm": r["bpm"], "bpm_ok": bpm_ok(bpm, r["bpm"]), "beat_F": round(fmeasure(ref, r["beats"]), 3),
                        "beat_F_offbeat_check": round(fmeasure(ref + 30.0 / bpm, r["beats"]), 3), "downbeats": len(r["downbeats"]),
                        "bound_hits": f"{hits}/{len(bounds)}", "labels": [x["label"] for x in r["segments"]]}
    for i in range(1, 7):
        r = json.load(open(Path(out_dir) / f"a{i}.json")); b = P[f"a{i}"]["bpm"]
        R[f"a{i}"] = {"prompt_bpm": b, "est_bpm": r["bpm"], "bpm_ok": bpm_ok(b, r["bpm"]), "labels": [x["label"] for x in r["segments"]],
                      "bounds": [round(x["start"], 1) for x in r["segments"]]}
    c5 = [v for k, v in R.items() if k.startswith("c5")]
    R["primary"] = {"beatF>=0.8": sum(v["beat_F"] >= 0.8 for v in c5), "bpm_ok_c5": sum(v["bpm_ok"] for v in c5),
                    "met": sum(v["beat_F"] >= 0.8 for v in c5) >= 4 or sum(v["bpm_ok"] for v in c5) >= 5}
    R["secondary"] = {"bpm_ok_ace": sum(R[f"a{i}"]["bpm_ok"] for i in range(1, 7)),
                      "c5_bound_hits": f"{sum(int(v['bound_hits'].split('/')[0]) for v in c5)}/{sum(int(v['bound_hits'].split('/')[1]) for v in c5)}"}
    json.dump(R, open(res_out, "w"), indent=1)
    for k, v in R.items():
        print(k, {x: y for x, y in v.items() if x not in ("labels", "bounds")} if isinstance(v, dict) else v)


if __name__ == "__main__":
    main(*sys.argv[1:5])
