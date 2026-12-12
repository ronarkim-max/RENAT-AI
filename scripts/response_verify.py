"""Independent sample-level checks of new fixture edits (no model imports)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def measure(folder, prefix, digest):
    out = {}
    for k in ("kick","pad","mix"):
        raw = (folder/f"{prefix}-{k}.f64le").read_bytes()
        if sha256(raw).hexdigest() != digest[k]:
            raise ValueError("changed waveform")
        v = np.frombuffer(raw,"<f8")
        # The untouched oscillator can legitimately reach exactly full scale.
        # Only the final mix was specified to remain strictly below it.
        if (len(v)!=192000 or not np.isfinite(v).all() or abs(v).max()>1
                or (k=="mix" and abs(v).max()>=1)):
            raise ValueError("invalid samples")
        out[k] = v
    np.testing.assert_allclose((out["kick"]+out["pad"])*.7,out["mix"],rtol=0,atol=1e-14)
    return out


def verify(folder):
    result = json.loads((folder/"edit.json").read_bytes())
    before = measure(folder,"before",result["before"])
    if not result["applied_in_trial"]:
        if (result["choice"]["cost"] <= 1 or (folder/"proposal.act").exists()
                or any(folder.glob("after-*.f64le"))):
            raise ValueError("unexpected refusal state")
        return dict(verified_edit=False,withheld=True)
    after = measure(folder,"after",result["after"])
    if (not np.array_equal(before["kick"],after["kick"]) or result["pending"]!="conflict-pending"
            or result["stale"]!="stale" or not all(result[k] for k in ("undo","redo","reopen"))
            or result["origin"]!="ai:dev-external(codex)"):
        raise ValueError("preservation check failed")
    if {(r["node"],r["param"]) for r in result["edits"]} != {("gain","out_max"),("sm","time_s")}:
        raise ValueError("unexpected operation")
    a,b = before["pad"],after["pad"]
    rms_change = float(10*np.log10((b@b)/(a@a)))
    peak_change = float(20*np.log10(abs(b).max()/abs(a).max()))
    if abs(rms_change+2)>.5 or abs(peak_change+1.2)>.75:
        raise ValueError("missed edit target")
    return dict(verified_edit=True,withheld=False,kick_max_delta=0.,rms_change=rms_change,
                peak_change=peak_change,mix_peak=float(abs(after["mix"]).max()),
                changed_samples=int((before["mix"]!=after["mix"]).sum()))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folders",type=Path,nargs="+")
    for folder in p.parse_args().folders:
        print(json.dumps(verify(folder)))
