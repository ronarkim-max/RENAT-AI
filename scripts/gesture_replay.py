"""Post-hoc disturbance replay and decoded video check. No target labels in prediction."""
from scripts.gesture_latent import (np,TinyNet,train,observe,encode,sense,transfer,N,KEY)
from scripts.gesture_gallery import radii,rmse
from pathlib import Path
import subprocess
import sys
import json
import hashlib
from time import perf_counter


def adapt():
    # Freeze the original 12-d latent, update only an affine readout on a
    # balanced calibration bank. Preserve the original as a comparison.
    net = train()
    y = np.random.default_rng(8001).uniform(0,1,512)
    x = np.concatenate([encode(sense(y,8002+i,k)) for i,k in enumerate((0,.05,.1,.15,.2,.25,.3))])
    z = net.forward(x)[0]
    bank = np.column_stack((z,np.ones(len(z))))
    head = np.linalg.solve(bank.T@bank+.001*np.eye(bank.shape[1]),bank.T@np.tile(y,7))
    net.p["W2"][1] = head[:-1]
    net.p["b2"][1] = head[-1]
    return net


def stress():
    base = train()
    start = perf_counter()
    revised = adapt()
    out = dict(seconds_including_retrain=perf_counter()-start,
               head=revised.p["W2"][1].tolist(),bias=float(revised.p["b2"][1]))
    for i,k in enumerate((0,.04,.12,.17,.28,.35,.45)):
        y = np.random.default_rng(9001+i).uniform(0,1,1024)
        x = encode(sense(y,9100+i,k))
        out[str(k)] = [rmse(v.clip(0,1),y) for v in (base.forward(x)[1][:,1],
                      revised.forward(x)[1][:,1],(x[:,4]-.22)/.6)]
    return out


def measure(path):
    cmd = ["ffmpeg","-v","error","-threads","1","-i",str(path),"-an","-f","rawvideo",
           "-pix_fmt","rgb24","pipe:1"]
    u = (np.arange(384)+.5)/384-.5
    rr = u[:,None]**2+u[None,:]**2
    results = []
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        for _ in range(N):
            frame = np.frombuffer(proc.stdout.read(480*1152*3),dtype=np.uint8).reshape(480,1152,3)
            # Exclude cue marks and estimate foreground against corner background.
            v = frame[38:422].reshape(384,3,384,3).astype(float).max(3)
            mass = np.maximum(0,v-30)
            results.append(np.sqrt((mass*rr[:,None,:]).sum((0,2))/mass.sum((0,2))))
        if proc.stdout.read(1) or proc.wait():
            raise RuntimeError("unexpected stream")
    return np.array(results)


def run(root,folder):
    log = json.loads((root/"gallery.json").read_bytes())
    result = dict(stress=stress())
    for name in ("initial","factored"):
        path = folder/("Iris-"+name+".mp4")
        obs = measure(path)
        result[name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),tests=[])
        for k,row in enumerate(log["variants"][name]):
            target = transfer(np.array(row["source"]),KEY[k])
            result[name]["tests"].append(dict(rmse=rmse(obs[:,k],.155+.141*target),
                  correlation=float(np.corrcoef(obs[:,k],target)[0,1]),
                  shifted=float(np.corrcoef(obs[:,k],np.roll(target,31))[0,1]),
                  min=float(obs[:,k].min()),max=float(obs[:,k].max())))
    return result


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),allow_nan=False))
