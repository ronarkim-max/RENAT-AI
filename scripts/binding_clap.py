"""Local, read-only, fixed-window CLAP analysis. No waveform or embeddings exported."""
import os
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_HUB_KERNELS="NO",
                  HF_HUB_DISABLE_TELEMETRY="1",CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false")
from pathlib import Path
import json
import hashlib
from time import perf_counter
import sys
import wave
import numpy as np

REV = "a0b4534a14f58e20944452dff00a22a06ce629d1"
SHA = "01860ef23efc8fa989734ec8986cd72f7ad782a5791a0027959d820fad5b9f23"
TEXT = ["a sound with a distinct delayed echo", "a dry direct sound with no echo",
        "bright ringing glass chimes", "dark low plucked strings",
        "repeating reflections in a spacious room", "a close sound in a dead room"]


def sound(folder):
    path = folder/"master.wav"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(
            (folder/"observation.json").read_bytes())["media"]["wav"]:
        raise ValueError("unbound audio")
    with wave.open(str(path),"rb") as f:
        if (f.getframerate(),f.getsampwidth(),f.getnchannels())!=(48000,2,2):
            raise ValueError("unknown PCM")
        return np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").reshape(-1,2).astype(np.float32)/32768


def folders(root,i):
    return {k:root/("space01" if k in ("projected","shuffled") else "pilot01")/
            (str(i)+"-"+k) for k in ("B","C","D","cut","projected","shuffled")}


def run(root,model,level=False):
    tic = perf_counter()
    if json.loads((model/"REVISION.json").read_bytes())["commit"]!=REV:
        raise ValueError("revision")
    with (model/"model.safetensors").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("unsafe checkpoint")
    import torch
    from transformers import ClapModel,ClapProcessor
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    np.random.seed(19)
    torch.manual_seed(19)
    net = ClapModel.from_pretrained(str(model),local_files_only=True,use_safetensors=True).eval()
    proc = ClapProcessor.from_pretrained(str(model),local_files_only=True)
    def unit(x):
        z = x if torch.is_tensor(x) else x.pooler_output
        return torch.nn.functional.normalize(z,dim=-1).numpy()
    out = dict(revision=REV,sha=SHA,text=TEXT,load=perf_counter()-tic,panels={},level=level)
    start = perf_counter()
    with torch.inference_mode():
        t = unit(net.get_text_features(**proc(text=TEXT,return_tensors="pt",padding=True)))
        for i in (0,3):
            rows = {}
            for name,folder in folders(root,i).items():
                if name in ("B","C"):
                    continue
                x = sound(folder).mean(1)
                rows[name] = []
                for q in (x[:480000],x[-480000:]):
                    if level:
                        q = q*(.05/max(float(np.sqrt(np.mean(q*q))),1e-8))
                    ae = unit(net.get_audio_features(**proc(audio=[q],sampling_rate=48000,
                                                          return_tensors="pt")))[0]
                    rows[name].append(ae)
            out["panels"][str(i)] = {k:dict(sim=(np.array(v)@t.T).tolist(),
                from_cut=[float(1-a@b) for a,b in zip(v,rows["cut"])]) for k,v in rows.items()}
    out["inference"] = perf_counter()-start
    return out


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),"--level" in sys.argv),allow_nan=False))
