"""Separate file and sample checks. No proposal, network or sensory model imports."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(file):
    return json.loads(file.read_bytes())


def digest(p):
    with p.open("rb") as f:
        h=sha256()
        for piece in iter(lambda:f.read(2**20),b""):
            h.update(piece)
    return h.hexdigest()


def extract(path):
    row=read(path/"take.json")
    f=row["frames"]
    check(not f["blank"],"missing picture")
    check(f["frames"]==192 and row["stamp"]["samples"]==1152000,"timebase")
    check(row["stamp"]["audioRate"]==48000 and row["fps"]==8,"rates")
    check(row["quality"]["samples_at_or_over_full_scale"]==0,"clipping")
    check(row["origin"]=="ai:dev-external(codex)" and row["reopen"],"origin or reopen")
    if row["arm"]!="A":
        check(row["stale"] and row["undo"] and row["redo"],"recovery")
    pcm=path/"audio.f32le"
    pix=path/"coarse.rgba"
    check(digest(pcm)==row["pcm"] and digest(pix)==f["hash"],"wrong sensory hash")
    check(pcm.stat().st_size==1152000*2*4 and pix.stat().st_size==192*160*100*4,"length")
    raw=np.memmap(pcm,mode="r",dtype="<f4",shape=(1152000,2))
    frames=np.memmap(pix,mode="r",dtype=np.uint8,shape=(192,100,160,4))
    check(np.isfinite(raw).all() and np.max(np.abs(raw))<1,"invalid samples")
    check(np.any(raw[:,0]!=raw[:,1]) and np.min(np.sum(frames[:,:,:,3],axis=(1,2)))>0,"collapsed output")
    return row,raw,frames


def difference(a,b):
    """Physical changes, with their location. Larger does not mean better."""
    _,x,u=a
    _,y,v=b
    rms=np.sqrt(np.mean((y.astype(float)-x).reshape(24,-1)**2,axis=1))
    pixels=[]
    for i in range(24):
        a8,b8=u[8*i:8*i+8,:,:,:3],v[8*i:8*i+8,:,:,:3]
        pixels.append(float(np.mean(np.max(np.abs(a8.astype(np.int16)-b8),axis=-1)>=8)))
    return dict(audio_rms=rms.tolist(),fraction_rgb_delta_ge8=pixels,
                audio_max_at=int(np.argmax(rms)) if np.max(rms)>0 else None,
                visual_max_at=int(np.argmax(pixels)) if max(pixels)>0 else None,
                audio_changed=bool(np.any(x!=y)),pixels_changed=bool(np.any(u!=v)))


def decode(path,take,source,frames):
    m=read(path/"movie.json")
    clip=path/"clip.mp4"
    check(digest(clip)==m["mp4"] and take["stamp"]["hash"]==m["revision"],"movie provenance")
    check(m["count"]==576 and not m["blank"],"missing source frames")
    tags="stream=codec_type,width,height,channels,sample_rate,start_time,duration,nb_frames,r_frame_rate"
    meta=subprocess.check_output(["ffprobe","-v","error","-show_entries",tags,"-of","json",str(clip)])
    streams=json.loads(meta)["streams"]
    check(len(streams)==2 and all(float(s["duration"])==24 and float(s["start_time"])==0 for s in streams),"stream duration")
    v,a=streams
    check(v["codec_type"]=="video" and v["width"]==960 and v["height"]==600
          and int(v["nb_frames"])==576 and v["r_frame_rate"]=="24/1","frame count")
    check(int(a["sample_rate"])==48000 and a["channels"]==2,"audio layout")
    ff=["ffmpeg","-nostdin","-hide_banner","-threads","1","-filter_threads","1","-i",str(clip)]
    level=subprocess.run([*ff,"-vn","-af","ebur128=peak=true:framelog=verbose","-f","null","-"],
                         stderr=subprocess.PIPE,check=True).stderr.decode(errors="replace")
    s=level.split("Summary:")[-1]
    def value(label):
        hit=re.search(r"\b"+label+r":\s*([-+.\d]+)",s)
        check(hit,"missing "+label)
        return float(hit.group(1))
    lufs,peak=value("I"),value("Peak")
    check(abs(lufs-m["target"])<=.3 and peak<0,"level mismatch")
    raw=subprocess.check_output([*ff,"-loglevel","error","-vn","-f","f32le","pipe:1"])
    audio=np.frombuffer(raw,dtype="<f4").reshape(-1,2)
    check(len(audio)==len(source) and np.isfinite(audio).all() and np.max(np.abs(audio))<1,"AAC output")
    expected=source.astype(float)*10**(m["gain"]/20)
    def snr(x,y):
        return 10*np.log10(np.mean(x*x)/max(1e-20,np.mean((x-y)**2)))
    db=snr(expected,audio)
    change=snr(expected,audio[:,::-1])
    check(db>14 and db>change,"wrong or swapped stereo")
    # Sample exact frame indices rather than matching by a best-fit shift.
    raw=subprocess.check_output([*ff,"-loglevel","error","-an","-vf",
        r"select=not(mod(n\,3)),scale=160:100:flags=area","-fps_mode","passthrough",
        "-pix_fmt","rgb24","-threads","1","-f","rawvideo","pipe:1"])
    rgb=np.frombuffer(raw,np.uint8).reshape(192,100,160,3)
    check(np.min(np.max(rgb,axis=(1,2,3)))>20,"empty decoded picture")
    err=np.mean(np.abs(frames[:,:,:,:3].astype(np.int16)-rgb),axis=(1,2,3))
    # The two independently rasterized resolutions need not match pixel for pixel.
    return dict(hash=m["mp4"],source_edges=m["edges"],source_duration=24,
                lufs=lufs,peak_db=peak,stereo_snr_db=float(db),swapped_snr_db=float(change),
                mean_rgb_mae=float(err.mean()),max_rgb_mae=float(err.max()),frames=576,
                seconds=m["elapsed_s"],node_rss_kib=m["node_rss_kib"],bytes=m["bytes"])

def run(parent,slug,serial,out,*,movies=False):
    start=perf_counter()
    trials={}
    for arm in ("A","B","C","D","E","cut"):
        path=parent/f"{slug}-{arm}{serial}"
        x=extract(path)
        row=x[0]
        check(row["arm"]==arm,"arm")
        if trials:
            base=trials["A"][0]
            check(row["token"]==base["token"] and row["source"]==base["source"],"original")
            check(row["digests"]["lead"]==base["digests"]["lead"],"protected lead")
        trials[arm]=x
    contrasts={}
    for a,b in (("A","B"),("A","C"),("A","D"),("B","C"),("C","D"),("C","E"),
                ("C","cut"),("D","cut")):
        contrasts[a+"-"+b]=difference(trials[a],trials[b])
    check(not contrasts["A-B"]["pixels_changed"],"mix changed picture")
    check(not contrasts["C-cut"]["audio_changed"] and not contrasts["C-cut"]["pixels_changed"],"cut residue")
    check(trials["cut"][0]["digests"]==trials["C"][0]["digests"],"cut waveform mismatch")
    check(all(contrasts["D-cut"][k] for k in ("audio_changed","pixels_changed")),"ineffective routing")
    summary=dict(contrasts=contrasts,versions={k:v[0]["stamp"]["hash"] for k,v in trials.items()})
    if movies:
        summary["movies"]={arm:decode(parent/f"{slug}-movie-{arm}{serial}",*trials[arm])
                           for arm in ("A","B","C","D","E")}
    summary["elapsed_s"]=perf_counter()-start
    with out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(summary,f,allow_nan=False,indent=2)
        f.write("\n")
    print(slug, [(k,v["audio_max_at"],v["visual_max_at"]) for k,v in contrasts.items()])
    for k,v in summary.get("movies",{}).items():
        print(k,v["lufs"],v["peak_db"],round(v["stereo_snr_db"],2),
              "edges",len(v["source_edges"]),"rgb",round(v["mean_rgb_mae"],2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parent",type=Path)
    p.add_argument("slug")
    p.add_argument("serial",type=int)
    p.add_argument("out",type=Path)
    p.add_argument("--movies",action="store_true")
    run(**vars(p.parse_args()))
