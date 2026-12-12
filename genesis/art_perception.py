"""Observation of development works from samples and pixels alone.

Outputs describe form and possible relations. No axis is a quality score.
Inputs are unnamed and need not have come from an Act graph.
"""
from __future__ import annotations

import numpy as np

from . import av_timing, response


class InsufficientEvidence(ValueError):
    """Do not infer an edit from a missing or uninformative observation."""


def unit(x):
    x = np.asarray(x, dtype=float)
    lo, hi = np.quantile(x, [.05, .95], axis=0)
    return np.clip((x-lo)/np.maximum(hi-lo, 1e-8), 0., 1.)


def features(audio, rate, fps):
    """Two-channel power per band. Side energy is kept separate."""
    if audio.ndim != 2 or audio.shape[-1] != 2 or not np.isfinite(audio).all():
        raise InsufficientEvidence("invalid stereo")
    if rate != 48000 or fps <= 0 or rate % fps or len(audio) % (rate//fps):
        raise InsufficientEvidence("unsupported observation clock")
    if np.abs(audio).max(initial=0) < 1e-5:
        raise InsufficientEvidence("no measurable audio")
    bins = rate//fps
    freq = np.fft.rfftfreq(2048, 1/rate)
    bounds = [0, 95, 170, 290, 480, 930, 2000, 5600, 24001]
    ids = np.searchsorted(freq, bounds[:-1])
    window = np.hanning(2048)
    groups = audio.reshape(-1,bins,2)
    result = []
    # Bound the spectrum scratch space independently of clip duration.
    for start in range(0,len(groups),16):
        x = groups[start:start+16].astype(np.float64)
        rms = np.sqrt(np.mean(x**2, axis=(1,2)))
        side = np.sqrt(np.mean((x[:,:,0]-x[:,:,1])**2,axis=1))/np.maximum(2*rms,1e-8)
        x = np.pad(x,((0,0),(1024,1024),(0,0)))
        frames = np.lib.stride_tricks.sliding_window_view(x,2048,axis=1)[:,::1024]
        spec = np.abs(np.fft.rfft(frames*window,axis=-1))**2
        bands = np.add.reduceat(spec.mean(axis=(1,2)),ids,axis=-1)
        shaped = np.sqrt(bands/np.maximum(bands.sum(1,keepdims=True),1e-10))
        result.append(np.column_stack([rms, side, shaped]))
    return np.concatenate(result)


def surface_colour(rgb):
    """One frame of the same visible-surface measurement used by vision()."""
    current = rgb[:,:,:3].astype(np.float32)/255
    y = current[:,:,0]*.2126+current[:,:,1]*.7152+current[:,:,2]*.0722
    mask = y>.04
    if not mask.any():
        raise InsufficientEvidence("no visible surface")
    return current, y, mask, current[mask].mean(0)


def vision(frames):
    if (frames.ndim != 4 or frames.dtype != np.uint8 or frames.shape[-1] not in (3,4)
            or not all(frames.shape) or min(frames.shape[1:3]) < 10):
        raise InsufficientEvidence("invalid frames")
    n,h,w,_ = frames.shape
    # Fixed 4x5 viewport retains coarse location without a figure/ground label.
    yy,xx = np.arange(5)*h//4,np.arange(6)*w//5
    cells = np.outer(np.diff(yy),np.diff(xx))
    curves = []
    prev = None
    grey = np.empty((n,h,w),dtype=np.float32)
    for i,rgb in enumerate(frames):
        current, y, mask, colours = surface_colour(rgb)
        grey[i] = y
        diff = float(np.abs(current-prev).mean()) if prev is not None else 0.
        prev = current
        x = np.arange(w)/w @ mask.mean(0)/mask.mean()
        z = np.arange(h)/h @ mask.mean(1)/mask.mean()
        grid = np.add.reduceat(np.add.reduceat(y,yy[:-1],axis=0),xx[:-1],axis=1)
        grid = (grid/cells).flatten()
        curves.append([mask.mean(), diff, x, z, *colours, *grid])
    return np.asarray(curves), grey


def boundary(x, half):
    """Linear self-similarity checkerboard, without materializing T x T."""
    if half < 1 or 2*half>len(x):
        raise ValueError("invalid context")
    w = np.exp(-.5*((np.arange(half)+.5)/(.5*half))**2)
    w /= w.sum()
    k = np.concatenate([-w[::-1],w])
    views = np.lib.stride_tricks.sliding_window_view(x,2*half,axis=0)
    out = np.zeros(len(x),dtype=float)
    out[half:len(x)-half+1] = np.mean((views@k)**2,axis=-1)
    return out


def reciprocal(a, v):
    """Cross-reconstruct seconds in each direction outside a local time gap.

    Both maps are fitted *within* the current work. Distant analogies can
    disagree. This is descriptive cross-fitting, not a held-out prediction.
    """
    def estimate(x,y):
        x = (x-x.mean(0))/np.sqrt(x.shape[1])
        err = []
        for i in range(len(x)):
            other = np.abs(np.arange(len(x))-i)>2
            query = x[i:i+1]
            p = response.infer(x[other],y[other],query,ridge=.08)[0][0]
            err.append(float(np.sqrt(np.mean((y[i]-p)**2))))
        return np.asarray(err)
    return estimate(a,v),estimate(v,a)


def per_second(x,fps):
    return x.reshape(len(x)//fps,fps,*x.shape[1:]).mean(1)


def describe(audio,frames,*,rate=48000,fps=8):
    if (fps<4 or len(frames)<fps*8 or len(frames)%fps
            or len(audio)*fps != len(frames)*rate):
        raise InsufficientEvidence("incomplete time span")
    a = features(audio,rate,fps)
    v,grey = vision(frames)
    rms,area,change = a[:,0],v[:,0],v[:,1]
    if np.ptp(rms)<1e-5 or np.max(change)<1e-5:
        raise InsufficientEvidence("insufficient variation")
    # Use separate scales for section changes, local motion and timbre.
    an, vn = unit(a),unit(v)
    brief = per_second(an,fps)
    space = per_second(vn,fps)
    av,va = reciprocal(brief,space)
    influence = {}
    for key,block in (("audio",an),("view",vn)):
        for window in (fps//2,2*fps):
            b = boundary(block,window)
            influence[key+str(window)] = unit(b.reshape(-1,fps).max(axis=1))
    levels = per_second(rms,fps)
    movement = per_second(change,fps)
    fall = np.maximum(0,np.r_[0,levels[:-1]]-levels)
    return dict(
        mean_rms=levels, movement=movement, cover=per_second(area,fps),
        spread=per_second(a[:,1],fps), fall=unit(fall), a_to_v=av, v_to_a=va,
        audio_peak=rms.reshape(-1,fps).max(1), levels=unit(levels),
        a_boundary=(influence["audio"+str(fps//2)]+influence["audio"+str(2*fps)])/2,
        v_boundary=(influence["view"+str(fps//2)]+influence["view"+str(2*fps)])/2,
        timing=av_timing.observe(grey,audio,fps,rate,radius=max(2,fps//2)))

def choose(d):
    """Disagreement, release and quiet are different reasons to look."""
    levels = d["levels"]
    if len(levels)<12:
        raise InsufficientEvidence("need more room for comparison")
    cases = [
        ("receding", d["fall"]*(1.0-.4*unit(d["movement"]))),
        ("uncertain", np.maximum(unit(d["a_to_v"]),unit(d["v_to_a"]))),
        ("quiet", 1-levels),
        ("counterpoint", np.abs(d["a_boundary"]-d["v_boundary"])),
    ]
    selected = {}
    for reason,cue in cases:
        valid = [i for i in range(1,len(cue)-2) if all(abs(i-j)>=2 for j in selected.values())]
        if not valid:
            raise InsufficientEvidence("overlapping requests")
        selected[reason] = int(valid[int(cue[valid].argmax())])
    return selected


def request(d):
    picked = choose(d)
    times = [i+j/16 for i in sorted(picked.values()) for j in range(16)]
    return dict(selected=picked,times=times)


def confirm(d,frames,detail,fps=8):
    """Retain discrepancies rather than turning missing frames into zero."""
    if len(detail)!=64 or fps!=8:
        raise InsufficientEvidence("incomplete inspection")
    checks = []
    for group,i in enumerate(sorted(choose(d).values())):
        base,_ = vision(frames[i*fps:(i+1)*fps])
        fine,_ = vision(detail[16*group:16*(group+1)])
        err = float(np.max(np.abs(base[:,0]-fine[::2,0])))
        changes = float(fine[1:,1].sum())
        paired = float(base[1:,1].sum())
        ratio = changes/max(paired,1e-8)
        checks.append(dict(second=i, max_coverage_difference=err,
                           motion_ratio=ratio, consistent=bool(err<=.02 and ratio<2.5)))
    return checks


def voice(d,checks,*,intent="residue"):
    """Two mutually incompatible readings of one result, no global reward.

    A 24s control sequence is an affordance of these scores. The sensing
    functions above can also describe other durations without a score.
    """
    if len(d["levels"]) != 24 or intent not in ("residue","fracture"):
        raise ValueError("unknown control layout or reading")
    if len(checks)!=4 or not all(r["consistent"] for r in checks):
        raise InsufficientEvidence("fine and coarse observations disagree")
    energy = d["levels"]
    motion = unit(d["movement"])
    relatedness = 1-unit((d["a_to_v"]+d["v_to_a"])/2)
    # A gap confirmed at full rate can carry a countervoice. A high residual
    # is also a reason to temper a suggested change.
    space = (1-motion)*.42+(1-energy)*.58
    if intent == "residue":
        release = .5*d["fall"]+.27*d["a_boundary"]+.23*space
        support = (.60+.40*relatedness)*release
        result = .078+.66*support
    else:
        # A reading favouring rupture leaves empty seconds almost bare and
        # concentrates the second voice where both layers were already active.
        result = .016+.58*energy*(.60*motion+.40*d["v_boundary"])
    result[-2:] = 0.
    result[-3] *= .58
    return np.round(result,5)


def alternatives(d, checks, audio, quality):
    if (quality["integrated_lufs"] is None or quality["true_peak_dbtp"] is None
            or not np.isfinite(audio).all()):
        raise InsufficientEvidence("missing technical measurement")
    db = min(-18.-quality["integrated_lufs"], -1.5-quality["true_peak_dbtp"])
    rms = np.sqrt((audio.astype(float)**2).mean(0))
    ratio = float(np.clip(np.sqrt(rms[1]/max(rms[0],1e-7)),.81,1.23))
    balance = dict(arm="B",left=.58*ratio,right=.66/ratio,gain=float(np.clip(.67*10**(db/20),.12,1.25)))
    response_line = voice(d,checks)
    density = float(np.mean(d["levels"]>.5))
    gestures = dict(rise=round(.10+.21*density,4),fall=round(.61-.29*density,4))
    c = dict(arm="C",levels=response_line.tolist(),**gestures)
    depth = float(np.clip(.18+.13*(1-np.mean(d["levels"])),.04,.33))
    transfer = dict(arm="D",levels=response_line.tolist(),**gestures,
                    memory=round(.57+.7*(1-density),4),depth=round(depth,5),
                    extent=round(float(np.clip(np.quantile(d["audio_peak"],.92)*1.3,.03,.55)),5))
    # Rotate only the evidence-bearing portion, preserving the ending and
    # multiset of proposed levels. No additional look at the output.
    rotated = np.r_[np.roll(response_line[:-3],7),response_line[-3:]]
    shuffled = dict(arm="E",levels=rotated.tolist(),**gestures)
    return [balance,c,transfer,shuffled]
