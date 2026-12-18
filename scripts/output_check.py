"""Evaluate existing Genesis scalar outputs. No rendering, audio, or policy promotion."""
import json
from time import perf_counter
from genesis import invent
from scripts.motion_select import np,gestures,corpus,targets,DT


def has_control(e):
    return e[0]=="u" or any(has_control(v) for v in e[1:] if isinstance(v,(tuple,list)))


def controls():
    t = np.linspace(0,1,600)
    a = gestures(t)
    return np.vstack((a,.45*a)),np.column_stack((2*t-1,1-8*(t-.5)**2))


def costs(law,u,goal,stride):
    state = np.tile([.1,.11],(len(u),1))
    delta = np.zeros((len(u),goal.shape[1]))
    for b,target in zip(u[:,::stride].T,goal[::stride]):
        state += DT*stride*law["scale"]*targets(law["f"],np.column_stack((state,b)))
        if not np.isfinite(state).all() or np.max(abs(state))>1e6:
            return None
        output = np.broadcast_to(invent.ev(law["out"],state.T,b),(len(b),))
        delta += (output[:,None]-target)**2
    return np.sqrt(delta*stride/u.shape[1]) if np.isfinite(delta).all() else None


def decide(a,b):
    if a is None or b is None:
        return True
    gap = np.sort(a,axis=0)
    return bool(np.any(a.argmin(0)!=b.argmin(0)) or
                np.any(gap[1]-gap[0] < .05*(gap[-1]-gap[0])))


def inputs(stress):
    u,goal = controls()
    if stress:
        rng = np.random.default_rng(10402)
        u = rng.uniform(-1,1,(12,600))
        u[:6] *= (np.arange(600)%7==1)
        u[6:] = np.repeat(u[6:,:200],3,axis=1)
    return u,goal


def run(stress=False):
    laws = corpus(10401 if stress else 10301,96)
    u,goal = inputs(stress)
    records = []
    durations = dict(exact=0.,coarse=0.,fallback=0.)
    with np.errstate(all="ignore"):
        for i,law in enumerate(laws):
            start = perf_counter()
            exact = costs(law,u,goal,1)
            durations["exact"] += perf_counter()-start
            if exact is None:
                raise ArithmeticError(i)
            start = perf_counter()
            a,b = costs(law,u,goal,4),costs(law,u,goal,8)
            retry = decide(a,b)
            durations["coarse"] += perf_counter()-start
            if retry:
                start = perf_counter()
                chosen = costs(law,u,goal,1)
                durations["fallback"] += perf_counter()-start
            else:
                chosen = a
            picks = {k:(exact if v is None else v).argmin(0).tolist()
                     for k,v in dict(four=a,eight=b,adaptive=chosen).items()}
            records.append(dict(index=i,exact=exact.tolist(),picks=picks,retry=retry,
                                overflow=[a is None,b is None],
                                state_path=any(map(has_control,law["f"])),direct=has_control(law["out"])))
    costs_all = np.array([r["exact"] for r in records])
    span = np.ptp(costs_all,axis=1)
    valid = span>1e-4
    out = dict(seconds=durations,active=int(valid.sum()),retry=sum(r["retry"] for r in records),
               overflow=np.sum([r["overflow"] for r in records],axis=0).tolist(),records=records)
    for name in picks:
        idx = np.array([r["picks"][name] for r in records])
        err = np.take_along_axis(costs_all,idx[:,None,:],axis=1)[:,0]-costs_all.min(1)
        rel = err[valid]/span[valid]
        out[name] = dict(hit=float(np.mean(err[valid]<1e-8)),regret=float(rel.mean()),
                         worst=float(rel.max()),above_one=int(sum(rel>.01)))
    return out


if __name__=="__main__":
    import sys
    print(json.dumps(run("--stress" in sys.argv),allow_nan=False))
