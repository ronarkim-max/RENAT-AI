"""Training-only response surfaces from four Genesis dynamics.

Does not import Table, inspect its files, or share render seeds with its trials.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import compile, laws, world
from genesis.util import sha256_bytes

SYSTEMS = ("damped_oscillator", "wind_rotor", "kuramoto", "resource_competition")
FIRST = 610000
COUNT = 384


def sample(seed):
    if not FIRST <= seed < FIRST+COUNT:
        raise ValueError("unknown training simulation")
    rng = np.random.default_rng(seed)
    coords = np.empty((24,2))
    coords[:4] = [[0,0],[0,1],[1,0],[1,1]]
    for i in (4,8):
        a,b,c,d = rng.uniform(.03,.97,4)
        coords[i:i+4] = [[a,c],[a,d],[b,c],[b,d]]
    coords[12:] = rng.random((12,2))
    system = SYSTEMS[seed%4]
    t = np.linspace(0.,1.,36)
    a = rng.uniform(.15,1.0,len(t))
    b = rng.uniform(.15,1.0,len(t))
    f, phase = rng.uniform(.4,4.), rng.random()
    stim = np.sin(2*np.pi*(t*f+phase)) + .3*(a-b)
    gain = rng.uniform(.5,1.5)
    axes = coords[:, rng.permutation(2)]
    axes = np.where(rng.random(2)<.5,axes,1-axes)
    axes = np.expm1(axes*gain)/np.expm1(gain)
    rows = []
    for u,v in axes:
        if system == "damped_oscillator":
            params = dict(freq_hz=.35+u*5., zeta=.01+.65*v)
            drives, obs = {"force": stim}, "position"
        elif system == "wind_rotor":
            params = dict(inertia=.01+u*.16, damping=.001+.04*v)
            drives, obs = {"wind": a*gain*6}, "omega"
        elif system == "kuramoto":
            params = dict(n=8, freq_spread_hz=.05+u*.9, k_scale=.5+12*v)
            drives, obs = {"coupling": b}, "order"
        else:
            params = dict(budget=gain, smoothing_s=.07)
            drives, obs = {"demand_a": (.15+u*2)*a, "demand_b": (.15+v*2)*b}, "share_a"
        sources = [dict(id=name,shape="sensor",values=curve.tolist()) for name,curve in drives.items()]
        links = [[name+".out","r."+name] for name in drives]
        plan = dict(sources=sources, laws=[dict(id="r",kind=system,params=params)],
                    media=[dict(id="light",type="light")], routes=[*links,["r."+obs,"light.intensity"]])
        doc = compile.compile_plan(plan,seed=seed,duration_s=1)
        trace = world.execute(doc)["outputs"]["r."+obs]
        m = np.abs(trace)
        rows.append([np.log(1e-8+np.mean(m*m))*.5, m.max(),
                     np.dot(m,np.linspace(0.,1.,len(m)))/max(m.sum(),1e-8)])
    return coords,np.asarray(rows)


def generate(folder):
    start = perf_counter()
    folder.mkdir(exist_ok=False, parents=True)
    x,y = (np.stack(v) for v in zip(*(sample(seed) for seed in range(FIRST,FIRST+COUNT))))
    if not np.isfinite(y).all():
        raise ValueError("nonfinite simulation")
    record = dict(systems=SYSTEMS, count=len(x), start=FIRST, elapsed=round(perf_counter()-start,3),
                  code={p.name:sha256_bytes(p.read_bytes()) for p in
                        map(Path,[__file__, compile.__file__, world.__file__, laws.__file__])})
    for name,array in (("x",x),("y",y)):
        payload = np.ascontiguousarray(array,dtype="<f8").tobytes()
        (folder/(name+".f64le")).write_bytes(payload)
        record[name] = sha256_bytes(payload)
    (folder/"manifest.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    print(json.dumps(record))


def read(folder):
    meta = json.loads((folder/"manifest.json").read_bytes())
    if (meta["count"] != COUNT or meta["start"] != FIRST or meta["systems"] != list(SYSTEMS)):
        raise ValueError("wrong simulation provenance")
    for path in map(Path,[__file__, compile.__file__, world.__file__, laws.__file__]):
        if sha256_bytes(path.read_bytes()) != meta["code"][path.name]:
            raise ValueError("simulation code mismatch")
    arrays = []
    for name, d in (("x",2),("y",3)):
        payload = (folder/(name+".f64le")).read_bytes()
        if sha256_bytes(payload) != meta[name]:
            raise ValueError("changed simulation")
        a = np.frombuffer(payload,"<f8").reshape(COUNT,24,d)
        if not np.isfinite(a).all():
            raise ValueError("nonfinite training data")
        arrays.append(a)
    return *arrays,meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    generate(p.parse_args().folder)
