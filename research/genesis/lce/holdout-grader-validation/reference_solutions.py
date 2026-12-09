import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from genesis import synth
import lce001_run as G
T = {t["id"]: t for t in json.load(open("research/genesis/lce/lce001-ai-holdout-v0.json"))["tasks"]}
def sig(i, d="out", td="static", typ="signal"): return {"id": i, "direction": d, "type": typ, "unit": "1", "time_domain": td}
REF = {
"graph_ws_clustering": dict(class_name="WS", module_id_suffix="ws", ports=[sig("clustering")],
  parameters=[{"id":"nodes","type":"integer","default":100,"range":[4,100000]},{"id":"neighbors","type":"integer","default":6,"range":[2,1000]},{"id":"rewire","type":"number","default":0.1,"range":[0,1]}],
  lifecycle=["init","step"], module_py="import numpy as np, networkx as nx\nclass WS:\n    def init(self,p,seed):\n        self.p=p; self.seed=seed; return {}\n    def step(self,inputs,n,rate_hz):\n        g=nx.watts_strogatz_graph(self.p['nodes'],self.p['neighbors'],self.p['rewire'],seed=self.seed)\n        return {'clustering':np.array([nx.average_clustering(g)])}\n"),
"dsp_butter_lowpass": dict(class_name="LP", module_id_suffix="lp", ports=[sig("x","in","control"),sig("y","out","control")],
  parameters=[{"id":"cutoff_hz","type":"number","default":5.0,"range":[0.001,1e6]},{"id":"order","type":"integer","default":4,"range":[1,16]}],
  lifecycle=["init","step","reset"], module_py="import numpy as np\nfrom scipy import signal\nclass LP:\n    def init(self,p,seed):\n        self.p=p; self.sos=None; self.zi=None; self.fs=None; return {}\n    def step(self,inputs,n,rate_hz):\n        if self.sos is None or self.fs!=rate_hz:\n            self.fs=rate_hz; self.sos=signal.butter(self.p['order'],self.p['cutoff_hz'],fs=rate_hz,output='sos'); self.zi=np.zeros((self.sos.shape[0],2))\n        y,self.zi=signal.sosfilt(self.sos,inputs.get('x',np.zeros(n)),zi=self.zi)\n        return {'y':y}\n    def reset(self):\n        self.sos=None; return {}\n"),
"chaos_lorenz_points": dict(class_name="L", module_id_suffix="lorenz", ports=[sig("points",typ="geometry.points")],
  parameters=[{"id":"sigma","type":"number","default":10.0},{"id":"rho","type":"number","default":28.0},{"id":"beta","type":"number","default":8/3},{"id":"dt","type":"number","default":0.01,"range":[1e-6,1]},{"id":"steps","type":"integer","default":5000,"range":[1,10000000]}],
  lifecycle=["init","step"], module_py="import numpy as np\nclass L:\n    def init(self,p,seed):\n        self.p=p; return {}\n    def step(self,inputs,n,rate_hz):\n        s,r,b,dt=self.p['sigma'],self.p['rho'],self.p['beta'],self.p['dt']\n        f=lambda v: np.array([s*(v[1]-v[0]),v[0]*(r-v[2])-v[1],v[0]*v[1]-b*v[2]])\n        v=np.ones(3); out=np.empty((self.p['steps'],3))\n        for i in range(self.p['steps']):\n            out[i]=v; k1=f(v); k2=f(v+dt/2*k1); k3=f(v+dt/2*k2); k4=f(v+dt*k3); v=v+dt/6*(k1+2*k2+2*k3+k4)\n        return {'points':out}\n"),
"geom_buffer_area": dict(class_name="B", module_id_suffix="buf", ports=[sig("area"),sig("vertices")],
  parameters=[{"id":"side","type":"number","default":1.0,"range":[0,1e9]},{"id":"radius","type":"number","default":0.25,"range":[0,1e9]},{"id":"resolution","type":"integer","default":64,"range":[1,4096]}],
  lifecycle=["init","step"], module_py="import numpy as np\nfrom shapely.geometry import box\nclass B:\n    def init(self,p,seed):\n        self.p=p; return {}\n    def step(self,inputs,n,rate_hz):\n        s=self.p['side']; g=box(0,0,s,s).buffer(self.p['radius'],quad_segs=self.p['resolution'],join_style='round')\n        return {'area':np.array([g.area]),'vertices':np.array([float(len(g.exterior.coords))])}\n"),
"stoch_gillespie_decay": dict(class_name="G", module_id_suffix="gil", ports=[sig("count","out","control")],
  parameters=[{"id":"k","type":"number","default":1.0,"range":[0,1e9]},{"id":"a0","type":"integer","default":1000,"range":[0,10000000]}],
  lifecycle=["init","step"], module_py="import numpy as np\nclass G:\n    def init(self,p,seed):\n        self.k=p['k']; self.a=p['a0']; self.rng=np.random.default_rng(seed); self.t=0.0; self.i=0; self.next=self._draw(); return {}\n    def _draw(self):\n        return self.t+self.rng.exponential(1/(self.k*self.a)) if self.a>0 and self.k>0 else np.inf\n    def step(self,inputs,n,rate_hz):\n        out=np.empty(n)\n        for j in range(n):\n            ts=self.i/rate_hz\n            while self.next<=ts:\n                self.t=self.next; self.a-=1; self.next=self._draw()\n            out[j]=self.a; self.i+=1\n        return {'count':out}\n"),
}
class S:
    usage={"prompt":0,"completion":0}
    def __init__(s,a): s.a=a
    def chat(s,m,max_tokens=0,temperature=0): return json.dumps(s.a)
for tid, ref in REF.items():
    t = T[tid]; ref = dict(ref, title=tid, capabilities=[], self_tests=[])
    r = synth.synthesize(t["request"], S(ref), library=t["library"], out_root=Path(tempfile.mkdtemp()), model_label="REFERENCE-grader-validation")
    py = synth.prepare_env(t["library"])[0]
    hid = [G.hidden_check(r.module_dir, py, h) for h in t["hidden"]] if r.module_dir else []
    print(tid, r.status, r.errors[:1], [(ok, det) for ok, det in hid], r.timings_ms)
