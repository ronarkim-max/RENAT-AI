import json, sys, time
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from genesis import plandsl as D, seq, bench
pairs = D.training_pairs(3000, seed=1)
cases, refs, lock = bench.load_v2()
print(D.leak_check([b for b, _ in pairs], [c["brief"] for c in cases]), flush=True)
ex = [seq.SeqPlanner.example(b[:96], D.to_tokens(p)) for b, p in pairs]
params, cfg, vocab, info = seq.train_seq(ex, steps=int(sys.argv[1]), max_len=160, seed=0, log_every=100)
print(json.dumps(info), flush=True)
h = seq.save_params(sys.argv[2], params, cfg, vocab, {"data": "plandsl.training_pairs(3000,seed=1) briefs[:96]", "steps": int(sys.argv[1])})
print("sha", h, flush=True)
