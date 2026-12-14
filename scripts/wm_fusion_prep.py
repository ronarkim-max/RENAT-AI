"""Latent-fusion prep: run the frozen WM-2 graph world model over each work and store its per-node latent states
(sorted node ids, h=96) so a projector can place them into the language model as soft tokens (one per node, in the
order of the Act text). Output: <out>.npz with arrays w<seed>_h (n_nodes x 96) and w<seed>_ids (node ids).
  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/wm_fusion_prep.py <model_dir> <out.npz> <seeds: a-b,c-d,...>
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm2_model as M  # noqa: E402
import wm2_plan as PL  # noqa: E402


@torch.no_grad()
def node_states(m, norm, g):
    X, E, o, b, nb = M.collate([(0, g, [], None)], norm)
    hN = m.inp(X)
    src, dst, port, sp = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
    et = m.port(port) + m.srcp(sp)
    for _ in range(m.rounds):
        msg = m.msg(torch.cat([hN[src], et], 1))
        agg = torch.zeros_like(hN).index_add_(0, dst, msg)
        mb = m.back(torch.cat([hN[dst], et], 1))
        aggb = torch.zeros_like(hN).index_add_(0, src, mb)
        hN = m.upd(torch.cat([agg, aggb], 1), hN)
    return hN.numpy().astype(np.float32), sorted(g["nodes"])


def main(model_dir, out, spec):
    m, norm = M.load_model(model_dir)
    seeds = []
    for part in spec.split(","):
        a, b = part.split("-")
        seeds += list(range(int(a), int(b)))
    arrs = {}
    for s in seeds:
        d = tempfile.mkdtemp(prefix="wmf-")
        try:
            _, g, _ = PL.make_work(s, d)
            h, ids = node_states(m, norm, g)
            arrs[f"w{s}_h"] = h
            arrs[f"w{s}_ids"] = np.array(ids)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    np.savez_compressed(out, **arrs)
    print(len(seeds))


if __name__ == "__main__":
    main(*sys.argv[1:4])
