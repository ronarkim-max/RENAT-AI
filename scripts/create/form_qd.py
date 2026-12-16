"""CREATE-3 (draft prereg research/genesis/create-2026-12-15/PREREG-CREATE3-DRAFT.md): the form of a piece is illuminated
in a learned behaviour space instead of being fixed per seed or maximised on one objective.
- candidates: K sections (3-6), boundaries and a role x section level matrix, drawn at random (no named form);
- the behaviour of a candidate is measured on its trajectory through RENAT's own sound space (m2 embeddings of the piece's
  chosen voices, no renders): energy over time, distance from the piece's centre over time, novelty between neighbours,
  return of the end to the start; all resampled to 16 time points so forms with different section counts compare;
- descriptors are learned from the population (PCA over the trajectory features, AURORA-style) and an archive grid over the
  first two keeps, per cell, the candidate with the best coherence + contrast; the objective can no longer pull every
  piece to one form because it only ranks within a cell;
- pieces take cells far apart from each other (farthest-point over the occupied cells), logged as an agent rule until the
  intent-to-region mapping is learned from listener answers.
"""
import numpy as np

TOTAL = 64.0
ROLES = ["ground", "body", "motion", "air"]


def random_form(rng):
    k = int(rng.integers(3, 7))
    while True:
        w = rng.dirichlet(np.ones(k) * 2.0) * TOTAL
        if w.min() >= 6.0:
            break
    bounds = [0.0] + list(np.round(np.cumsum(w), 1)); bounds[-1] = TOTAL
    lev = {r: list(np.round(rng.choice([0.0, 0.3, 0.6, 1.0], size=k, p=[0.25, 0.2, 0.25, 0.3]), 2)) for r in ROLES}
    return bounds, lev


def trajectory(bounds, lev, Zr):
    k = len(bounds) - 1
    sec = [sum(lev[r][j] * Zr[r] for r in ROLES) for j in range(k)]
    energy = np.array([sum(lev[r][j] for r in ROLES) for j in range(k)])
    if energy.min() < 0.4:
        return None
    sec = [s / (np.linalg.norm(s) + 1e-9) for s in sec]; cen = np.mean(sec, 0); cen /= np.linalg.norm(cen) + 1e-9
    dist = np.array([1 - s @ cen for s in sec]); nov = np.array([0.0] + [1 - sec[j] @ sec[j - 1] for j in range(1, k)])
    t = np.linspace(0, TOTAL, 16, endpoint=False) + TOTAL / 32; idx = np.searchsorted(bounds[1:], t, side="right")
    feat = np.concatenate([energy[idx] / 4.0, dist[idx], nov[idx], [1 - sec[0] @ sec[-1], k / 6.0]])
    contrast = float(np.mean([1 - sec[j] @ sec[j + 1] for j in range(k - 1)])); coher = float(min(s @ cen for s in sec))
    return feat, contrast, coher


def archive(Zr, rng, n=4000, grid=6):
    C = []
    for _ in range(n):
        b, l = random_form(rng); tr = trajectory(b, l, Zr)
        if tr is not None:
            C.append((b, l, *tr))
    F = np.stack([c[2] for c in C]); mu = F.mean(0); Fc = F - mu
    _, _, Vt = np.linalg.svd(Fc, full_matrices=False); P = Fc @ Vt[:2].T
    qs = [np.quantile(P[:, d], np.linspace(0, 1, grid + 1)[1:-1]) for d in range(2)]
    cells = {}
    for i, c in enumerate(C):
        key = (int(np.digitize(P[i, 0], qs[0])), int(np.digitize(P[i, 1], qs[1])))
        q = c[3] + 0.5 * c[4]
        if key not in cells or q > cells[key][0]:
            cells[key] = (q, i)
    return C, P, cells, Vt[:2]


def spread_pick(cells, P, m, rng):
    """m cells far apart in the learned descriptor plane (farthest-point sampling)."""
    keys = list(cells); pts = np.array([P[cells[k][1]] for k in keys])
    first = int(rng.integers(len(keys))); chosen = [first]
    while len(chosen) < min(m, len(keys)):
        d = np.min(np.linalg.norm(pts[:, None] - pts[chosen][None], axis=2), axis=1); chosen.append(int(np.argmax(d)))
    return [keys[i] for i in chosen]
