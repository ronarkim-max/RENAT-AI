"""RENAT-own minimal Lenia executor + descriptors (ALIFE-1). numpy only, no downloads.

Genome (6 values, all in [0,1], mapped to physical parameters):
  g0 mu      growth centre      0.05 .. 0.45
  g1 sigma   growth width       0.003 .. 0.08 (log scale)
  g2 b2      weight of 2nd kernel ring (0 = single ring)
  g3 b3      weight of 3rd kernel ring
  g4 dens    initial noise density   0.2 .. 1.0
  g5 size    initial patch side, fraction of grid 0.15 .. 0.5
Fixed: grid N=64 (torus), kernel radius R=10, dt=0.1, T=200 steps.
Init noise uses a fixed per-genome RNG seed (hash of the genome) so a genome is a deterministic program.
"""
import numpy as np

N, R, DT, T = 64, 10, 0.1, 200


def phys(g):
    g = np.clip(np.asarray(g, float), 0, 1)
    mu = 0.05 + 0.40 * g[..., 0]
    sigma = np.exp(np.log(0.003) + (np.log(0.08) - np.log(0.003)) * g[..., 1])
    return mu, sigma, g[..., 2], g[..., 3], 0.2 + 0.8 * g[..., 4], 0.15 + 0.35 * g[..., 5]


_yy, _xx = np.mgrid[:N, :N]
_D = np.sqrt(np.minimum(_yy, N - _yy) ** 2 + np.minimum(_xx, N - _xx) ** 2) / R


def kernels_fft(b2, b3):
    """Batch of ring kernels (Lenia 'beta' peaks [1,b2,b3]) in Fourier space."""
    B = len(b2)
    peaks = np.stack([np.ones(B), b2, b3], 1)  # (B,3)
    r = _D[None]  # (1,N,N)
    K = np.zeros((B, N, N))
    for k in range(3):
        # ring k occupies r in [k/3,(k+1)/3); bump within ring
        loc = r * 3 - k
        inside = (loc >= 0) & (loc < 1) & (r < 1)
        bump = np.where(inside, np.exp(4 - 1 / np.maximum(loc * (1 - loc), 1e-9)), 0.0)
        K += peaks[:, k, None, None] * bump
    K /= K.sum(axis=(1, 2), keepdims=True)
    return np.fft.rfft2(K)


def init_state(G):
    mu, sigma, b2, b3, dens, size = phys(G)
    A = np.zeros((len(G), N, N))
    for i, g in enumerate(G):
        rng = np.random.default_rng(int(np.round(np.asarray(g) * 1e6).astype(np.int64).sum()) % (2**32))
        s = max(3, int(round(size[i] * N)))
        o = (N - s) // 2
        A[i, o:o + s, o:o + s] = rng.random((s, s)) * (rng.random((s, s)) < dens[i])
    return A


def simulate(G, T=T, record_every=10):
    """Run a batch of genomes. Returns list of snapshots (t, A) every record_every steps."""
    G = np.atleast_2d(G)
    mu, sigma, b2, b3, _, _ = phys(G)
    Kf = kernels_fft(b2, b3)
    A = init_state(G)
    mu, sigma = mu[:, None, None], sigma[:, None, None]
    snaps = [(0, A.copy())]
    for t in range(1, T + 1):
        U = np.fft.irfft2(np.fft.rfft2(A) * Kf, s=(N, N))
        A = np.clip(A + DT * (2 * np.exp(-((U - mu) ** 2) / (2 * sigma ** 2)) - 1), 0, 1)
        if t % record_every == 0:
            snaps.append((t, A.copy()))
    return snaps


def _com(A):
    """Circular centre of mass on the torus, per batch item: (B,2) in cells."""
    th = 2 * np.pi * np.arange(N) / N
    m = A.sum(axis=(1, 2)) + 1e-12
    py, px = A.sum(2), A.sum(1)
    ang = []
    for p in (py, px):
        c = (p * np.cos(th)).sum(1) / m
        s = (p * np.sin(th)).sum(1) / m
        ang.append(np.arctan2(s, c) * N / (2 * np.pi))
    return np.stack(ang, 1)


def _components(mask):
    from scipy import ndimage
    # torus-aware labelling: label on a 2x2 tiled image, count labels touching the central tile is
    # overkill; approximate by plain labelling then merging wrap-around edges.
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0
    parent = list(range(n + 1))

    def f(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in list(zip(lab[0], lab[-1])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b:
            parent[f(a)] = f(b)
    return len({f(i) for i in range(1, n + 1)})


def describe(snaps):
    """RENAT-own descriptors from the trajectory. Returns dict of arrays (B,).
    viable: alive and not saturated at t=T/2 and t=T, and mass at T within x/÷3 of mass at T/2.
    occ: occupied fraction (A>0.1) at T. speed: |COM displacement| over last 50 steps / 50 (cells/step).
    cv: coefficient of variation of mass over the last 100 steps. ncomp: connected components at T.
    """
    ts = [t for t, _ in snaps]
    A = np.stack([a for _, a in snaps])  # (S,B,N,N)
    mass = A.mean(axis=(2, 3))  # (S,B)
    occ_t = (A > 0.1).mean(axis=(2, 3))
    iT, iH = len(ts) - 1, ts.index(T // 2) if T // 2 in ts else len(ts) // 2
    i50 = ts.index(ts[-1] - 50)
    alive = (mass[iT] > 1e-3) & (mass[iH] > 1e-3)
    notsat = (occ_t[iT] < 0.6) & (occ_t[iH] < 0.6)
    ratio = (mass[iT] + 1e-12) / (mass[iH] + 1e-12)
    viable = alive & notsat & (ratio < 3) & (ratio > 1 / 3)
    d = _com(A[iT]) - _com(A[i50])
    d = (d + N / 2) % N - N / 2
    speed = np.sqrt((d ** 2).sum(1)) / 50
    last = mass[-11:]
    cv = last.std(0) / (last.mean(0) + 1e-12)
    ncomp = np.array([_components(a > 0.1) for a in A[iT]])
    return dict(viable=viable, occ=occ_t[iT], speed=speed, cv=cv, ncomp=ncomp, mass=mass[iT])


# Behaviour cells: 4 descriptors x 5 bins = 625 cells (fixed edges, set from the disclosed pilot, seed 999).
EDGES = dict(
    occ=[0.02, 0.08, 0.2, 0.35],
    speed=[0.01, 0.05, 0.2, 0.5],
    cv=[0.002, 0.01, 0.05, 0.15],
    ncomp=[1.5, 4.5, 16.5, 64.5],
)


def cells(desc, scale=1.0):
    """Cell id per item (tuple) or None if not viable. scale!=1 is the robustness re-binning."""
    keys = list(EDGES)
    out = []
    for i in range(len(desc["viable"])):
        if not desc["viable"][i]:
            out.append(None)
            continue
        c = []
        for k in keys:
            e = np.array(EDGES[k])
            if scale != 1.0:  # alternative binning: 3 or 8 bins over the same span
                lo, hi = e[0], e[-1]
                nb = int(scale)
                e = np.geomspace(lo, hi, nb - 1)
            c.append(int(np.searchsorted(e, desc[k][i])))
        out.append(tuple(c))
    return out
