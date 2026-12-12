"""Procedural scores for leave-combination-out learning.

Each event has two ordered panels and one short harmonic packet. Its position
in the original 4x4 score is private to the renderer and diagnostic controls.
"""
from functools import lru_cache

import numpy as np

from scripts import av_texture as sensory

SUPPORT = 7
QUERIES = 9
TRAIN = 512
PILOT = 1024
DEV = 2048


@lru_cache(maxsize=2)
def catalogue(family="cycle"):
    """Enumerate distinct tables. Fixing the first row code removes gauge shifts."""
    if family not in ("cycle", "xor"):
        raise ValueError("unknown family")
    order = np.random.default_rng(48017).permutation(4**7)
    digits = (order[:, None] // (4**np.arange(7))) % 4
    row = np.column_stack([np.zeros(len(order), int), digits[:, :3]])
    col = digits[:, 3:]
    if family == "cycle":
        tables = (row[:, :, None] + col[:, None, :]) % 4
    else:
        tables = row[:, :, None] ^ col[:, None, :]
    # Keep both roles relevant. Each complete work contains all sound types.
    good = np.any(row != 0, axis=1) & np.any(col != col[:, :1], axis=1)
    for k in range(4):
        good &= (tables == k).any(axis=(1, 2))
    if family == "xor":
        # Exclude every table also expressible in the training family.
        cyclic = (tables[:, :, :1] + tables[:, :1, :] - tables[:, :1, :1]) % 4
        good &= (cyclic != tables).any(axis=(1, 2))
    unique = tables[good].astype(np.uint8)
    unique.flags.writeable = False
    return unique


def render(index, material="sine", family="cycle"):
    """Known timetable, random observations and no repeated event pair."""
    if not 0 <= index < len(catalogue(family)):
        raise ValueError("outside synthetic catalogue")
    table = catalogue(family)[index]
    rng = np.random.default_rng([81617, index])
    pivot_x, pivot_y = rng.integers(4, size=2)
    coords = np.indices((4, 4)).reshape(2, -1).T
    known = (coords[:, 0] == pivot_x) | (coords[:, 1] == pivot_y)
    pairs = np.vstack([rng.permutation(coords[known]), rng.permutation(coords[~known])])
    y, x = np.indices((24, 24))
    fields = np.stack([x, x+y, y, x-y])
    freq = rng.integers(2, 6, size=(32, 1, 1)) * (2*np.pi/24)
    phase = rng.uniform(-np.pi, np.pi, size=(32, 1, 1))
    level = rng.uniform(.4, .6, size=(32, 1, 1))
    contrast = rng.uniform(.12, .4, size=(32, 1, 1))
    wave = np.cos(fields[pairs.ravel()] * freq + phase)
    if material == "ink":
        wave = np.sign(wave)
    elif material == "stroke":
        wave = np.exp(-8*(1-wave)) * 2 - 1
    elif material != "sine":
        raise ValueError("unknown material")
    noise = rng.normal(0, .025, size=wave.shape)
    frames = np.clip(level + contrast*wave + noise, 0, 1).astype(np.float32)
    # Use one pitch per score; labels are measured from these packets.
    tones = sensory.tone_bank(int(rng.integers(8, 14)) * sensory.FPS)
    sound = tones[table[pairs[:, 0], pairs[:, 1]]].copy()
    sound *= rng.uniform(.5, 1.3, size=(16, 1))
    sound += rng.normal(0, .004, size=sound.shape)
    return frames, sound, pairs


def observe(frames, known, *, four=False):
    """The inference boundary does not accept query audio."""
    if frames.shape != (32, 24, 24) or known.shape != (SUPPORT, sensory.SAMPLES):
        raise ValueError("expected 16 panel pairs and 7 support packets only")
    v = sensory.visual_features(frames).reshape(16, 2, 3)
    if four:
        f = np.asarray(frames, dtype=float)
        opposite = f[:, 1:, :-1] - f[:, :-1, 1:]
        fourth = np.mean(opposite*opposite, axis=(1, 2)).reshape(16, 2, 1)
        v = np.concatenate([v, fourth], axis=-1)
    a = sensory.harmonic_features(known.ravel())
    return v, a


def item(index, material="sine", family="cycle", *, four=False):
    f, a, pairs = render(index, material, family)
    v, heard = observe(f, a[:SUPPORT], four=four)
    wanted = sensory.harmonic_features(a[SUPPORT:].ravel()).argmax(1)
    observed = np.concatenate([heard.argmax(1), wanted])
    if not np.array_equal(observed, catalogue(family)[index][tuple(pairs.T)]):
        raise ValueError("acoustic extraction failed")
    return v, heard, wanted, pairs


def batch(start, count, material="sine", family="cycle", *, four=False):
    if not 1 <= count <= 2048:
        raise ValueError("invalid simulation size")
    return tuple(np.stack(part) for part in zip(*(
        item(i, material, family, four=four) for i in range(start, start+count))))
