"""Local sensory evidence for editable rhythmic works at the study's 24 fps.

Analysis only. No score, cut points, files, history, project or model enter here.
A matched event is not permission to edit, a quality rating or a training label.
SciPy is an optional offline tool, not a Table or core Genesis dependency.
"""
import numpy as np

from .artwork import RADIUS, Trace


def _peaks(values, dynamic_range):
    from scipy.signal import find_peaks

    if dynamic_range <= 1e-7:
        return np.empty(0, dtype=int)
    # A single accent often spans two frames. Do not count its shoulders twice.
    return find_peaks(values, distance=3, height=.14*dynamic_range,
                      prominence=.1*dynamic_range)[0]


def _onsets(level):
    return _peaks(np.diff(level, prepend=level[0]), np.ptp(level))


def _support(hits, radius=3):
    """How many of the nearby sounds have an image event at this very lag?"""
    prefix = np.cumsum(np.pad(hits, ((1, 0), (0, 0))), axis=0)
    i = np.arange(len(hits))
    return prefix[np.minimum(len(hits), i+radius+1)] - prefix[np.maximum(0, i-radius)]


def _pair(sounds, pictures):
    from scipy.optimize import linear_sum_assignment

    # Bound the cost matrix in this offline study. No truncation of longer takes.
    if max(len(sounds), len(pictures)) > 512:
        raise ValueError("split this long take at a creator-approved boundary")
    diffs = pictures[None, :] - sounds[:, None]
    possible = np.abs(diffs) <= RADIUS
    hit = np.zeros((len(sounds), 2*RADIUS + 1), dtype=bool)
    i, j = np.nonzero(possible)
    hit[i, RADIUS+diffs[i, j]] = True
    votes = _support(hit)
    score = np.zeros(diffs.shape, dtype=int)
    score[i, j] = votes[i, RADIUS+diffs[i, j]]
    # Leave a sound unmatched rather than inventing a partner. Equal competing
    # offsets are ambiguous (e.g. one whole period apart), even at high energy.
    allowed = score >= 3
    viable = np.where(allowed, score, 0)
    ambiguity = (viable == viable.max(axis=1)[:, None]).sum(axis=1) > 1
    viable[ambiguity] = 0
    rows, cols = linear_sum_assignment(viable, maximize=True)
    pairs = [(int(sounds[a]), int(pictures[b]), int(viable[a, b]))
             for a, b in zip(rows, cols) if viable[a, b] and viable[a, b] == viable[a].max()]
    # Tied winners in a periodic passage must not be resolved by the order
    # chosen by the assignment implementation.
    return pairs


def propose(trace: Trace, target: int | None, *, cue="expand"):
    """Return only sensory event correspondences and local *suggestions*.

    target = desired picture frame minus sound frame. None leaves the timing open.
    For colour use read_study(with_colour=True), which measures the same checked pixels.
    """
    if target is not None and (type(target) is not int or abs(target) > RADIUS):
        raise ValueError("unsupported intent")
    if cue == "colour":
        level = trace.red_blue
        if level is None:
            raise ValueError("one measured colour value required for every frame")
    else:
        choices = {"expand": (0, 1), "contract": (0, -1), "brighten": (1, 1), "darken": (1, -1)}
        if cue not in choices:
            raise ValueError("unknown visual intent")
        index, sign = choices[cue]
        level = trace.visual[:, index] * sign
    sounds = _onsets(trace.audio[:, 0])
    pictures = _onsets(level)
    data = dict(audio_events=len(sounds), image_events=len(pictures), cue=cue,
                target=target, matched=[], proposals=[])
    if target is None:
        return dict(data, reason="open-intent")
    if min(len(sounds), len(pictures)) < 3:
        return dict(data, reason="few-events")
    pairs = _pair(sounds, pictures)
    # A few chance matches in an otherwise unrelated work are not enough.
    if len(pairs) * 2 < max(len(sounds), len(pictures)):
        return dict(data, reason="weak-or-ambiguous")
    data["matched"] = [dict(sound=a, picture=b, support=k) for a, b, k in pairs]
    for a, b, k in pairs:
        delta = target - (b-a)
        if abs(delta) > 1 and 0 <= b + delta < len(level):
            data["proposals"].append(dict(sound=a, picture=b, delta=delta, support=k))
    return dict(data, reason="propose" if data["proposals"] else "keep")
