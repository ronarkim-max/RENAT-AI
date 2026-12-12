"""Original procedural score, independent of the pulse simulator.

The direction of a grating selects a timbre. All four possible soundtracks
have identical frame RMS, pitch, event boundaries and duration. Each foil
changes only the association. No external images, speech, or sound assets.
"""
import numpy as np

from genesis.av_latent import RADIUS

SR = 12000
FPS = 24
SAMPLES = SR // FPS
N = 144


def render(seed, *, variants=1, turns=False, dwell=2, synchronous=False):
    rng = np.random.default_rng(seed)
    lag = int(rng.integers(-7, 8))
    if synchronous:
        lag = 0
    if turns:
        # No fixed direction tells us what we will hear. An interval in
        # orientation space selects each harmonic, including unison (hold).
        if dwell not in (1, 2, 3, 4):
            raise ValueError("unsupported dwell")
        size = N + 2*RADIUS
        offset = int(rng.integers(dwell))
        steps = rng.integers(4, size=size // dwell + 4)
        directions = np.repeat(steps[1:], dwell)[offset:offset+size]
        changes = np.repeat(np.diff(steps) % 4, dwell)[offset:offset+size]
        v = directions[RADIUS:RADIUS + N]
        a = changes[RADIUS-lag:RADIUS-lag+N]
    else:
        choices = []
        while len(choices) < N + 2 * RADIUS:
            choice = int(rng.integers(4))
            if not choices or choice != choices[-1]:
                choices.extend([choice] * int(rng.integers(3, 11)))
        sequence = np.asarray(choices)
        v = sequence[RADIUS:RADIUS + N]
        a = sequence[RADIUS-lag:RADIUS-lag+N]
    # Integer grating cycles keep spatial mean and variance constant.
    q = int(rng.integers(2, 6))
    y, x = np.indices((24, 24))
    fields = np.stack([x, x+y, y, x-y])
    phase = rng.uniform(-np.pi, np.pi) + rng.uniform(-.35, .35)*np.arange(N)
    f = .5 + .45*np.cos(fields[v]*(2*np.pi*q/24) + phase[:, None, None])
    tones = tone_bank(int(rng.integers(8, 14)) * FPS)
    pcm = [tones[(a+i) % 4].ravel() for i in range(variants)]
    return f.astype(np.float32), pcm, lag


def tone_bank(pitch):
    # Common fundamental plus a different upper partial. Short tapers at
    # both ends of each packet suppress discontinuities. Equalise power.
    t = np.arange(SAMPLES) / SR
    h = np.array([2, 4, 7, 11])[:, None]
    tones = (.55*np.sin(2*np.pi*pitch*t) + np.sin(2*np.pi*h*pitch*t))
    ramp = np.sin(np.linspace(0, np.pi/2, 12))**2
    tones[:, :12] *= ramp
    tones[:, -12:] *= ramp[::-1]
    tones *= .20 / np.sqrt((tones**2).mean(1, keepdims=True))
    return tones


def visual_features(frames):
    """Three directional gradient energies. No sound is needed."""
    f = np.asarray(frames, dtype=float)
    if f.ndim != 3 or not len(f) or min(f.shape[1:]) < 2 or not np.isfinite(f).all():
        raise ValueError("expected grayscale frames")
    return np.column_stack([np.mean(d*d, axis=(1, 2)) for d in (
        np.diff(f, axis=1), np.diff(f, axis=2), f[:, 1:, 1:] - f[:, :-1, :-1])])


def harmonic_features(pcm):
    """Measure only the supplied 12 kHz packets, one row per frame."""
    sound = np.asarray(pcm, dtype=float)
    if (sound.ndim != 1 or not len(sound) or len(sound) % SAMPLES
            or not np.isfinite(sound).all()):
        raise ValueError("expected complete mono packets")
    windows = sound.reshape(-1, SAMPLES) * np.hanning(SAMPLES)
    power = np.abs(np.fft.rfft(windows, axis=1))**2
    # Locate the lower partial from the waveform, never from renderer metadata.
    base = 8 + np.argmax(power[:, 8:14], axis=1)
    bins = base[:, None, None]*np.array([2, 4, 7, 11])[None, :, None] + np.arange(-1, 2)
    bands = power[np.arange(len(power))[:, None, None], bins].sum(axis=2)
    return bands / np.maximum(bands.sum(axis=1, keepdims=True), 1e-10)


def features(frames, pcm):
    """Three directional gradient energies and four harmonic energy fractions."""
    visual = visual_features(frames)
    if np.size(pcm) != len(visual) * SAMPLES:
        raise ValueError("expected paired grayscale and mono 24 fps/12 kHz streams")
    return visual, harmonic_features(pcm)


def example(seed, *, turns=False, dwell=2):
    f, pcm, lag = render(seed, turns=turns, dwell=dwell)
    return *features(f, pcm[0]), lag + RADIUS
