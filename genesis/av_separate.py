"""Development-only two-panel source separation from pixels and a mono waveform.

The learned temporal representation is compared against every mixture frequency
using a shared correlation. The second output gives a local activity prior.
No parameter or side-channel from the scene generator is needed for inference.
"""
import numpy as np

from .av_latent import _tower_grad
from .nn import TinyNet

ARCH = "genesis-av-ordered-mask/0.1"
SIZE = 1024
HOP = SIZE // 2
WINDOW = np.sqrt(np.hanning(SIZE+1)[:-1])
OFFSETS = (-2, -1, 0, 1, 2, 3, 5, 8, 12)
SCALE = 12.


def stft(mono):
    x = np.asarray(mono, dtype=float)
    if x.ndim != 1 or len(x) < SIZE or not np.isfinite(x).all():
        raise ValueError("expected finite mono audio of at least one window")
    padded = np.pad(x, (HOP, HOP + (-len(x)) % HOP))
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE)[::HOP]
    return np.fft.rfft(frames*WINDOW, axis=-1)


def istft(spectra, length):
    if spectra.shape != ((length + HOP - 1)//HOP + 1, HOP+1):
        raise ValueError("mismatched spectra")
    blocks = np.fft.irfft(spectra, n=SIZE, axis=-1)*WINDOW
    # Half hop and square root periodic Hann give unity for each adjacent pair.
    return (blocks[:-1, HOP:] + blocks[1:, :HOP]).reshape(-1)[:length]


def _standard(x):
    return (x-x.mean(1, keepdims=True))/np.maximum(x.std(1, keepdims=True), 1e-7)


def visual(panels, length, *, sr=22050, fps=24):
    """Motion, brightness and lower quarter brightness. No object labels."""
    f = np.asarray(panels)
    if (f.ndim != 4 or f.shape[0] != 2 or f.shape[1] < 4 or min(f.shape[2:]) < 4
            or not isinstance(fps, int) or not isinstance(sr, int) or sr < fps*4 or fps < 1
            or abs(len(f[0])*sr - length*fps) >= sr):
        raise ValueError("expected two synchronized grayscale panels")
    level = f.mean((2, 3), dtype=float)
    lower = f[:, :, -(f.shape[2]//4):].mean((2, 3), dtype=float)
    delta = np.subtract(f[:, 1:], f[:, :-1], dtype=np.float32)
    motion = np.zeros_like(level)
    motion[:, 1:] = np.abs(delta, out=delta).mean((2, 3))
    if not np.isfinite(level).all() or not np.isfinite(motion).all():
        raise ValueError("non-finite pixels")
    features = _standard(np.stack([level, motion, lower], axis=-1))
    time = np.arange((length+HOP-1)//HOP+1)*(HOP*fps/sr)
    where = np.clip(time[:, None]-OFFSETS, 0, f.shape[1]-1)
    left = where.astype(int)
    right = np.minimum(left+1, f.shape[1]-1)
    a = (where-left)[None, :, :, None]
    return (features[:, left]*(1-a) + features[:, right]*a).reshape(2, len(time), -1)


def unit(x, axis):
    c = x - x.mean(axis, keepdims=True)
    norm = np.sqrt((c*c).sum(axis, keepdims=True)+1e-12)
    return c/norm, norm


def sound(spectra):
    """One normalized temporal envelope per STFT bin."""
    return unit(np.sqrt(np.abs(spectra)), -2)[0]


def sigmoid(z):
    return .5 + .5*np.tanh(.5*z)


def reconstruct(mix, spectra, mask):
    if (mask.shape != spectra.shape or not np.isfinite(mask).all()
            or mask.min() < 0 or mask.max() > 1):
        raise ValueError("invalid real-valued mask")
    first = istft(spectra*mask, len(mix))
    return np.stack([first, mix-first])


class Separator:
    def __init__(self, seed=0):
        self.visual = TinyNet(0, 2, hidden=16, seed=seed, dim=3*len(OFFSETS))

    def forward(self, x, envelopes, target=None):
        """B x 2 x T x D panel patches and B x T x F mixed envelopes.

        Training target is power per source, B x 2 x T x F, normalized
        per scene. This avoids over-weighting silence and loud works.
        """
        hidden, z = self.visual.forward(x)
        direction, norm = unit(z[..., 0], -1)
        scores = SCALE * (direction @ envelopes)
        logits = (scores[:, 0] - scores[:, 1])[:, None, :] + (
            z[:, 0, :, 1] - z[:, 1, :, 1])[:, :, None]
        mask = sigmoid(logits)
        if target is None:
            return mask
        loss = ((target[:, 0]*np.logaddexp(0, -logits)
                 + target[:, 1]*np.logaddexp(0, logits)).sum()/len(x))
        diff = (mask*target.sum(1)-target[:, 0])/len(x)
        dz = np.empty_like(z)
        dz[:, 0, :, 1] = diff.sum(-1)
        dz[:, 1, :, 1] = -dz[:, 0, :, 1]
        dc = SCALE * diff.sum(1)
        g = np.stack([dc, -dc], axis=1) @ envelopes.swapaxes(1, 2)
        g = (g-direction*(direction*g).sum(-1, keepdims=True))/norm
        dz[..., 0] = g - g.mean(-1, keepdims=True)
        return loss, _tower_grad(self.visual, x, hidden, dz)

    def separate(self, panels, mixture, *, sr=22050, fps=24):
        """Offline ordered estimates. Does not assert a separation is reliable."""
        spec = stft(mixture)
        x = visual(panels, len(mixture), sr=sr, fps=fps)
        mask = self.forward(x[None], sound(spec)[None])[0]
        return reconstruct(mixture, spec, mask)
