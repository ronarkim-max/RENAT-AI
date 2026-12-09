import numpy as np
from pywt import wavedec

class WaveletEnergyModule:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get("x", np.zeros(n))
        wavelet = self.p.get("wavelet", "haar")
        level = self.p.get("level", 3)
        coeffs = wavedec(x, wavelet, level=level, mode='periodization')
        energy = [np.sum(c**2) for c in coeffs]
        return {"energy": np.asarray(energy, dtype=float)}