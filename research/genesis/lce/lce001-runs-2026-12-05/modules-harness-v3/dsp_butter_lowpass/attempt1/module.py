import numpy as np
import scipy.signal as signal

class LowPassFilter:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        self._sos = None
        self._zi = None
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get("x", np.zeros(n))
        cutoff_hz = self.p.get("cutoff_hz", 5.0)
        order = self.p.get("order", 4)
        
        if self._sos is None:
            self._sos = signal.butter(order, cutoff_hz / (rate_hz / 2), btype='low', output='sos')
        
        if self._zi is None:
            self._zi = signal.sosfilt_zi(self._sos, x)
        
        y = signal.sosfilt(self._sos, x, zi=self._zi)
        self._zi = signal.sosfilt_zi(self._sos, y)
        
        return {"y": np.asarray(y, dtype=float)}

    def reset(self):
        self._sos = None
        self._zi = None
        return {"status": "reset"}

    def snapshot(self):
        return {
            "sos": self._sos.tolist() if self._sos is not None else None,
            "zi": self._zi.tolist() if self._zi is not None else None
        }

    def restore(self, state):
        self._sos = np.array(state["sos"]) if state["sos"] is not None else None
        self._zi = np.array(state["zi"]) if state["zi"] is not None else None
        return {"status": "restored"}

    def health(self):
        return {"status": "healthy"}