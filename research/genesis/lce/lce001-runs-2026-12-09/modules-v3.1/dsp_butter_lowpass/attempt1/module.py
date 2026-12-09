import numpy as np
import scipy.signal as signal

class LowPassFilter:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        self.sos = None
        self.zi = None
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get("x", np.zeros(n))
        cutoff_hz = self.p.get("cutoff_hz", 5.0)
        order = self.p.get("order", 4)
        
        if self.sos is None:
            self.sos = signal.butter(order, cutoff_hz / (rate_hz / 2), btype='low', output='sos')
        
        if self.zi is None:
            self.zi = signal.sosfilt_zi(self.sos, x)
        
        y = signal.sosfilt(self.sos, x, zi=self.zi)
        self.zi = signal.sosfilt_zi(self.sos, y)
        
        return {"y": np.asarray(y, dtype=float)}

    def reset(self):
        self.sos = None
        self.zi = None
        return {}

    def snapshot(self):
        return {
            "sos": self.sos.tolist() if self.sos is not None else None,
            "zi": self.zi.tolist() if self.zi is not None else None,
            "params": self.p
        }

    def restore(self, state):
        self.p = state.get("params", {})
        self.sos = np.array(state.get("sos", [])) if state.get("sos") is not None else None
        self.zi = np.array(state.get("zi", [])) if state.get("zi") is not None else None
        return {}

    def health(self):
        return {
            "status": "healthy",
            "sos_initialized": self.sos is not None,
            "zi_initialized": self.zi is not None
        }