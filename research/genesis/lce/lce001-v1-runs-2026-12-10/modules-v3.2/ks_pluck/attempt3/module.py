import numpy as np

class KarplusStrong:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        self.n_delay = int(round(self.p['rate_hz'] / self.p['freq_hz']))
        self.delay_line = np.zeros(self.n_delay, dtype=np.float64)
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get("x", np.zeros(n))
        # Update delay line: shift and inject new input
        self.delay_line = np.roll(self.delay_line, 1)
        self.delay_line[0] = x[0] if len(x) > 0 else 0.0
        
        # Apply two-point averaging filter and decay
        # y[i] = (delay[i-1] + delay[i]) / 2 * decay
        y = (self.delay_line[:-1] + self.delay_line[1:]) / 2 * self.p['decay']
        
        return {"y": np.asarray(y, dtype=float)}