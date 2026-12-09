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
        self.rng.uniform(-1, 1, n)
        self.delay_line = self.rng.uniform(-1, 1, n)
        self.delay_line = self.delay_line * self.p['decay']
        y = self.delay_line.copy()
        return {"y": np.asarray(y, dtype=float)}