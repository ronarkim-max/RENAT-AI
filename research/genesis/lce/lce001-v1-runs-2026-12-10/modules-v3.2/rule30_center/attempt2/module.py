import numpy as np

class ECA:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get("x", np.zeros(n))
        return {"center": np.asarray(x, dtype=float)}