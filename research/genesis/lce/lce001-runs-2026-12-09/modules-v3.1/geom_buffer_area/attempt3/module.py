import numpy as np
import shapely

class BufferAreaModule:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get("x", np.zeros(n))
        return {"area": np.asarray([x[0]], dtype=float), "vertices": np.asarray([len(x)], dtype=int)}