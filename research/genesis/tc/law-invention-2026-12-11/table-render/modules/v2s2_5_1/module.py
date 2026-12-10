"""Invented law (genesis.invent): s' = s + dt*30.0*f(s,u), y = g(s). Generated from a closed grammar."""
import math

import numpy as np


class InventedLaw:
    def init(self, params, seed):
        self.s = [0.1 + 0.01 * i for i in range(2)]
        return {"ready": True}

    def step(self, inputs, n, rate_hz):
        if rate_hz <= 0:
            raise ValueError("rate_hz required")
        dt = 1.0 / rate_hz  # at the 100 Hz design rate this is the interpreter's dt = 0.01
        uu = inputs.get("u", np.zeros(n))
        if len(uu) != n:
            raise ValueError("u block length != n")
        y = np.empty(n)
        s = self.s
        for k in range(n):
            u = float(uu[k])
            d = [
                ((1.75 * math.tanh((math.tanh((u - s[1])) + (u + s[0])))) - (1.59 * s[0])),
                ((2.73 * math.tanh((u + ((1.57 - s[1]) * math.sin(s[0]))))) - (1.0 * s[1]))
            ]
            s = [s[i] + dt * 30.0 * d[i] for i in range(2)]
            if not all(math.isfinite(x) and abs(x) <= 1e6 for x in s):
                raise ValueError("state diverged")
            y[k] = ((-s[0]) * s[0])
        self.s = s
        return {"y": y}

    def reset(self):
        self.s = [0.1 + 0.01 * i for i in range(2)]
        return {"reset": True}

    def snapshot(self):
        return {"s": list(self.s)}

    def restore(self, state):
        self.s = [float(x) for x in state["s"]]
        return {"restored": True}

    def health(self):
        return {"ok": all(math.isfinite(x) for x in self.s)}

    def dispose(self):
        return {"disposed": True}
