import numpy as np
import sympy as sp
from sympy import exp, sin, symbols, Series, N

class TaylorExpSin:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get("x", np.zeros(n))
        order = self.p.get("order", 5)
        t = np.arange(n) / rate_hz
        t_sym = symbols('t')
        f = exp(sin(t_sym))
        series = sp.series(f, t_sym, 0, order + 1).removeO()
        poly = sp.Poly(series, t_sym)
        coeffs = poly.all_coeffs()
        y = np.zeros(n)
        for i in range(n):
            val = 0.0
            for j in range(len(coeffs)):
                val += coeffs[j] * (t[i] ** j)
            y[i] = float(val)
        return {"y": np.asarray(y, dtype=float)}