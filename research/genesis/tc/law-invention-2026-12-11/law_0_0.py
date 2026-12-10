"""Invented law 0,0 (genesis.invent): s' = s + dt*scale*f(s,u), y = g(s)."""
import math


class Law:
    def __init__(self):
        self.s = [0.1 + 0.01 * i for i in range(2)]

    def step(self, u, dt=0.01):
        s = self.s
        d = [
            (abs((u - abs(-0.41))) - (1.98 * s[0])),
            (s[0] - (1.16 * s[1]))
        ]
        self.s = [s[i] + dt * 1.0 * d[i] for i in range(2)]
        s = self.s
        return math.sin(s[1])
