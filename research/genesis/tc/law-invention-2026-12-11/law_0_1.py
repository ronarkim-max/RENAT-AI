"""Invented law 0,1 (genesis.invent): s' = s + dt*scale*f(s,u), y = g(s)."""
import math


class Law:
    def __init__(self):
        self.s = [0.1 + 0.01 * i for i in range(2)]

    def step(self, u, dt=0.01):
        s = self.s
        d = [
            ((math.sin(min(u, s[1])) + (math.sin(s[1]) + -0.07)) - (0.33 * s[0])),
            (s[0] - (1.99 * s[1]))
        ]
        self.s = [s[i] + dt * 3.0 * d[i] for i in range(2)]
        s = self.s
        return (-s[1])
