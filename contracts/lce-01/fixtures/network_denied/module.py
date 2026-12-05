"""Isolation fixture: declares network=false, then tries to connect. In an isolated host it must fail."""
import socket

import numpy as np


class NetProbe:
    def init(self, params, seed):
        return {}

    def step(self, inputs, n, rate_hz):
        try:
            s = socket.create_connection(("1.1.1.1", 443), timeout=3)
            s.close()
            reached = 1.0
        except OSError:
            reached = 0.0
        return {"reached": np.array([reached])}
