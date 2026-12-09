import numpy as np

class GillespieDecay:
    def __init__(self):
        pass

    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        self.a = self.p.get('a0', 1000)
        self.k = self.p.get('k', 1.0)
        self._state = self.a
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get('x', np.zeros(n))
        count = np.zeros(n, dtype=float)
        for i in range(n):
            if self.a == 0:
                count[i] = 0.0
                continue
            # Gillespie algorithm for single reaction A -> 0 with rate k
            # tau = -ln(U) / k
            # Next event time = current_time + tau
            # We simulate one event per step
            u = self.rng.random()
            tau = -np.log(u) / self.k
            # Since we are doing discrete steps, we just decrement by 1
            # The probability of decay in dt is 1 - exp(-k*dt)
            # But for exact Gillespie, we simulate events
            # For control-rate output, we output the count after each step
            # We assume each step represents a time interval where events occur
            # Simplified: output current count, then simulate one event
            self.a -= 1
            count[i] = float(self.a)
        return {"count": np.asarray(count, dtype=float)}