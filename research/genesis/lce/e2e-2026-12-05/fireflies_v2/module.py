"""Kuramoto swarm: N phase oscillators ("fireflies") with spread natural frequencies and global
coupling K. dθ_i/dt = ω_i + (K/N) Σ_j sin(θ_j − θ_i) + drive(t)·sin(−θ_i).
Outputs the mean flash brightness, the order parameter r ∈ [0, 1] (1 = fully synchronised) and
(v0.2) the fraction of fireflies lit above `threshold` — a countable "how many flash now" signal.
Authored for the LCE-01 end-to-end test by the development planner (external model), not by a
RENAT AI model; see the proposal's origin field."""
import numpy as np


class Swarm:
    def init(self, params, seed):
        self.p = dict(params)
        rng = np.random.default_rng(seed)
        n = int(self.p["count"])
        self.omega = 2 * np.pi * (self.p["base_hz"] + self.p["spread_hz"] * rng.standard_normal(n))
        self.theta0 = rng.uniform(0, 2 * np.pi, n)
        self.theta = self.theta0.copy()
        return {"ready": True}

    def step(self, inputs, n, rate_hz):
        if rate_hz <= 0:
            raise ValueError("rate_hz required")
        dt = 1.0 / rate_hz
        drive = np.asarray(inputs.get("drive", np.zeros(n)), dtype=float)
        if len(drive) != n:
            raise ValueError("drive block length != n")
        k, sharp = self.p["coupling"], self.p["sharpness"]
        flash, order, lit = np.empty(n), np.empty(n), np.empty(n)
        thr = self.p["threshold"]
        th = self.theta
        for i in range(n):
            z = np.exp(1j * th).mean()
            r, psi = np.abs(z), np.angle(z)
            th = th + dt * (self.omega + k * r * np.sin(psi - th) - drive[i] * np.sin(th))
            b = ((1 + np.cos(th)) / 2) ** sharp
            flash[i] = b.mean()
            lit[i] = np.mean(b > thr)
            order[i] = r
        self.theta = np.mod(th, 2 * np.pi)
        return {"flash": flash, "order": order, "lit": lit}

    def snapshot(self):
        return {"theta": self.theta.tolist()}

    def restore(self, state):
        th = np.asarray(state["theta"], dtype=float)
        if th.shape != self.theta.shape:
            raise ValueError("state belongs to a swarm of another size")
        self.theta = th
        return {"restored": True}

    def reset(self):
        self.theta = self.theta0.copy()
        return {"reset": True}

    def health(self):
        return {"ok": bool(np.all(np.isfinite(self.theta)))}
