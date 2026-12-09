import numpy as np

class LorenzTrajectory:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        sigma = self.p.get('sigma', 10.0)
        rho = self.p.get('rho', 28.0)
        beta = self.p.get('beta', 8.0 / 3.0)
        dt = self.p.get('dt', 0.01)
        steps = self.p.get('steps', 5000)
        x0 = self.p.get('x0', 1.0)
        y0 = self.p.get('y0', 1.0)
        z0 = self.p.get('z0', 1.0)

        x = np.zeros(steps)
        y = np.zeros(steps)
        z = np.zeros(steps)

        x[0] = x0
        y[0] = y0
        z[0] = z0

        for i in range(steps - 1):
            dx = rho * (y[i] - x[i])
            dy = x[i] * (z[i] - y[i])
            dz = beta * (x[i] - x[i] * z[i])

            k1x = dx
            k1y = dy
            k1z = dz

            k2x = rho * (y[i] + 0.5 * dt * k1y - x[i])
            k2y = x[i] * (z[i] + 0.5 * dt * k1z - y[i])
            k2z = beta * (x[i] + 0.5 * dt * k1x - x[i] * z[i])

            k3x = rho * (y[i] + 0.5 * dt * k2y - x[i])
            k3y = x[i] * (z[i] + 0.5 * dt * k2z - y[i])
            k3z = beta * (x[i] + 0.5 * dt * k2x - x[i] * z[i])

            k4x = rho * (y[i] + dt * k3y - x[i])
            k4y = x[i] * (z[i] + dt * k3z - y[i])
            k4z = beta * (x[i] + dt * k3x - x[i] * z[i])

            x[i + 1] = x[i] + dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6
            y[i + 1] = y[i] + dt * (k1y + 2 * k2y + 2 * k3y + k4y) / 6
            z[i + 1] = z[i] + dt * (k1z + 2 * k2z + 2 * k3z + k4z) / 6

        return {'points': np.column_stack((x, y, z))}