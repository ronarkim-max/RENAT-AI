import numpy as np

class ECA:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get("x", np.zeros(n))
        width = self.p.get("width", 201)
        rule = self.p.get("rule", 30)
        steps = self.p.get("steps", 100)
        
        # Initialize row: zeros with single 1 in middle
        row = np.zeros(width, dtype=int)
        mid = width // 2
        row[mid] = 1
        
        history = []
        for _ in range(steps):
            # Compute next generation
            next_row = np.zeros(width, dtype=int)
            for i in range(width):
                left = row[i-1] if i > 0 else 0
                center = row[i]
                right = row[i+1] if i < width-1 else 0
                pattern = (left << 2) | (center << 1) | right
                next_row[i] = rule & pattern
            row = next_row
            history.append(row[mid])
        
        return {"center": np.array(history, dtype=float)}