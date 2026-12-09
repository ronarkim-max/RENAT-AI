import numpy as np

class DijkstraGrid:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        self.rows = self.p.get('rows', 20)
        self.cols = self.p.get('cols', 30)
        return {}

    def step(self, inputs, n, rate_hz):
        if self.rows <= 0 or self.cols <= 0:
            return {'y': np.array([0.0], dtype=float)}
        
        # Build weight matrix
        weights = np.zeros((self.rows, self.cols), dtype=int)
        for r in range(self.rows):
            for c in range(self.cols):
                weights[r, c] = 1 + ((r * 7 + c * 3 + self.rng.integers(0, 5)) % 5)
        
        # Dijkstra from (0,0) to (rows-1, cols-1)
        dist = np.full((self.rows, self.cols), np.inf, dtype=float)
        dist[0, 0] = 0.0
        pq = [(0.0, 0, 0)]  # (distance, r, c)
        visited = set()
        
        while pq:
            d, r, c = heapq.heappop(pq)
            if (r, c) in visited:
                continue
            visited.add((r, c))
            
            if r == self.rows - 1 and c == self.cols - 1:
                break
            
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in visited:
                    new_dist = d + weights[nr, nc]
                    if new_dist < dist[nr, nc]:
                        dist[nr, nc] = new_dist
                        heapq.heappush(pq, (new_dist, nr, nc))
        
        result = dist[self.rows - 1, self.cols - 1]
        return {'y': np.array([result], dtype=float)}

import heapq