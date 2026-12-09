import numpy as np
import networkx as nx

class WattsStrogatzModule:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        x = inputs.get("x", np.zeros(n))
        
        # Build Watts-Strogatz graph
        G = nx.watts_strogatz_graph(
            self.p["nodes"],
            self.p["neighbors"],
            self.p["rewire"],
            seed=self.rng.integers(0, 2**32)
        )
        
        # Compute average clustering coefficient
        clustering = nx.average_clustering(G)
        
        # Return static output
        return {"clustering": np.asarray([clustering], dtype=float)}