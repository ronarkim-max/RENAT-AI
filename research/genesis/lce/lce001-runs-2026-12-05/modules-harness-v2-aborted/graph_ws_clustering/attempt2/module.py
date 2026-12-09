import numpy as np
import networkx as nx

class WattsStrogatzGraphModule:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        # Build Watts-Strogatz graph
        G = nx.watts_strogatz_graph(
            self.p["nodes"],
            self.p["neighbors"],
            self.p["rewire"],
            seed=self.rng
        )
        
        # Compute average clustering coefficient
        clustering = nx.average_clustering(G)
        
        # Return as static output
        return {"clustering": np.array([clustering], dtype=float)}