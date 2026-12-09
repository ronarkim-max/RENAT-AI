import numpy as np
import networkx as nx

class WattsStrogatzGraphModule:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        nodes = self.p.get("nodes", 100)
        neighbors = self.p.get("neighbors", 6)
        rewire = self.p.get("rewire", 0.1)
        
        # Build Watts-Strogatz graph
        G = nx.watts_strogatz_graph(nodes, neighbors, rewire, seed=self.rng)
        
        # Compute average clustering coefficient
        clustering = nx.average_clustering(G)
        
        return {"clustering": np.asarray([clustering], dtype=float)}