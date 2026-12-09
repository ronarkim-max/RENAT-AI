import numpy as np
from shapely import Polygon, buffer, area, get_coordinates

class BufferAreaModule:
    def init(self, params, seed):
        self.p = dict(params)
        self.rng = np.random.default_rng(seed)
        return {}

    def step(self, inputs, n, rate_hz):
        side = self.p.get("side", 1.0)
        radius = self.p.get("radius", 0.25)
        resolution = self.p.get("resolution", 64)
        
        center = np.array([0.0, 0.0])
        half_side = side / 2.0
        min_x = center[0] - half_side
        max_x = center[0] + half_side
        min_y = center[1] - half_side
        max_y = center[1] + half_side
        
        poly = Polygon([(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)])
        buf_poly = buffer(poly, radius, quad_segs=resolution, cap_style='round', join_style='round')
        area_val = area(buf_poly)
        coords = get_coordinates(buf_poly)
        vertex_count = len(coords) // 2
        
        return {
            "area": np.array([float(area_val)], dtype=float),
            "vertices": np.array([float(vertex_count)], dtype=int)
        }