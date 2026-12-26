"""BARN map loading, footprint collision checking and a 2D LiDAR model."""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "barn_maps.npz"


class BarnMaps:
    def __init__(self, path=DATA):
        d = np.load(path)
        self.n = 300
        self.centers = [d[f"centers_{i}"] for i in range(self.n)]
        self.ref_len = d["ref_len"]
        self.r = float(d["cyl_radius"])
        self.start = d["start"].astype(float)
        self.goal = d["goal"].astype(float)


def rect_circle_gap(x, y, th, cx, cy, half_l, half_w, r):
    """Signed-ish gap between an oriented rectangle and circles (<= 0 means overlap).

    x, y, th: robot pose, any broadcastable shape.  cx, cy: circle centres.
    Returns the Euclidean distance from the rectangle to each circle boundary
    (0 when the circle centre lies inside the rectangle, minus r).
    """
    dx = cx - x
    dy = cy - y
    c = np.cos(th)
    s = np.sin(th)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    qx = np.maximum(np.abs(lx) - half_l, 0.0)
    qy = np.maximum(np.abs(ly) - half_w, 0.0)
    return np.sqrt(qx * qx + qy * qy) - r


class Lidar:
    """Ideal 2D range sensor: reports which cylinders are hit by at least one beam."""

    def __init__(self, cfg):
        a = np.deg2rad(cfg.fov_deg)
        self.rel = np.linspace(-a / 2, a / 2, cfg.beams)
        self.range = cfg.range

    def visible(self, x, y, th, centers, r):
        ang = th + self.rel
        d = np.stack([np.cos(ang), np.sin(ang)], 1)           # (B, 2)
        p = centers - np.array([x, y])                         # (N, 2)
        near = np.einsum("ij,ij->i", p, p) <= (self.range + r) ** 2
        idx = np.nonzero(near)[0]
        if idx.size == 0:
            return idx
        p = p[idx]
        t = d @ p.T                                            # (B, N) projection
        perp2 = np.einsum("ij,ij->i", p, p)[None, :] - t * t
        hit = (t > 0) & (perp2 <= r * r)
        dist = np.where(hit, t - np.sqrt(np.maximum(r * r - perp2, 0.0)), np.inf)
        first = np.argmin(dist, 1)
        ok = np.isfinite(dist[np.arange(len(first)), first]) & (
            dist[np.arange(len(first)), first] <= self.range)
        return np.unique(idx[first[ok]])
