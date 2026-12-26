"""Global planner (grid A*) and local planners (DWA, pure pursuit, artificial potential field)."""
import heapq
import math

import numpy as np
from scipy.spatial import cKDTree

from .world import rect_circle_gap

SQRT2 = math.sqrt(2.0)


# --------------------------------------------------------------------------- A*
class GridAStar:
    """8-connected A* on a regular grid built from the currently known obstacles.

    With lam > 0 every step is weighted by 1 + lam * exp(-c / sigma), where c is the
    clearance beyond the inflation radius; lam = 0 gives the standard shortest-path A*.
    The heuristic is the Euclidean distance, which stays admissible because the weight >= 1.
    """

    def __init__(self, gcfg, robot, cyl_r, lam=0.0, sigma=0.15):
        self.g = gcfg
        self.res = gcfg.res
        self.nx = int(round((gcfg.x_max - gcfg.x_min) / self.res))
        self.ny = int(round((gcfg.y_max - gcfg.y_min) / self.res))
        xs = gcfg.x_min + (np.arange(self.nx) + 0.5) * self.res
        ys = gcfg.y_min + (np.arange(self.ny) + 0.5) * self.res
        self.cx, self.cy = np.meshgrid(xs, ys, indexing="ij")          # (nx, ny)
        self.cells = np.stack([self.cx.ravel(), self.cy.ravel()], 1)
        self.inflate = robot.r_in + gcfg.margin + cyl_r                  # centre-distance threshold
        self.lam = lam
        self.sigma = sigma
        nb = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    nb.append((dx, dy, SQRT2 if dx and dy else 1.0))
        self.nb = nb

    def to_cell(self, p):
        i = int((p[0] - self.g.x_min) / self.res)
        j = int((p[1] - self.g.y_min) / self.res)
        return min(max(i, 0), self.nx - 1), min(max(j, 0), self.ny - 1)

    def build(self, known, virtual=()):
        """Return (blocked, weight) arrays of shape (nx*ny,)."""
        if len(known):
            d, _ = cKDTree(known).query(self.cells, k=1)
        else:
            d = np.full(len(self.cells), np.inf)
        blocked = d < self.inflate
        for (vx, vy, vr) in virtual:
            blocked |= (self.cells[:, 0] - vx) ** 2 + (self.cells[:, 1] - vy) ** 2 < vr * vr
        if self.lam > 0:
            c = np.maximum(d - self.inflate, 0.0)
            w = 1.0 + self.lam * np.exp(-c / self.sigma)
        else:
            w = np.ones(len(self.cells))
        return blocked, w

    def plan(self, start, goal, known, virtual=()):
        blocked, w = self.build(known, virtual)
        si, sj = self.to_cell(start)
        gi, gj = self.to_cell(goal)
        nx, ny = self.nx, self.ny
        # the robot may already sit inside the inflated zone: let it leave at a high price
        near_start = (self.cells[:, 0] - start[0]) ** 2 + (self.cells[:, 1] - start[1]) ** 2 < 0.35 ** 2
        w = np.where(blocked & near_start, w * 50.0, w)
        blocked = blocked & ~near_start
        blocked_l = blocked.tolist()
        w_l = w.tolist()
        s = si * ny + sj
        gidx = gi * ny + gj
        if blocked_l[gidx]:
            return None
        res = self.res
        gx, gy = gi, gj
        g_cost = {s: 0.0}
        parent = {s: -1}
        openh = [(math.hypot(si - gx, sj - gy) * res, s)]
        closed = set()
        nb = self.nb
        while openh:
            _, u = heapq.heappop(openh)
            if u in closed:
                continue
            if u == gidx:
                break
            closed.add(u)
            ui, uj = divmod(u, ny)
            gu = g_cost[u]
            wu = w_l[u]
            for dx, dy, step in nb:
                vi, vj = ui + dx, uj + dy
                if vi < 0 or vj < 0 or vi >= nx or vj >= ny:
                    continue
                v = vi * ny + vj
                if blocked_l[v] or v in closed:
                    continue
                if dx and dy and (blocked_l[ui * ny + vj] or blocked_l[vi * ny + uj]):
                    continue  # no corner cutting
                ng = gu + step * res * 0.5 * (wu + w_l[v])
                if ng < g_cost.get(v, math.inf):
                    g_cost[v] = ng
                    parent[v] = u
                    heapq.heappush(openh, (ng + math.hypot(vi - gx, vj - gy) * res, v))
        if gidx not in parent:
            return None
        path = []
        u = gidx
        while u != -1:
            path.append(u)
            u = parent[u]
        path.reverse()
        pts = self.cells[path]
        pts[0] = start
        pts[-1] = goal
        return pts


def path_arclen(path):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def closest_index(path, p, start_idx=0, window=60):
    """Closest path point, searched forward from start_idx (keeps progress monotone)."""
    hi = min(len(path), start_idx + window)
    seg = path[start_idx:hi]
    k = int(np.argmin(np.sum((seg - p) ** 2, 1)))
    return start_idx + k


def point_ahead(path, s, idx, dist):
    target = s[idx] + dist
    k = int(np.searchsorted(s, target))
    return path[min(k, len(path) - 1)]


# --------------------------------------------------------------------------- DWA
class DWA:
    """Dynamic window approach (Fox et al.) with optional global-path terms."""

    def __init__(self, dcfg, robot, cyl_r):
        self.c = dcfg
        self.rb = robot
        self.r = cyl_r
        self.k = int(round(dcfg.horizon / dcfg.pred_dt))
        self.t = (np.arange(1, self.k + 1) * dcfg.pred_dt)[None, :]   # (1, K)

    def rollout(self, x, y, th, vs, ws):
        v = vs[:, None]
        w = ws[:, None]
        t = self.t
        straight = np.abs(w) < 1e-6
        wsafe = np.where(straight, 1.0, w)
        thk = th + w * t
        xk = np.where(straight, x + v * t * np.cos(th), x + v / wsafe * (np.sin(thk) - np.sin(th)))
        yk = np.where(straight, y + v * t * np.sin(th), y - v / wsafe * (np.cos(thk) - np.cos(th)))
        return xk, yk, thk

    def clearance(self, xk, yk, thk, obs):
        """Minimum footprint gap along each trajectory, shape (S,)."""
        if len(obs) == 0:
            return np.full(xk.shape[0], np.inf)
        g = rect_circle_gap(xk[..., None], yk[..., None], thk[..., None],
                            obs[:, 0], obs[:, 1], self.rb.length / 2, self.rb.width / 2, self.r)
        return g.min(axis=(1, 2))

    def window(self, v, w, dt, v_cap):
        rb = self.rb
        v_lo = max(rb.v_min, v - rb.a_v * dt)
        v_hi = min(v_cap, v + rb.a_v * dt)
        if v_hi < v_lo:              # above the (adaptive) cap: brake as hard as allowed
            v_hi = v_lo
        w_lo = max(-rb.w_max, w - rb.a_w * dt)
        w_hi = min(rb.w_max, w + rb.a_w * dt)
        vs = np.linspace(v_lo, v_hi, self.c.nv)
        ws = np.linspace(w_lo, w_hi, self.c.nw)
        V, W = np.meshgrid(vs, ws, indexing="ij")
        return V.ravel(), W.ravel()

    def control(self, state, obs, dt, goal, path=None, weights=None, v_cap=None):
        """Return (v, w) or None if no admissible trajectory exists.

        weights: dict with keys head, goal, path, clear, vel (defaults from the config).
        Without a path only heading, clearance and velocity are used (Fox et al.).
        """
        x, y, th, v, w = state
        c = self.c
        wt = {"head": c.w_head, "goal": c.w_goal, "path": c.w_path, "clear": c.w_clear, "vel": c.w_vel}
        if weights:
            wt.update(weights)
        v_cap = self.rb.v_max if v_cap is None else v_cap
        vs, ws = self.window(v, w, dt, v_cap)
        if len(obs):
            near = np.sum((obs - [x, y]) ** 2, 1) < (self.rb.v_max * c.horizon + 1.0) ** 2
            obs = obs[near]
        xk, yk, thk = self.rollout(x, y, th, vs, ws)
        clr = self.clearance(xk, yk, thk, obs)
        ok = clr > c.safety
        if not np.any(ok):
            return None
        ex, ey, eth = xk[:, -1], yk[:, -1], thk[:, -1]
        # heading: alignment of the end pose with the direction to the (local) goal
        ang = np.arctan2(goal[1] - ey, goal[0] - ex) - eth
        ang = np.abs(np.arctan2(np.sin(ang), np.cos(ang)))
        head = 1.0 - ang / np.pi
        if path is None:
            goalterm = np.zeros_like(head)
            pathterm = np.zeros_like(head)
        else:
            # move_base-style terms: closeness to the local goal and to the global path
            goalterm = -np.hypot(goal[0] - ex, goal[1] - ey)
            seg = path[::2]
            d2 = (ex[:, None] - seg[None, :, 0]) ** 2 + (ey[:, None] - seg[None, :, 1]) ** 2
            pathterm = -np.sqrt(d2.min(1))
        clear = np.minimum(clr, c.clear_cap)
        vel = vs

        def norm(a):
            a = a[ok]
            lo, hi = a.min(), a.max()
            return (a - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(a)

        score = (wt["head"] * norm(head) + wt["goal"] * norm(goalterm) + wt["path"] * norm(pathterm)
                 + wt["clear"] * norm(clear) + wt["vel"] * norm(vel))
        b = int(np.argmax(score))
        idx = np.nonzero(ok)[0][b]
        return float(vs[idx]), float(ws[idx])


def rotate_in_place(state, obs, robot, cyl_r, target_angle, dt, w_limit=None):
    """Turn towards target_angle if the turn itself is collision-free, else (0, 0)."""
    x, y, th, v, w = state
    err = math.atan2(math.sin(target_angle - th), math.cos(target_angle - th))
    wl = robot.w_max if w_limit is None else min(w_limit, robot.w_max)
    wcmd = max(-wl, min(wl, 2.0 * err))
    if len(obs) == 0:
        return 0.0, wcmd
    ths = th + np.linspace(0, wcmd * dt * 2, 5)
    gap = rect_circle_gap(x, y, ths[:, None], obs[:, 0], obs[:, 1],
                          robot.length / 2, robot.width / 2, cyl_r)
    if gap.min() > 0:
        return 0.0, wcmd
    return 0.0, 0.0


# --------------------------------------------------------------------------- pure pursuit
def pure_pursuit(state, path, s, idx, pcfg, robot):
    x, y, th, v, w = state
    tgt = point_ahead(path, s, idx, pcfg.lookahead)
    dx, dy = tgt[0] - x, tgt[1] - y
    alpha = math.atan2(dy, dx) - th
    alpha = math.atan2(math.sin(alpha), math.cos(alpha))
    if abs(alpha) > math.pi / 2:
        return 0.0, math.copysign(robot.w_max, alpha)
    ld = max(math.hypot(dx, dy), 1e-3)
    kappa = 2.0 * math.sin(alpha) / ld
    vcmd = robot.v_max * min(1.0, pcfg.k_curv / max(abs(kappa), 1e-6))
    return vcmd, vcmd * kappa


# --------------------------------------------------------------------------- APF
def apf(state, obs, goal, acfg, robot, cyl_r):
    x, y, th, v, w = state
    g = np.array(goal) - [x, y]
    f = acfg.k_att * g / max(np.linalg.norm(g), 1e-6)
    dmin = np.inf
    if len(obs):
        diff = np.array([x, y]) - obs
        dist = np.linalg.norm(diff, axis=1) - cyl_r - robot.r_in
        dmin = dist.min()
        m = dist < acfg.d0
        if np.any(m):
            d = np.maximum(dist[m], 0.02)
            n = diff[m] / np.linalg.norm(diff[m], axis=1)[:, None]
            mag = acfg.k_rep * (1.0 / d - 1.0 / acfg.d0) / d ** 2
            f = f + np.sum(n * mag[:, None], 0)
    desired = math.atan2(f[1], f[0])
    err = math.atan2(math.sin(desired - th), math.cos(desired - th))
    wcmd = max(-robot.w_max, min(robot.w_max, acfg.k_w * err))
    slow = min(1.0, max(dmin, 0.0) / acfg.d_slow) if np.isfinite(dmin) else 1.0
    vcmd = robot.v_max * max(0.0, math.cos(err)) * slow
    return vcmd, wcmd
