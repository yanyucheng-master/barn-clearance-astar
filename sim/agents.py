"""Navigation methods compared in the study.

Baselines : DWA, APF, A*+PP (pure pursuit), A*+DWA
Proposed  : CA-A* (clearance-aware A*) + adaptive DWA + escape behaviour
Ablations : Ours-noClear, Ours-noAdapt, Ours-noEscape (each removes one component)
            A*+DWA+Clear, A*+DWA+Adapt, A*+DWA+Escape (each adds one component to A*+DWA)
"""
import math

import numpy as np

from .planners import (DWA, GridAStar, apf, closest_index, path_arclen, point_ahead,
                       pure_pursuit, rotate_in_place)
from .world import rect_circle_gap

METHODS = ["DWA", "APF", "A*+PP", "A*+DWA", "Ours", "Ours-noClear", "Ours-noAdapt", "Ours-noEscape",
           "A*+DWA+Clear", "A*+DWA+Adapt", "A*+DWA+Escape"]

# which of the three components each DWA-based method uses: (clearance A*, adaptive DWA, escape)
COMPONENTS = {
    "A*+DWA": (False, False, False),
    "Ours": (True, True, True),
    "Ours-noClear": (False, True, True),
    "Ours-noAdapt": (True, False, True),
    "Ours-noEscape": (True, True, False),
    "A*+DWA+Clear": (True, False, False),
    "A*+DWA+Adapt": (False, True, False),
    "A*+DWA+Escape": (False, False, True),
}


class GlobalPath:
    """Keeps a global path and replans it when new obstacles invalidate it."""

    def __init__(self, cfg, cyl_r, goal, lam):
        self.cfg = cfg
        self.r = cyl_r
        self.goal = np.asarray(goal, float)
        self.astar = GridAStar(cfg.grid, cfg.robot, cyl_r, lam=lam, sigma=cfg.prop.sigma)
        self.path = None
        self.s = None
        self.idx = 0
        self.n_known = -1
        self.virtual = []          # (x, y, r, expiry_time)
        self.replans = 0
        self.failures = 0

    def _invalid(self, known):
        rest = self.path[self.idx:]
        if len(known) == 0:
            return False
        d2 = ((rest[:, None, :] - known[None, :, :]) ** 2).sum(-1).min(1)
        return bool(np.any(d2 < self.astar.inflate ** 2 * 0.98))

    def update(self, pos, known, t, force=False):
        self.virtual = [v for v in self.virtual if v[3] > t]
        need = force or self.path is None
        if not need and len(known) != self.n_known:
            need = self._invalid(known)
        if not need:
            self.idx = closest_index(self.path, pos, self.idx)
            if np.linalg.norm(self.path[self.idx] - pos) > self.cfg.grid.replan_dev:
                need = True
        if need:
            p = self.astar.plan(pos, self.goal, known, [(v[0], v[1], v[2]) for v in self.virtual])
            if p is None and self.virtual:          # virtual obstacles must not make it unsolvable
                self.virtual = []
                p = self.astar.plan(pos, self.goal, known)
            self.replans += 1
            if p is None:
                self.failures += 1
                if self.path is None:                # nothing better: head straight for the goal
                    p = np.array([pos, self.goal])
                else:
                    p = None
            if p is not None:
                self.path = p
                self.s = path_arclen(p)
                self.idx = 0
        self.n_known = len(known)
        self.idx = closest_index(self.path, pos, self.idx)
        return self.path


class Agent:
    def __init__(self, name, cfg, cyl_r, goal):
        self.name = name
        self.cfg = cfg
        self.r = cyl_r
        self.goal = np.asarray(goal, float)
        self.dwa = DWA(cfg.dwa, cfg.robot, cyl_r)
        uses_path = name not in ("DWA", "APF")
        clear, self.adapt, self.escape = COMPONENTS.get(name, (False, False, False))
        self.gp = GlobalPath(cfg, cyl_r, goal, cfg.prop.lam if clear else 0.0) if uses_path else None
        self.hist = []             # (t, x, y) for stuck detection
        self.reverse_until = -1.0
        self.escapes = 0
        self.has_timers = self.escape   # stuck detection and virtual obstacles depend on time
        self.in_rotation = False        # state of the rotate-first shim

    # ---------------------------------------------------------------- helpers
    def _local_clearance(self, state, known):
        if len(known) == 0:
            return math.inf
        x, y, th = state[:3]
        rb = self.cfg.robot
        return float(rect_circle_gap(x, y, th, known[:, 0], known[:, 1],
                                     rb.length / 2, rb.width / 2, self.r).min())

    def _stuck(self, t, x, y):
        p = self.cfg.prop
        self.hist.append((t, x, y))
        while self.hist and self.hist[0][0] < t - p.stuck_time:
            self.hist.pop(0)
        if t < p.stuck_time or len(self.hist) < 2:
            return False
        t0, x0, y0 = self.hist[0]
        return t - t0 >= p.stuck_time - 1e-6 and math.hypot(x - x0, y - y0) < p.stuck_dist

    def _rear_clear(self, state, known, dt):
        x, y, th = state[:3]
        rb = self.cfg.robot
        if len(known) == 0:
            return True
        d = np.linspace(0, -0.3, 5)
        xs = x + d * math.cos(th)
        ys = y + d * math.sin(th)
        g = rect_circle_gap(xs[:, None], ys[:, None], th, known[:, 0], known[:, 1],
                            rb.length / 2, rb.width / 2, self.r)
        return g.min() > 0.0

    # ---------------------------------------------------------------- main
    def act(self, t, state, known, dt):
        x, y, th, v, w = state
        cfg = self.cfg
        pos = np.array([x, y])

        if self.name == "APF":
            return apf(state, known, self.goal, cfg.apf, cfg.robot, self.r)

        if self.name == "DWA":
            u = self.dwa.control(state, known, dt, self.goal)
            if u is None:
                u = rotate_in_place(state, known, cfg.robot, self.r,
                                    math.atan2(self.goal[1] - y, self.goal[0] - x), dt)
            return u

        # path-based methods
        if t < self.reverse_until:
            return cfg.robot.v_reverse, 0.0

        stuck = self.escape and self._stuck(t, x, y)
        if stuck:
            # escape: virtual obstacle at the current local goal, back off, replan
            self.escapes += 1
            gp = self.gp
            if gp.path is not None:
                lg = point_ahead(gp.path, gp.s, gp.idx, cfg.dwa.lookahead)
                gp.virtual.append((lg[0], lg[1], cfg.prop.virtual_r, t + cfg.prop.virtual_ttl))
            self.hist.clear()
            gp.update(pos, known, t, force=True)
            if self._rear_clear(state, known, dt):
                self.reverse_until = t + cfg.prop.reverse_time
                return cfg.robot.v_reverse, 0.0

        path = self.gp.update(pos, known, t)
        gp = self.gp

        if self.name == "A*+PP":
            return pure_pursuit(state, path, gp.s, gp.idx, cfg.pp, cfg.robot)

        local_goal = point_ahead(path, gp.s, gp.idx, cfg.dwa.lookahead)

        # rotate-first shim: turn in place towards the path heading when it is far off
        d = cfg.dwa
        hp = point_ahead(path, gp.s, gp.idx, d.shim_sample)
        err = math.atan2(hp[1] - y, hp[0] - x) - th
        err = abs(math.atan2(math.sin(err), math.cos(err)))
        if err > d.shim_on or (self.in_rotation and err > d.shim_off):
            u = rotate_in_place(state, known, cfg.robot, self.r,
                                math.atan2(hp[1] - y, hp[0] - x), dt, w_limit=d.shim_w)
            if u[1] != 0.0:
                self.in_rotation = True
                return u
        self.in_rotation = False

        lo = gp.idx
        hi = min(len(path), lo + int(3.0 / cfg.grid.res))
        seg = path[lo:hi]

        weights, v_cap = {"head": 0.0}, None
        if self.adapt:
            p = cfg.prop
            c = self._local_clearance(state, known)
            a = min(1.0, max(0.0, (c - p.c_lo) / (p.c_hi - p.c_lo)))
            # narrow (a -> 0): follow the path closely and slowly, trust its clearance
            # open   (a -> 1): standard weights, full speed
            weights = {"head": 0.0, "path": d.w_path * (2.0 - a), "clear": d.w_clear * (0.4 + 0.6 * a)}
            v_cap = p.v_narrow + (cfg.robot.v_max - p.v_narrow) * a

        u = self.dwa.control(state, known, dt, local_goal, seg, weights, v_cap)
        if u is None:
            u = rotate_in_place(state, known, cfg.robot, self.r,
                                math.atan2(local_goal[1] - y, local_goal[0] - x), dt)
        return u
