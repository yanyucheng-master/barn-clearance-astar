"""Run one navigation episode on one BARN map with one method."""
import math
import time

import numpy as np

from .agents import Agent
from .world import Lidar, rect_circle_gap


def nav_score(success, t, ref_len, v_max=2.0):
    """BARN Challenge metric (run.py): 1_success * T_opt / clip(T, 2 T_opt, 8 T_opt)."""
    t_opt = ref_len / v_max
    return float(success) * t_opt / float(np.clip(t, 2 * t_opt, 8 * t_opt))


def run_episode(maps, idx, method, cfg, record=False):
    centers = maps.centers[idx]
    r = maps.r
    rb = cfg.robot
    sc = cfg.sim
    lidar = Lidar(cfg.lidar)
    agent = Agent(method, cfg, r, maps.goal)

    x, y = maps.start
    th = sc.start_yaw
    v = w = 0.0
    t = 0.0
    known_mask = np.zeros(len(centers), bool)
    min_gap = math.inf
    travelled = 0.0
    status = "timeout"
    cpu = 0.0
    steps = 0
    traj = [(x, y, th)] if record else None
    sub = sc.dt / sc.substeps
    n_known_prev = -1

    while t < sc.time_limit - 1e-9:
        known_mask[lidar.visible(x, y, th, centers, r)] = True
        known = centers[known_mask]

        c0 = time.perf_counter()
        v_cmd, w_cmd = agent.act(t, (x, y, th, v, w), known, sc.dt)
        cpu += time.perf_counter() - c0
        steps += 1

        # actuator limits
        v_lo = min(rb.v_reverse, 0.0)
        v = float(np.clip(v_cmd, max(v_lo, v - rb.a_v * sc.dt), min(rb.v_max, v + rb.a_v * sc.dt)))
        w = float(np.clip(w_cmd, max(-rb.w_max, w - rb.a_w * sc.dt), min(rb.w_max, w + rb.a_w * sc.dt)))

        collided = False
        for _ in range(sc.substeps):
            if abs(w) > 1e-9:
                nth = th + w * sub
                nx = x + v / w * (math.sin(nth) - math.sin(th))
                ny = y - v / w * (math.cos(nth) - math.cos(th))
            else:
                nth = th
                nx = x + v * sub * math.cos(th)
                ny = y + v * sub * math.sin(th)
            travelled += math.hypot(nx - x, ny - y)
            x, y, th = nx, ny, nth
            gap = rect_circle_gap(x, y, th, centers[:, 0], centers[:, 1],
                                  rb.length / 2, rb.width / 2, r).min()
            min_gap = min(min_gap, float(gap))
            if gap <= 0.0:
                collided = True
                break
        t += sc.dt
        # exact shortcut: a method without internal timers that is standing still with an
        # unchanged view of the world will repeat the same command until the time limit
        frozen = (v == 0.0 and w == 0.0 and v_cmd == 0.0 and w_cmd == 0.0
                  and known_mask.sum() == n_known_prev and not agent.has_timers)
        n_known_prev = int(known_mask.sum())
        if frozen:
            t = sc.time_limit
            break
        if record:
            traj.append((x, y, th))
        if collided:
            status = "collision"
            break
        if math.hypot(maps.goal[0] - x, maps.goal[1] - y) <= sc.goal_tol:
            status = "success"
            break

    success = status == "success"
    out = {
        "map": idx,
        "method": method,
        "status": status,
        "success": int(success),
        "collision": int(status == "collision"),
        "timeout": int(status == "timeout"),
        "time": round(t, 3),
        "path_len": round(travelled, 4),
        "ref_len": round(float(maps.ref_len[idx]), 4),
        "min_gap": round(min_gap, 4),
        "score": round(nav_score(success, t, maps.ref_len[idx], rb.v_max), 5),
        "cpu_ms_per_step": round(1000 * cpu / max(steps, 1), 3),
        "replans": agent.gp.replans if agent.gp else 0,
        "escapes": agent.escapes,
    }
    if record:
        out["traj"] = np.array(traj)
        out["path"] = agent.gp.path if agent.gp else None
    return out
