"""Re-run every failed A*+DWA test episode and record where and how the robot stopped.

Output: results/failure_diagnosis.csv with, per failed map,
  stop_x, stop_y            final position [m]
  stop_gap                  footprint-to-obstacle gap at the final pose [m]
  max_forward_v             highest admissible forward speed when starting from rest at the final
                            pose (same sampling, horizon and safety margin as the DWA) [m/s];
                            -1 if no sampled velocity is admissible
  local_goal_angle_deg      angle between the heading and the local goal at the final pose
Episodes are deterministic, so the re-run reproduces the result in episodes.csv exactly.

Usage: python tools/diagnose_failures.py [METHOD]   (default A*+DWA)
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.episode import run_episode  # noqa: E402
from sim.experiment import load_tuned, make_cfg, write_csv  # noqa: E402
from sim.planners import DWA, path_arclen, point_ahead  # noqa: E402
from sim.world import BarnMaps, rect_circle_gap  # noqa: E402


def main(method="A*+DWA"):
    with open(ROOT / "results" / "episodes.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == method and r["success"] == "0"]
    maps = BarnMaps()
    cfg = make_cfg(load_tuned().get(method, {}))
    rb = cfg.robot
    dwa = DWA(cfg.dwa, rb, maps.r)
    out = []
    for r in rows:
        mp = int(r["map"])
        ep = run_episode(maps, mp, method, cfg, record=True)
        assert ep["status"] == r["status"], f"map {mp}: re-run differs from episodes.csv"
        x, y, th = ep["traj"][-1]
        c = maps.centers[mp]
        gap = float(rect_circle_gap(x, y, th, c[:, 0], c[:, 1], rb.length / 2, rb.width / 2, maps.r).min())
        vs, ws = dwa.window(0.0, 0.0, cfg.sim.dt, rb.v_max)
        ok = dwa.clearance(*dwa.rollout(x, y, th, vs, ws), c) > cfg.dwa.safety
        fwd = float(vs[ok].max()) if ok.any() else -1.0
        ang = float("nan")
        if ep["path"] is not None:
            p = ep["path"]
            k = int(np.argmin(((p - [x, y]) ** 2).sum(1)))
            lg = point_ahead(p, path_arclen(p), k, cfg.dwa.lookahead)
            a = math.atan2(lg[1] - y, lg[0] - x) - th
            ang = math.degrees(math.atan2(math.sin(a), math.cos(a)))
        out.append({"method": method, "map": mp, "status": r["status"], "stop_x": round(float(x), 3),
                    "stop_y": round(float(y), 3), "stop_gap": round(gap, 4), "max_forward_v": round(fwd, 4),
                    "local_goal_angle_deg": round(ang, 1)})
    write_csv(out, ROOT / "results" / "failure_diagnosis.csv")
    print(f"{len(out)} failures of {method} -> results/failure_diagnosis.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
