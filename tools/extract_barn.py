"""Extract the 300 BARN maps into one compact data file.

Source: https://github.com/Daffan/the-barn-challenge (MIT License, Copyright (c) 2022 Zifan Xu)
Pinned commit: bf5a226f6088ec96bf0d2dbee3253a8ea6119b83

Usage:
    git clone https://github.com/Daffan/the-barn-challenge.git
    git -C the-barn-challenge checkout bf5a226f6088ec96bf0d2dbee3253a8ea6119b83
    python tools/extract_barn.py the-barn-challenge data/barn_maps.npz

Output (data/barn_maps.npz):
    centers_<i>     (N_i, 2) float  cylinder centres in the Gazebo world frame [m]
    ref_len         (300,)   float  reference path length, computed exactly as run.py does
    cyl_radius      scalar          cylinder radius [m]
    start, goal     (2,)            start and goal position [m] (from run.py)
"""
import re
import sys
from pathlib import Path

import numpy as np

RADIUS = 0.075  # run.py: path_coord_to_gazebo_coord
INIT_POSITION = (-2.25, 3.0)  # run.py, BARN worlds (index < 300)
GOAL_OFFSET = (0.0, 10.0)  # run.py: GOAL_POSITION, relative to the start

_POSE = re.compile(
    r"<model name='unit_cylinder[^']*'>\s*<static>1</static>\s*<pose frame=''>([-\d. e+]+)</pose>"
)


def path_coord_to_gazebo_coord(x, y):
    # copied from run.py of the-barn-challenge
    r_shift = -RADIUS - (30 * RADIUS * 2)
    c_shift = RADIUS + 5
    return x * (RADIUS * 2) + r_shift, y * (RADIUS * 2) + c_shift


def reference_length(path_cells):
    """Reference path length as computed in run.py (start + Dijkstra path + goal)."""
    pts = [path_coord_to_gazebo_coord(*p) for p in path_cells]
    start = INIT_POSITION
    goal = (INIT_POSITION[0] + GOAL_OFFSET[0], INIT_POSITION[1] + GOAL_OFFSET[1])
    pts = np.array([start, *pts, goal], dtype=float)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def main(repo, out):
    base = Path(repo) / "jackal_helper" / "worlds" / "BARN"
    data = {}
    ref = np.zeros(300)
    for i in range(300):
        text = (base / f"world_{i}.world").read_text()
        poses = _POSE.findall(text)  # only the <model> definitions, not the <state> block
        centers = np.array([[float(v) for v in p.split()[:2]] for p in poses])
        data[f"centers_{i}"] = centers
        ref[i] = reference_length(np.load(base / "path_files" / f"path_{i}.npy"))
    goal = np.array(INIT_POSITION) + np.array(GOAL_OFFSET)
    np.savez_compressed(out, ref_len=ref, cyl_radius=RADIUS,
                        start=np.array(INIT_POSITION), goal=goal, **data)
    print(f"wrote {out}: 300 maps, obstacles per map {min(len(v) for v in data.values())}"
          f"-{max(len(v) for v in data.values())}, ref_len {ref.min():.2f}-{ref.max():.2f} m")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
