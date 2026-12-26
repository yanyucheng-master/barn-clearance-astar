"""Helpers shared by the tuning and evaluation scripts."""
import csv
import dataclasses
import json
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

from .config import CFG
from .episode import run_episode
from .world import BarnMaps

ROOT = Path(__file__).resolve().parent.parent
TUNE_MAPS = list(range(0, 300, 10))                       # 30 maps for parameter tuning
TEST_MAPS = [i for i in range(300) if i % 10 != 0]       # 270 held-out maps for evaluation

_MAPS = None


def make_cfg(overrides):
    """overrides: {"dwa": {"w_vel": 1.0}, "prop": {...}, ...} -> Config"""
    cfg = CFG
    for section, vals in (overrides or {}).items():
        cfg = dataclasses.replace(cfg, **{section: dataclasses.replace(getattr(cfg, section), **vals)})
    return cfg


def _job(args):
    global _MAPS
    if _MAPS is None:
        _MAPS = BarnMaps()
    idx, method, overrides, tag = args
    out = run_episode(_MAPS, idx, method, make_cfg(overrides))
    out["tag"] = tag
    return out


def run_jobs(jobs, workers=None):
    workers = workers or max(1, (os.cpu_count() or 2))
    with Pool(workers) as pool:
        return pool.map(_job, jobs, chunksize=1)


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def code_hash():
    """SHA-256 (first 16 hex digits) over everything that determines the results: the simulator,
    the tuning and data-extraction scripts, run_all.py and the map data. Analysis and paper
    scripts are deliberately excluded."""
    import hashlib
    h = hashlib.sha256()
    files = sorted((ROOT / "sim").glob("*.py")) + [
        ROOT / "tools" / "tune.py", ROOT / "tools" / "extract_barn.py",
        ROOT / "run_all.py", ROOT / "data" / "barn_maps.npz"]
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def load_tuned():
    p = ROOT / "results" / "tuned_params.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
