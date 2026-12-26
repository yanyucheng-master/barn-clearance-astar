"""Main experiment: every method on the 270 held-out BARN maps with the tuned parameters.

Usage:
    python tools/tune.py      # once: picks parameters on the 30 tuning maps
    python run_all.py         # -> results/episodes.csv, results/run_meta.json
    python analyze.py         # -> results/summary*.csv, figures/*.png
"""
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from sim.agents import METHODS  # noqa: E402
from sim.experiment import TEST_MAPS, code_hash, git_commit, load_tuned, run_jobs, write_csv  # noqa: E402


def main():
    tuned = load_tuned()
    if not tuned:
        sys.exit("results/tuned_params.json missing: run python tools/tune.py first")
    jobs = [(i, m, tuned.get(m, {}), m) for m in METHODS for i in TEST_MAPS]
    t0 = time.time()
    rows = run_jobs(jobs)
    for r in rows:
        r.pop("tag", None)
    write_csv(rows, ROOT / "results" / "episodes.csv")
    meta = {
        "code_hash": code_hash(),
        "commit": git_commit(),
        "methods": METHODS,
        "test_maps": TEST_MAPS,
        "params": tuned,
        "episodes": len(rows),
        "wall_seconds": round(time.time() - t0, 1),
        "python": platform.python_version(),
        "machine": platform.platform(),
    }
    (ROOT / "results" / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(rows)} episodes in {meta['wall_seconds']} s -> results/episodes.csv")


if __name__ == "__main__":
    main()
