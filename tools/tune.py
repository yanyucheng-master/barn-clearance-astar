"""Grid-search the main parameters of every method on the 30 tuning maps.

Each baseline gets its own search; the proposed method reuses the DWA weights chosen
for the A*+DWA baseline and only searches its own new parameters. Selection criterion:
mean BARN score, ties broken by success rate and then by mean traversal time (shorter is
better; the BARN score saturates at 0.5 once T <= 2 T_opt). Test maps are never used here.

Usage:  python tools/tune.py            -> results/tuning/*.csv, results/tuned_params.json
"""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.experiment import TUNE_MAPS, code_hash, git_commit, run_jobs, write_csv  # noqa: E402


def grid(**axes):
    """grid(dwa=dict(w_vel=[...]), ...) -> list of override dicts (cartesian product)."""
    flat = [(sec, k, vs) for sec, d in axes.items() for k, vs in d.items()]
    out = []
    for combo in itertools.product(*[vs for _, _, vs in flat]):
        ov = {}
        for (sec, k, _), val in zip(flat, combo):
            ov.setdefault(sec, {})[k] = val
        out.append(ov)
    return out


REUSE = set()   # methods whose tuning CSV may be reused (see --reuse)


def search(method, candidates, base=None):
    safe = method.replace("*", "star").replace("+", "_")
    csv_path = ROOT / "results" / "tuning" / f"{safe}.csv"
    if method in REUSE and csv_path.exists():
        import csv as _csv
        with open(csv_path, encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
        best = max(rows, key=lambda r: (round(float(r["score"]), 6), float(r["success"]),
                                        -float(r.get("time_mean") or 0.0)))
        print(f"{method:8s} reused {csv_path.name}: score {float(best['score']):.3f}  {best['params']}", flush=True)
        return json.loads(best["params"])
    jobs = []
    for ci, ov in enumerate(candidates):
        merged = json.loads(json.dumps(base or {}))
        for sec, vals in ov.items():
            merged.setdefault(sec, {}).update(vals)
        candidates[ci] = merged
        jobs += [(i, method, merged, ci) for i in TUNE_MAPS]
    rows = run_jobs(jobs)
    summary = []
    for ci, ov in enumerate(candidates):
        rs = [r for r in rows if r["tag"] == ci]
        summary.append({
            "method": method, "candidate": ci, "params": json.dumps(ov, sort_keys=True),
            "score": sum(r["score"] for r in rs) / len(rs),
            "success": sum(r["success"] for r in rs) / len(rs),
            "collision": sum(r["collision"] for r in rs) / len(rs),
            "time_mean": sum(r["time"] for r in rs) / len(rs),
            "min_gap_mean": sum(r["min_gap"] for r in rs) / len(rs),
        })
    best = max(summary, key=lambda s: (round(s["score"], 6), s["success"], -s["time_mean"]))
    write_csv(summary, ROOT / "results" / "tuning" / f"{safe}.csv")
    print(f"{method:8s} best #{best['candidate']}: score {best['score']:.3f} "
          f"success {best['success']:.2f}  {best['params']}", flush=True)
    return json.loads(best["params"])


def main():
    # --reuse M1,M2: take the existing results/tuning/<M>.csv instead of searching again.
    # Only valid when the code path of those methods is unchanged; recorded in _meta.
    for a in sys.argv[1:]:
        if a.startswith("--reuse="):
            REUSE.update(a.split("=", 1)[1].split(","))
    tuned = {}
    tuned["DWA"] = search("DWA", grid(dwa=dict(w_head=[0.5, 1.0, 2.0],
                                               w_clear=[0.2, 0.5, 1.0],
                                               w_vel=[0.5, 1.0, 2.0, 4.0])))
    tuned["APF"] = search("APF", grid(apf=dict(k_rep=[0.02, 0.05, 0.1],
                                               d0=[0.4, 0.6, 0.8])))
    tuned["A*+PP"] = search("A*+PP", grid(pp=dict(lookahead=[0.3, 0.45, 0.6, 0.9],
                                                  k_curv=[0.5, 1.0])))
    # w_goal and w_vel stay at 1.0 (w_vel = 1.0 was an interior optimum in an earlier search)
    # path-following DWA: heading weight is not used (the rotate-first shim handles large
    # heading errors); w_goal stays at 1.0
    tuned["A*+DWA"] = search("A*+DWA", grid(dwa=dict(w_path=[0.3, 0.6, 1.2],
                                                     w_clear=[0.8, 1.6, 3.2],
                                                     w_vel=[0.5, 1.0, 2.0])))
    # proposed method: inherit the A*+DWA weights, search only its own parameters
    tuned["Ours"] = search("Ours", grid(prop=dict(lam=[0.5, 1.0, 2.0, 4.0],
                                                  sigma=[0.1, 0.2, 0.4],
                                                  v_narrow=[1.0, 1.5])),
                           base=tuned["A*+DWA"])
    for abl in ("Ours-noClear", "Ours-noAdapt", "Ours-noEscape",
                "A*+DWA+Clear", "A*+DWA+Adapt", "A*+DWA+Escape"):
        tuned[abl] = tuned["Ours"]          # ablations use exactly the same parameters
    tuned["_meta"] = {"tune_maps": TUNE_MAPS, "code_hash": code_hash(), "commit": git_commit(),
                      "reused_tuning": sorted(REUSE)}
    out = ROOT / "results" / "tuned_params.json"
    out.write_text(json.dumps(tuned, indent=2, sort_keys=True), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
