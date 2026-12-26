"""Tables, statistics and figures from results/episodes.csv.

Outputs:
    results/summary.csv           per-method metrics on the 270 test maps (with 95% CIs)
    results/summary_by_difficulty.csv
    results/paired_tests.csv      Ours vs each other method on the same maps
    figures/fig_outcomes.png, fig_difficulty.png, fig_ablation.png, fig_example.png
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import csv  # noqa: E402

from scipy import stats  # noqa: E402

from sim.agents import METHODS  # noqa: E402
from sim.experiment import write_csv  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "figures"
BASELINES = ["DWA", "APF", "A*+PP", "A*+DWA"]
ABLATION = ["A*+DWA", "A*+DWA+Clear", "A*+DWA+Adapt", "A*+DWA+Escape",
            "Ours-noClear", "Ours-noAdapt", "Ours-noEscape", "Ours"]
LABEL_ZH = {"DWA": "DWA", "APF": "人工势场", "A*+PP": "A*+纯追踪", "A*+DWA": "A*+DWA",
            "Ours": "本文方法", "Ours-noClear": "去掉间隙代价", "Ours-noAdapt": "去掉自适应",
            "Ours-noEscape": "去掉脱困", "A*+DWA+Clear": "仅加间隙代价",
            "A*+DWA+Adapt": "仅加自适应", "A*+DWA+Escape": "仅加脱困"}


def load():
    with open(RES / "episodes.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("map", "success", "collision", "timeout", "replans", "escapes"):
            r[k] = int(r[k])
        for k in ("time", "path_len", "ref_len", "min_gap", "score", "cpu_ms_per_step"):
            r[k] = float(r[k])
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def boot_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def summarize(rows, methods):
    out = []
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        n = len(rs)
        if n == 0:
            continue
        ks = sum(r["success"] for r in rs)
        succ = [r for r in rs if r["success"]]
        sc = [r["score"] for r in rs]
        lo, hi = wilson(ks, n)
        slo, shi = boot_ci(sc)
        out.append({
            "method": m, "n": n,
            "success_rate": ks / n, "success_ci_lo": lo, "success_ci_hi": hi,
            "collision_rate": sum(r["collision"] for r in rs) / n,
            "timeout_rate": sum(r["timeout"] for r in rs) / n,
            "score_mean": float(np.mean(sc)), "score_ci_lo": slo, "score_ci_hi": shi,
            "time_success_mean": float(np.mean([r["time"] for r in succ])) if succ else math.nan,
            "pathlen_success_mean": float(np.mean([r["path_len"] for r in succ])) if succ else math.nan,
            "min_gap_success_mean": float(np.mean([r["min_gap"] for r in succ])) if succ else math.nan,
            "cpu_ms_per_step_mean": float(np.mean([r["cpu_ms_per_step"] for r in rs])),
        })
    return out


def difficulty_bins(rows):
    """Terciles of the official reference path length (longer = more detours = harder)."""
    ref = {r["map"]: r["ref_len"] for r in rows}
    vals = np.array(sorted(ref.values()))
    q1, q2 = np.percentile(vals, [100 / 3, 200 / 3])
    lab = {}
    for mp, v in ref.items():
        lab[mp] = "easy" if v <= q1 else ("medium" if v <= q2 else "hard")
    return lab, (float(q1), float(q2))


def paired(rows, a, b):
    A = {r["map"]: r for r in rows if r["method"] == a}
    B = {r["map"]: r for r in rows if r["method"] == b}
    maps = sorted(set(A) & set(B))
    sa = np.array([A[m]["success"] for m in maps])
    sb = np.array([B[m]["success"] for m in maps])
    n01 = int(np.sum((sa == 0) & (sb == 1)))     # only b succeeds
    n10 = int(np.sum((sa == 1) & (sb == 0)))     # only a succeeds
    # exact McNemar test (binomial on discordant pairs)
    p_mc = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    xa = np.array([A[m]["score"] for m in maps])
    xb = np.array([B[m]["score"] for m in maps])
    diff = xa - xb
    p_w = stats.wilcoxon(xa, xb).pvalue if np.any(diff != 0) else 1.0
    return {"a": a, "b": b, "maps": len(maps), "only_a_success": n10, "only_b_success": n01,
            "mcnemar_p": p_mc, "score_diff_mean": float(diff.mean()), "wilcoxon_p": p_w}


def figures(rows, summ, lab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ("Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "PingFang SC"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    FIG.mkdir(exist_ok=True)
    col = {"success": "#3b7a57", "collision": "#c0504d", "timeout": "#b0b0b0"}

    # 1. outcomes per method
    ms = BASELINES + ["Ours"]
    S = {s["method"]: s for s in summ}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    left = np.zeros(len(ms))
    for key, zh in (("success_rate", "成功"), ("collision_rate", "碰撞"), ("timeout_rate", "超时")):
        vals = np.array([S[m][key] for m in ms]) * 100
        ax.barh([LABEL_ZH[m] for m in ms], vals, left=left, color=col[key.split("_")[0]], label=zh)
        left += vals
    ax.set_xlabel("占测试地图的比例 / %")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_outcomes.png")
    plt.close(fig)

    # 2. success rate by difficulty
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    levels = ["easy", "medium", "hard"]
    zh_lv = ["简单", "中等", "困难"]
    for m in ms:
        ys = []
        for lv in levels:
            rs = [r for r in rows if r["method"] == m and lab[r["map"]] == lv]
            ys.append(100 * np.mean([r["success"] for r in rs]))
        ax.plot(zh_lv, ys, marker="o", label=LABEL_ZH[m])
    ax.set_ylabel("成功率 / %")
    ax.set_xlabel("地图难度（按参考路径长度三等分）")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_difficulty.png")
    plt.close(fig)

    # 3. ablation: success rate and safety margin, two panels sharing the x axis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    xs = np.arange(len(ABLATION))
    names = [LABEL_ZH[m] for m in ABLATION]
    clr = ["#808080"] + ["#9bbb59"] * 3 + ["#f79646"] * 3 + ["#3b7a57"]
    ax1.bar(xs, [100 * S[m]["success_rate"] for m in ABLATION], color=clr)
    ax1.set_ylim(90, 100.5)
    ax1.set_ylabel("成功率 / %（纵轴从 90 起）")
    ax2.bar(xs, [S[m]["min_gap_success_mean"] for m in ABLATION], color=clr)
    ax2.set_ylabel("成功回合的平均最小间隙 / m")
    for ax in (ax1, ax2):
        ax.set_xticks(xs, names, rotation=40, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablation.png")
    plt.close(fig)

    # 4. example map: A*+DWA fails, Ours succeeds (episodes are deterministic, so re-run them)
    from sim.episode import run_episode
    from sim.experiment import load_tuned, make_cfg
    from sim.world import BarnMaps
    byk = {(r["map"], r["method"]): r for r in rows}
    cand = sorted(mp for (mp, m), r in byk.items() if m == "A*+DWA" and not r["success"]
                  and byk.get((mp, "Ours"), {}).get("success"))
    if cand:
        mp = cand[0]
        maps = BarnMaps()
        tuned = load_tuned()
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.6), sharey=True)
        for ax, m in zip(axes, ("A*+DWA", "Ours")):
            ep = run_episode(maps, mp, m, make_cfg(tuned.get(m, {})), record=True)
            assert ep["status"] == byk[(mp, m)]["status"], "re-run differs from results file"
            c = maps.centers[mp]
            for cx, cy in c:
                ax.add_patch(plt.Circle((cx, cy), maps.r, color="#555555"))
            if ep["path"] is not None:
                ax.plot(ep["path"][:, 0], ep["path"][:, 1], "--", color="#4f81bd", lw=1, label="最终全局路径")
            tr = ep["traj"]
            ax.plot(tr[:, 0], tr[:, 1], color="#c0504d", lw=1.4, label="实际轨迹")
            ax.plot(*maps.start, "go", ms=5)
            ax.set_xlim(-5.0, 0.5)
            ax.set_ylim(2.5, 11.0)
            ax.set_aspect("equal")
            zh = {"success": "成功", "timeout": "超时", "collision": "碰撞"}[ep["status"]]
            ax.set_title(f"{LABEL_ZH[m]}（{zh}，{ep['time']:.1f} s）", fontsize=9)
            ax.set_xlabel("x / m")
        axes[0].set_ylabel("y / m")
        axes[0].legend(fontsize=7, loc="lower left")
        fig.suptitle(f"BARN 地图 {mp}", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / "fig_example.png")
        plt.close(fig)
        print("example map", mp)


def main():
    rows = load()
    meta = json.loads((RES / "run_meta.json").read_text(encoding="utf-8"))
    summ = summarize(rows, METHODS)
    write_csv(summ, RES / "summary.csv")
    lab, (q1, q2) = difficulty_bins(rows)
    by = []
    for lv in ("easy", "medium", "hard"):
        for s in summarize([r for r in rows if lab[r["map"]] == lv], METHODS):
            s["difficulty"] = lv
            by.append(s)
    write_csv(by, RES / "summary_by_difficulty.csv")
    tests = [paired(rows, "Ours", m) for m in METHODS if m != "Ours"]
    # each single component against the plain A*+DWA baseline
    tests += [paired(rows, m, "A*+DWA") for m in ("A*+DWA+Clear", "A*+DWA+Adapt", "A*+DWA+Escape")]
    write_csv(tests, RES / "paired_tests.csv")
    figures(rows, summ, lab)
    print(f"code_hash {meta.get('code_hash')}; difficulty cut points {q1:.2f} / {q2:.2f} m")
    for s in summ:
        print(f"{s['method']:14s} succ {100*s['success_rate']:5.1f}% coll {100*s['collision_rate']:5.1f}% "
              f"score {s['score_mean']:.3f} time {s['time_success_mean']:.1f}s gap {s['min_gap_success_mean']:.3f}")
    for t in tests:
        print(f"{t['a']} vs {t['b']:14s} only-a {t['only_a_success']:3d} only-b {t['only_b_success']:3d} "
              f"McNemar p={t['mcnemar_p']:.2g}  dScore {t['score_diff_mean']:+.3f} Wilcoxon p={t['wilcoxon_p']:.2g}")


if __name__ == "__main__":
    main()
