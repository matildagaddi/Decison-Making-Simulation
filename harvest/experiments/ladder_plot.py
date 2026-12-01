"""Headline figure: the ladder (best heuristic -> best planner -> hindsight oracle) per setting.

    python -m harvest.experiments.ladder_plot [--out results/figures]

Reads the latest results/ladder_* runs. Each bar is one setting, split into what the best
heuristic gets, gap B (planning: best planner - best heuristic) and gap A (not knowing:
oracle - best planner). Also writes ladder_gaps.csv with the numbers and paired 95% CIs.
"""
import argparse
import csv
import glob
import os

import numpy as np

SETTINGS = [("ladder_none", "No weather", "pi*"),
            ("ladder_weather_observed", "Weather observed", "pi*"),
            ("ladder_weather_hidden", "Weather hidden", None)]   # None: best non-heuristic
HEURISTICS = ("random", "greedy", "threshold", "rate")
# reference palette slots 1-3 (validated for adjacent pairs, light mode)
COLORS = ["#257de0", "#f47230", "#00b894"]


def latest(prefix, root="results"):
    runs = sorted(d for d in glob.glob(os.path.join(root, prefix + "_2*")) if os.path.isdir(d))
    return runs[-1] if runs else None


def paired(episodes, a, b):
    x = {r["episode"]: float(r["reward"]) for r in episodes if r["policy"] == a}
    y = {r["episode"]: float(r["reward"]) for r in episodes if r["policy"] == b}
    d = np.array([x[k] - y[k] for k in x if k in y])
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def gaps(run, planner):
    with open(os.path.join(run, "episodes.csv")) as fh:
        eps = list(csv.DictReader(fh))
    means = {}
    for r in eps:
        means.setdefault(r["policy"], []).append(float(r["reward"]))
    means = {k: np.mean(v) for k, v in means.items()}
    heur = max((k for k in means if k.startswith(HEURISTICS)), key=means.get)
    if planner is None:
        planner = max((k for k in means if not k.startswith(HEURISTICS)
                       and k != "hindsight oracle" and "reference" not in k), key=means.get)
    gb, gb_ci = paired(eps, planner, heur)
    ga, ga_ci = paired(eps, "hindsight oracle", planner)
    return dict(heuristic=heur, heuristic_reward=means[heur], planner=planner,
                planner_reward=means[planner], oracle_reward=means["hindsight oracle"],
                gap_B=gb, gap_B_ci95=gb_ci, gap_A=ga, gap_A_ci95=ga_ci)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "figures"))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for prefix, label, planner in SETTINGS:
        run = latest(prefix)
        if run:
            rows.append(dict(setting=label, run=run, **gaps(run, planner)))
    if not rows:
        raise SystemExit("no ladder runs found")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ladder_gaps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#191919"})
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.75 * len(rows)))
    y = np.arange(len(rows))[::-1]
    parts = [("Best heuristic", "heuristic_reward"), ("Gap B: planning", "gap_B"),
             ("Gap A: not knowing", "gap_A")]
    left = np.zeros(len(rows))
    for (name, key), color in zip(parts, COLORS):
        vals = np.array([r[key] for r in rows])
        ax.barh(y, vals, left=left, height=0.5, color=color, edgecolor="white", linewidth=2,
                label=name)
        for yi, l, v in zip(y, left, vals):
            ax.text(l + v / 2, yi, f"{v:.1f}", ha="center", va="center", color="white",
                    fontsize=9, fontweight="bold")
        left += vals
    for yi, r in zip(y, rows):
        ax.text(left[list(y).index(yi)] + 1, yi, f"oracle {r['oracle_reward']:.1f}",
                va="center", color="#666666", fontsize=9)
    ax.set_yticks(y, [r["setting"] for r in rows])
    ax.set_xlabel("Average reward per session (1000 shared scenarios, T = 200)")
    ax.set_xlim(0, max(left) * 1.15)
    ax.grid(axis="x", color="#ececec")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25 if len(rows) > 2 else -0.4),
              ncol=3, frameon=False)
    fig.tight_layout()
    path = os.path.join(args.out, "ladder.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("Saved:", path)
    for r in rows:
        print(f"{r['setting']:<18} heuristic {r['heuristic_reward']:.2f} ({r['heuristic']}), "
              f"planner {r['planner_reward']:.2f} ({r['planner']}), oracle {r['oracle_reward']:.2f}; "
              f"gap B {r['gap_B']:.2f} ± {r['gap_B_ci95']:.2f}, gap A {r['gap_A']:.2f} ± {r['gap_A_ci95']:.2f}")


if __name__ == "__main__":
    main()
