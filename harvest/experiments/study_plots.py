"""Figures for the discount-factor sweep and the misspecification study.

    python -m harvest.experiments.study_plots [--out results/figures]

Reads the latest results/gamma_sweep_* and results/misspec_* runs. Every bar/point is the
paired difference in undiscounted reward vs the run's reference (pi* with gamma=1 / with the
true model), with its 95% CI.
"""
import argparse
import csv
import os

from .ladder_plot import latest

BLUE, ORANGE = "#257de0", "#f47230"   # reference palette slots 1-2


def _summary(run):
    with open(os.path.join(run, "summary.csv")) as fh:
        return list(csv.DictReader(fh))


def _style(ax):
    ax.grid(axis="x", color="#ececec")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.axvline(0, color="#c8c8c8", linewidth=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "figures"))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8", "xtick.color": "#666666"})

    run = latest("gamma_sweep")
    if run:
        rows = [r for r in _summary(run) if r["policy"].startswith("pi*")]
        rows.sort(key=lambda r: -float(r["policy"].split("=")[1].rstrip(")")))
        fig, ax = plt.subplots(figsize=(7, 2.6))
        y = list(range(len(rows)))[::-1]
        d = [float(r["diff_vs_ref"]) for r in rows]
        ci = [float(r["diff_ci95"]) for r in rows]
        ax.errorbar(d, y, xerr=ci, fmt="o", color=BLUE, ecolor="#9c9c9c", markersize=7, capsize=3)
        for yi, v in zip(y, d):
            ax.text(v - 0.15, yi + 0.22, f"{v:+.2f}", ha="right", fontsize=9, color="#191919")
        ax.set_yticks(y, ["planning γ = " + r["policy"].split("=")[1].rstrip(")") for r in rows])
        ax.set_xlabel("Undiscounted reward vs planning with γ = 1 (paired, 95% CI)")
        _style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "gamma.png"), dpi=200, bbox_inches="tight")
        print("Saved:", os.path.join(args.out, "gamma.png"))

    run = latest("misspec")
    if run:
        rows = {r["policy"]: r for r in _summary(run)}
        labels = [k.split(", ", 1)[1] for k in rows if k.startswith("pi*, ") and k != "pi*, true model"]
        labels.sort(key=lambda l: -float(rows["pi*, " + l]["diff_vs_ref"]))
        fig, ax = plt.subplots(figsize=(7.5, 3))
        y = list(range(len(labels)))[::-1]
        h = 0.36
        for off, who, color, name in ((h / 2, "pi*", BLUE, "π* planned with the wrong model"),
                                      (-h / 2, "rate", ORANGE, "rate rule with the same wrong belief")):
            vals = []
            for l in labels:
                key = f"{who}, {l}" if f"{who}, {l}" in rows else f"{who}, heuristics' default belief"
                ref = rows[f"{who}, true model"]
                vals.append(float(rows[key]["reward"]) - float(ref["reward"]))
            ax.barh([yi + off for yi in y], vals, height=h, color=color, edgecolor="white",
                    linewidth=2, label=name)
            for yi, v in zip(y, vals):
                ax.text(v - 0.1 if v < 0 else 0.1, yi + off, f"{v:+.2f}", va="center",
                        ha="right" if v < 0 else "left", fontsize=8.5, color="#191919")
        ax.set_yticks(y, labels)
        ax.set_xlabel("Reward lost vs the same robot with the true model")
        ax.set_xlim(min(-7.5, ax.get_xlim()[0]), 1.2)
        _style(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "misspec.png"), dpi=200, bbox_inches="tight")
        print("Saved:", os.path.join(args.out, "misspec.png"))


if __name__ == "__main__":
    main()
