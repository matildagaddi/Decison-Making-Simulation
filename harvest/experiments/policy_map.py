"""What does pi* actually do? Print its decision rule on a grid of belief states.

    python -m harvest.experiments.policy_map [--session-time 200] [--fruits 60] [--plot]

For each difficulty and sensor history, shows pi*'s action as the number of failures on
the fruit grows, at a few (time left, battery) points. No weather. --plot also writes
results/figures/policy_map.png (four of the points, as colored tables).
"""
import argparse
import os

from ..config import EASY, HARD, Config
from ..env import Action
from ..planner import BeliefMDP

SHORT = {Action.HARVEST: "H", Action.SKIP: "S", Action.CHECK: "C", Action.RECHARGE: "R",
         Action.WAIT: "W", Action.CHECK_WEATHER: "CW"}
ROWS = [(d, reads, f"{'easy' if d == EASY else 'hard'}, {label}")
        for d in (EASY, HARD)
        for reads, label in (((0, 0), "no reading"), ((1, 0), "read good"), ((0, 1), "read bad"))]
N_FAILS = 8


def grid(mdp, acts, t, b):
    """pi*'s action letter per (row, failures) at time left t and battery index b."""
    out = []
    for d, reads, _ in ROWS:
        row = []
        for k in range(N_FAILS):
            j = mdp.index.get((d, (k,), *reads))
            row.append("." if j is None else SHORT[Action(int(acts[t, j, b, 0]))])
        out.append(row)
    return out


def plot(mdp, acts, T, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    # skip is the default action -> neutral; the others take reference palette slots 1-3
    colors = {"S": "#e4e4e4", "H": "#257de0", "C": "#f47230", "R": "#00b894", ".": "#ffffff"}
    ink = {"S": "#666666", "H": "white", "C": "white", "R": "white", ".": "#666666"}
    names = {"H": "harvest", "C": "check quality", "R": "recharge", "S": "skip"}
    order = list(colors)
    B = mdp.B
    panels = [(T, B, f"Start of session ({T} time left), full battery"),
              (T // 2, B, f"Mid-session ({T // 2} time left), full battery"),
              (T // 2, mdp.u["low"] + 2, f"Mid-session, battery {(mdp.u['low'] + 2) * mdp.unit:.0%}"),
              (4, B, "Almost out of time (4 left), full battery")]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c8c8", "xtick.color": "#666666",
                         "ytick.color": "#191919"})
    fig, axes = plt.subplots(2, 2, figsize=(9, 4.6), sharex=True, sharey=True)
    for ax, (t, b, title) in zip(axes.flat, panels):
        g = grid(mdp, acts, t, b)
        ax.imshow([[order.index(c) for c in row] for row in g], cmap=ListedColormap(list(colors.values())),
                  vmin=0, vmax=len(order) - 1, aspect="auto")
        for i, row in enumerate(g):
            for k, c in enumerate(row):
                ax.text(k, i, c, ha="center", va="center", fontsize=8.5, color=ink[c], fontweight="bold")
        ax.set_xticks([x - 0.5 for x in range(1, N_FAILS)], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(ROWS))], minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.axhline(2.5, color="#666666", linewidth=1)
        ax.set_title(title, fontsize=9.5, color="#191919", loc="left")
        ax.set_xticks(range(N_FAILS))
        ax.set_yticks(range(len(ROWS)), [r[2] for r in ROWS])
    for ax in axes[1]:
        ax.set_xlabel("Failed picks so far on this fruit")
    fig.legend(handles=[Patch(color=colors[c], label=f"{c} = {names[c]}") for c in ("H", "C", "R", "S")],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("Saved:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-time", type=int, default=200)
    ap.add_argument("--fruits", type=int, default=60, help="fruits left (incl. current)")
    ap.add_argument("--plot", action="store_true", help="also save results/figures/policy_map.png")
    args = ap.parse_args()
    cfg = Config(session_time=args.session_time)
    mdp = BeliefMDP(cfg, max_reads=4).solve(args.fruits, keep_actions=True)
    acts = mdp.actions(args.fruits)
    T, B = cfg.session_time, mdp.B
    points = [(T, B), (T // 2, B), (T // 2, B // 4), (T // 2, mdp.u["low"] + 2), (10, B), (4, B)]
    print("H=harvest S=skip C=check R=recharge.  Columns: failures so far on this fruit.")
    for t, b in points:
        print(f"\n-- {t} time left, battery {b * mdp.unit:.3f}, {args.fruits} fruits left --")
        for (_, _, label), row in zip(ROWS, grid(mdp, acts, t, b)):
            print(f"  {label:<17} " + " ".join(row))
    if args.plot:
        plot(mdp, acts, T, os.path.join("results", "figures", "policy_map.png"))


if __name__ == "__main__":
    main()
