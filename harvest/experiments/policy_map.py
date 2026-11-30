"""What does pi* actually do? Print its decision rule on a grid of belief states.

    python -m harvest.experiments.policy_map [--session-time 200] [--fruits 60]

For each difficulty and sensor history, shows pi*'s action as the number of failures on
the fruit grows, at a few (time left, battery) points. No weather.
"""
import argparse

from ..config import EASY, HARD, Config
from ..env import Action
from ..planner import BeliefMDP

SHORT = {Action.HARVEST: "H", Action.SKIP: "S", Action.CHECK: "C", Action.RECHARGE: "R",
         Action.WAIT: "W", Action.CHECK_WEATHER: "CW"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-time", type=int, default=200)
    ap.add_argument("--fruits", type=int, default=60, help="fruits left (incl. current)")
    args = ap.parse_args()
    cfg = Config(session_time=args.session_time)
    mdp = BeliefMDP(cfg, max_reads=4).solve(args.fruits, keep_actions=True)
    acts = mdp.actions(args.fruits)
    T, B = cfg.session_time, mdp.B
    points = [(T, B), (T // 2, B), (T // 2, B // 4), (T // 2, mdp.u["low"] + 2), (10, B), (4, B)]
    print("H=harvest S=skip C=check R=recharge.  Columns: failures so far on this fruit.")
    for t, b in points:
        print(f"\n-- {t} time left, battery {b * mdp.unit:.3f}, {args.fruits} fruits left --")
        for d in (EASY, HARD):
            for reads, label in (((0, 0), "no reading"), ((1, 0), "read good"), ((0, 1), "read bad")):
                row = []
                for k in range(8):
                    j = mdp.index.get((d, (k,), *reads))
                    row.append("." if j is None else SHORT[Action(int(acts[t, j, b, 0]))])
                print(f"  {'easy' if d == EASY else 'hard'} {label:<11} " + " ".join(row))


if __name__ == "__main__":
    main()
