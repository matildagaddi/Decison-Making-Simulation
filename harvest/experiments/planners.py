"""Planner experiments: the ladder (oracle / pi* / heuristics), value of information,
discount-factor sweep and robustness to a misspecified model.

    python -m harvest.experiments.planners ladder  --setting none     [--episodes 1000]
    python -m harvest.experiments.planners ladder  --setting weather  [--episodes 1000]
    python -m harvest.experiments.planners pomcp   [--episodes 200] [--sims 1000]
    python -m harvest.experiments.planners gamma   [--gammas 0.9 0.95 0.98 0.99 1.0]
    python -m harvest.experiments.planners misspec
    (all take --session-time, --seed, --out, --no-save, --no-oracle)

Every policy in a run is evaluated on the same scenarios, so differences are paired.
Each run folder also gets planner.json: planner settings, solve times, and the model's
predicted value next to the simulated mean (a check that planner and env agree).
"""
import argparse
import hashlib
import json
import os
import pickle
import time
from dataclasses import replace

from ..belief import BeliefTracker
from ..config import Config
from ..evaluate import evaluate, make_scenarios, print_summary, save_run, summarize
from ..planner import BeliefMDP, PlannerFactory, PlannerModel
from ..policies import FastOracleFactory, RatePolicy, baseline_policies
from ..policies.pomcp import hidden_weather_factories, observed_twin

# truncation caps, chosen by the cap-sensitivity checks (see README)
NO_WEATHER_CAPS = dict(max_reads=4)                  # within ~0.001 of 5 reads at ~100 fruits
WEATHER_CAPS = dict(max_reads=2, max_fails=6)        # within ~0.001 of the K -> inf limit
CACHE = os.path.join("results", ".planner_cache")


def _planner(cfg, info, label, **kw):
    caps = dict(WEATHER_CAPS if cfg.weather else NO_WEATHER_CAPS)
    caps.update(kw)
    settings = {k: (v.__dict__ if isinstance(v, PlannerModel) else v) for k, v in caps.items()}
    mdp = _CachedMDP(cfg, settings, **caps)
    info[label] = dict(settings=settings, nodes=len(mdp.nodes))
    return mdp


class _CachedMDP(BeliefMDP):
    """BeliefMDP whose solved tables are pickled to results/.planner_cache, keyed by the
    config and planner settings, so repeated studies reuse one solve."""

    def __init__(self, cfg, settings, **caps):
        super().__init__(cfg, **caps)
        key = json.dumps([cfg.to_dict(), settings], sort_keys=True, default=str)
        self._path = os.path.join(CACHE, hashlib.sha1(key.encode()).hexdigest()[:16] + ".pkl")
        if os.path.exists(self._path):
            with open(self._path, "rb") as fh:
                self.W, self._A = pickle.load(fh)

    def solve(self, n_max, keep_actions=False):
        before = (len(self.W), len(self._A))
        super().solve(n_max, keep_actions)
        if (len(self.W), len(self._A)) != before:
            os.makedirs(CACHE, exist_ok=True)
            with open(self._path + ".tmp", "wb") as fh:
                pickle.dump((self.W, self._A), fh)
            os.replace(self._path + ".tmp", self._path)
        return self


def _finish(name, cfg, args, scenarios, rows, traj, reference, info, factories):
    summary = summarize(rows, reference=reference)
    print(f"\n== {name} ==")
    print_summary(summary)
    sims = {s["policy"]: s["reward"] for s in summary}
    for label, f in factories.items():
        if hasattr(f, "predicted"):
            info.setdefault(label, {})["predicted_mean"] = f.predicted(scenarios)
            info[label]["simulated_mean"] = sims.get(label)
    if not args.no_save:
        out = save_run(name, cfg, args.seed, summary, rows, traj, args.out)
        with open(os.path.join(out, "planner.json"), "w") as fh:
            json.dump(info, fh, indent=2, default=str)
        print("Saved:", out)
    return summary


def _base_cfg(args, **overrides):
    return Config(session_time=args.session_time, **overrides)


def ladder(args):
    scenarios = make_scenarios(args.episodes, args.seed)
    if args.setting == "none":
        cfg = _base_cfg(args)
        info = {}
        pols = dict(baseline_policies(cfg))
        pols["pi*"] = PlannerFactory(_planner(cfg, info, "pi*"), "pi*")
        pols["pi* (no sensor)"] = PlannerFactory(_planner(cfg, info, "pi* (no sensor)", use_check=False),
                                                 "pi* (no sensor)")
        if not args.no_oracle:
            pols["hindsight oracle"] = FastOracleFactory()
        rows, traj = evaluate(pols, cfg, scenarios, n_log=args.log)
        _finish("ladder_none", cfg, args, scenarios, rows, traj, "pi*", info, pols)
        return

    # weather: observed first (pi*_obs is reused by the hidden-weather policies)
    cfg_obs = _base_cfg(args, weather=True, weather_observed=True, allow_wait=True)
    info = {}
    mdp = _planner(cfg_obs, info, "pi*")
    pols = dict(baseline_policies(cfg_obs))
    pols["pi*"] = PlannerFactory(mdp, "pi*")
    pols["pi* (no WAIT)"] = PlannerFactory(_planner(cfg_obs, info, "pi* (no WAIT)", use_wait=False),
                                           "pi* (no WAIT)")
    if not args.no_oracle:
        pols["hindsight oracle"] = FastOracleFactory()
    rows_obs, traj = evaluate(pols, cfg_obs, scenarios, n_log=args.log)
    _finish("ladder_weather_observed", cfg_obs, args, scenarios, rows_obs, traj, "pi*", info, pols)

    cfg_hid = replace(cfg_obs, weather_observed=False)
    info_h = {"pi*_obs": info["pi*"]}
    pols = dict(baseline_policies(cfg_hid))
    hw = hidden_weather_factories(cfg_hid, mdp)
    pols.update({k: v for k, v in hw.items() if k != "POMCP"})
    if not args.no_oracle:
        pols["hindsight oracle"] = FastOracleFactory()
    rows, traj = evaluate(pols, cfg_hid, scenarios, n_log=args.log)
    # pi* with the weather observed, on the same scenarios (same fields, outcomes and weather
    # paths): the most any hidden-weather policy could get from free weather information
    rows += [dict(r, policy="pi* (weather observed, reference)") for r in rows_obs if r["policy"] == "pi*"]
    _finish("ladder_weather_hidden", cfg_hid, args, scenarios, rows, traj,
            "pi*_obs plug-in (ML weather)", info_h, {})


def pomcp(args):
    """POMCP is slow, so it runs on fewer scenarios, with the cheaper policies alongside."""
    scenarios = make_scenarios(args.episodes, args.seed)
    cfg_obs = _base_cfg(args, weather=True, weather_observed=True, allow_wait=True)
    info = {}
    mdp = _planner(cfg_obs, info, "pi*_obs")
    rows_ref, _ = evaluate({"pi* (weather observed, reference)": PlannerFactory(mdp)}, cfg_obs, scenarios)
    for observed in (False, True):
        cfg = replace(cfg_obs, weather_observed=observed)
        hw = hidden_weather_factories(cfg, mdp, n_sims=args.sims, c_ucb=args.c_ucb,
                                      rollout_sims=args.rollout_sims)
        pols = {"rate (sensor)": baseline_policies(cfg)["rate (sensor)"], **hw}
        if not args.no_oracle:
            pols["hindsight oracle"] = FastOracleFactory()
        t0 = time.time()
        rows, traj = evaluate(pols, cfg, scenarios, n_log=args.log)
        info["eval_seconds"] = time.time() - t0
        info["pomcp"] = dict(n_sims=args.sims, c_ucb=args.c_ucb)
        if observed:
            rows += [dict(r, policy="pi*") for r in rows_ref]
        else:
            rows += rows_ref
        name = "pomcp_weather_" + ("observed" if observed else "hidden")
        _finish(name, cfg, args, scenarios, rows, traj, "POMCP", info, {})


def gamma(args):
    scenarios = make_scenarios(args.episodes, args.seed)
    cfg = _base_cfg(args)
    info, pols = {}, {}
    for g in args.gammas:
        label = f"pi* (gamma={g:g})"
        pols[label] = PlannerFactory(_planner(cfg, info, label, gamma=g), label)
    pols["rate (sensor)"] = baseline_policies(cfg)["rate (sensor)"]
    rows, traj = evaluate(pols, cfg, scenarios, n_log=args.log)
    _finish("gamma_sweep", cfg, args, scenarios, rows, traj, "pi* (gamma=1)", info, {})


MISSPEC = {
    # label: (planner model overrides, BeliefTracker overrides for the rate heuristic)
    "true model": ({}, None),
    "heuristics' prior on theta": ("prior", "prior"),
    "sensor believed 0.95/0.05": (dict(sens_tp=0.95, sens_fp=0.05), dict(sens_tp=0.95, sens_fp=0.05)),
    "sensor believed 0.70/0.30": (dict(sens_tp=0.70, sens_fp=0.30), dict(sens_tp=0.70, sens_fp=0.30)),
    "p_good believed 0.4": (dict(p_good=0.4), dict(p_good=0.4)),
    "p_good believed 0.8": (dict(p_good=0.8), dict(p_good=0.8)),
}


def misspec(args):
    scenarios = make_scenarios(args.episodes, args.seed)
    cfg = _base_cfg(args)
    info, pols = {}, {}
    for label, (pm, bt) in MISSPEC.items():
        if pm == "prior":
            model = PlannerModel.truth(cfg, beta=dict(cfg.prior_beta))
        else:
            model = PlannerModel.truth(cfg, **pm)
        name = f"pi*, {label}"
        pols[name] = PlannerFactory(_planner(cfg, info, name, model=model), name)
        if bt is None:
            pols[f"rate, {label}"] = lambda c: RatePolicy(c, belief=BeliefTracker(c, prior_beta=c.true_beta))
            pols["rate, heuristics' default belief"] = lambda c: RatePolicy(c)
        elif bt == "prior":
            continue       # the rate heuristic's default belief already uses prior_beta
        else:
            pols[f"rate, {label}"] = (lambda kw: lambda c: RatePolicy(
                c, belief=BeliefTracker(c, prior_beta=c.true_beta, **kw)))(bt)
    rows, traj = evaluate(pols, cfg, scenarios, n_log=args.log)
    _finish("misspec", cfg, args, scenarios, rows, traj, "pi*, true model", info, {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["ladder", "pomcp", "gamma", "misspec"])
    ap.add_argument("--setting", choices=["none", "weather"], default="none")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--session-time", type=int, default=200)
    ap.add_argument("--log", type=int, default=5)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.9, 0.95, 0.98, 0.99, 1.0])
    ap.add_argument("--sims", type=int, default=1000, help="POMCP simulations per decision")
    ap.add_argument("--c-ucb", type=float, default=1.0)
    ap.add_argument("--rollout-sims", type=int, default=100, help="rollout policy samples per action")
    args = ap.parse_args()
    if args.episodes is None:
        args.episodes = 200 if args.study == "pomcp" else 1000
    {"ladder": ladder, "pomcp": pomcp, "gamma": gamma, "misspec": misspec}[args.study](args)


if __name__ == "__main__":
    main()
