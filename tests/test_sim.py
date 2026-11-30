import json

import numpy as np
import pytest

from harvest.belief import BeliefTracker
from harvest.config import EASY, HARD, Config
from harvest.env import Action, HarvestEnv
from harvest.evaluate import evaluate, make_scenarios, run_episode, summarize
from harvest.field import Fruit, generate_field
from harvest.policies import ThresholdPolicy, baseline_policies


def test_config_json_roundtrip(tmp_path):
    cfg = Config(recharge_time=7, max_attempts=3)
    p = tmp_path / "c.json"
    cfg.save(p)
    assert Config.load(p) == cfg
    json.loads(p.read_text())


def test_same_scenario_is_deterministic():
    cfg = Config()
    sc = make_scenarios(1, seed=3)[0]
    a = run_episode(HarvestEnv(cfg), ThresholdPolicy(cfg), sc)
    b = run_episode(HarvestEnv(cfg), ThresholdPolicy(cfg), sc)
    assert a == b


def test_field_independent_of_policy():
    cfg = Config()
    sc = make_scenarios(1, seed=1)[0]
    fields = []
    for factory in baseline_policies().values():
        env = HarvestEnv(cfg)
        run_episode(env, factory(cfg), sc)
        fields.append(env.fruits)
    assert all(f == fields[0] for f in fields)


def test_checking_does_not_change_harvest_outcomes():
    cfg = Config()
    fruits = [Fruit(0, HARD, True, 0.5)]
    outcomes = []
    for pre_checks in (0, 3):
        env = HarvestEnv(cfg)
        env.reset(outcome_seed=11, fruits=fruits)
        for _ in range(pre_checks):
            env.step(Action.CHECK)
        _, _, _, info = env.step(Action.HARVEST)
        outcomes.append((info["success"], info["damaged"]))
    assert outcomes[0] == outcomes[1]


def test_harvest_success_pays_move_cost():
    cfg = Config()
    env = HarvestEnv(cfg)
    env.reset(fruits=[Fruit(0, EASY, True, 1.0), Fruit(0, EASY, True, 1.0)])
    _, r, _, info = env.step(Action.HARVEST)
    assert r == cfg.r_good and info["moved"]
    assert info["duration"] == cfg.harvest_time[EASY] + cfg.move_time
    assert env.battery == pytest.approx(1 - cfg.harvest_cost[EASY] - cfg.move_cost)


def test_invalid_action_rejected_and_time_accounting():
    cfg = Config(session_time=5)
    env = HarvestEnv(cfg)
    env.reset(fruits=[Fruit(0, HARD, True, 0.0)] * 3)
    assert Action.RECHARGE not in env.valid_actions()
    with pytest.raises(ValueError):
        env.step(Action.RECHARGE)
    used = 0
    while not env.done:
        _, _, _, info = env.step(Action.CHECK)
        used += info["duration"]
    assert used == cfg.session_time and env.end_reason == "time"


def test_damage_probability_capped():
    cfg = Config(damage_base={EASY: 0.6, HARD: 0.6})
    env = HarvestEnv(cfg)
    env.reset(fruits=[Fruit(0, EASY, True, 0.0)])
    damaged = False
    for _ in range(2):          # p = 0.6 then min(1, 1.2) = 1
        _, _, _, info = env.step(Action.HARVEST)
        damaged = info["damaged"]
        if damaged:
            break
    assert damaged


def test_max_attempts_abandons():
    cfg = Config(max_attempts=2, damage_base={EASY: 0.0, HARD: 0.0})
    env = HarvestEnv(cfg)
    env.reset(fruits=[Fruit(0, EASY, True, 0.0), Fruit(0, EASY, True, 0.0)])
    env.step(Action.HARVEST)
    _, _, _, info = env.step(Action.HARVEST)
    assert info["abandoned"] and env.idx == 1


def test_low_battery_penalty_per_time_unit():
    cfg = Config()
    env = HarvestEnv(cfg)
    env.reset(fruits=[Fruit(0, EASY, True, 0.0)])
    env.battery = 0.05
    _, r, _, info = env.step(Action.CHECK)
    assert r == pytest.approx(cfg.r_low * cfg.check_time)


def test_belief_independent_and_fully_correlated():
    cfg = Config()
    obs = dict(difficulty=EASY, attempts=0, readings=(True, True))
    indep = BeliefTracker(cfg)(obs)["p_good"]
    pg, tp, fp = cfg.p_good, cfg.sens_tp, cfg.sens_fp
    assert indep == pytest.approx(pg * tp**2 / (pg * tp**2 + (1 - pg) * fp**2))
    corr = BeliefTracker(cfg, sens_rho=1.0)
    one = corr(dict(obs, readings=(True,)))["p_good"]
    assert corr(obs)["p_good"] == pytest.approx(one)   # a copied reading carries no information


def test_correlated_sensor_repeats():
    cfg = Config(sens_rho=1.0)
    env = HarvestEnv(cfg)
    env.reset(outcome_seed=5, fruits=[Fruit(0, EASY, True, 0.5)])
    reads = [env.step(Action.CHECK)[3]["reading"] for _ in range(5)]
    assert len(set(reads)) == 1


def test_policies_use_env_config():
    cfg = Config(recharge_time=50)
    pol = ThresholdPolicy(cfg)
    obs = dict(battery=0.1, time_left=40, difficulty=EASY, attempts=0, readings=())
    assert pol.act(obs, list(Action)) != Action.RECHARGE   # 40 < 50 + 2


def test_evaluate_runs_and_paired_diff_zero_for_reference():
    cfg = Config()
    rows, traj = evaluate(baseline_policies(), cfg, make_scenarios(20), n_log=1)
    s = summarize(rows)
    assert s[0]["diff_vs_ref"] == 0
    assert traj and {"reading", "duration", "reward"} <= set(traj[0])


# ---------------- weather and WAIT ----------------
from harvest.belief import posterior_mean_theta
from harvest.config import HEAT, NORMAL, RAIN
from harvest.env import generate_weather_path


def test_defaults_have_no_weather_or_wait():
    env = HarvestEnv(Config())
    obs = env.reset(fruits=[Fruit(0, EASY, True, 0.5)])
    assert "weather" not in obs
    assert set(env.valid_actions()) == {Action.HARVEST, Action.SKIP, Action.CHECK, Action.RECHARGE}


def test_weather_action_sets():
    fruits = [Fruit(0, EASY, True, 0.5)]
    obs_env = HarvestEnv(Config(weather=True))
    obs = obs_env.reset(fruits=fruits)
    assert obs["weather"] is not None and Action.CHECK_WEATHER not in obs_env.valid_actions()
    hid_env = HarvestEnv(Config(weather=True, weather_observed=False, allow_wait=True))
    obs = hid_env.reset(fruits=fruits)
    assert obs["weather"] is None
    assert {Action.CHECK_WEATHER, Action.WAIT} <= set(hid_env.valid_actions())


def test_weather_path_exogenous_and_deterministic():
    cfg = Config(weather=True)
    a, b = generate_weather_path(cfg, 7), generate_weather_path(cfg, 7)
    assert (a == b).all() and len(a) == cfg.session_time + 1
    assert (a[:cfg.weather_period] == a[0]).all()          # constant within a period
    sc = make_scenarios(1, seed=2)[0]
    paths = []
    for factory in baseline_policies(cfg).values():
        env = HarvestEnv(cfg)
        run_episode(env, factory(cfg), sc)
        paths.append(env.weather_path)
    assert all((p == paths[0]).all() for p in paths)


def test_rain_scales_success_and_counts_failures_by_weather():
    cfg = Config(weather=True, weather_success_mult={NORMAL: 1.0, RAIN: 0.0, HEAT: 1.0},
                 damage_base={EASY: 0.0, HARD: 0.0})
    env = HarvestEnv(cfg)
    rain = np.full(cfg.session_time + 1, RAIN)
    env.reset(fruits=[Fruit(0, EASY, True, 1.0)] * 2, weather_path=rain)
    obs, _, _, info = env.step(Action.HARVEST)
    assert info["success"] is False and info["weather"] == RAIN
    assert obs["fail_weather"] == (0, 1, 0)


def test_rain_raises_damage():
    cfg = Config(weather=True, damage_base={EASY: 0.5, HARD: 0.5},
                 weather_damage_mult={NORMAL: 1.0, RAIN: 2.0, HEAT: 1.0})
    env = HarvestEnv(cfg)
    env.reset(fruits=[Fruit(0, EASY, True, 0.0)] * 2,
              weather_path=np.full(cfg.session_time + 1, RAIN))
    assert env.step(Action.HARVEST)[3]["damaged"]          # p = min(1, 0.5 * 2 * 1) = 1


def test_posterior_mean_theta():
    assert posterior_mean_theta(3, 5, [(1.0, 4)]) == pytest.approx(3 / 12)
    # quadrature path agrees with the closed form as m -> 1
    assert posterior_mean_theta(3, 5, [(1 - 1e-9, 4)]) == pytest.approx(3 / 12, abs=1e-4)
    # failures under rain are weaker evidence against theta than failures in normal weather
    assert posterior_mean_theta(3, 5, [(0.6, 4)]) > posterior_mean_theta(3, 5, [(1.0, 4)])
    # Monte Carlo check of the weighted posterior
    rng = np.random.default_rng(0)
    th = rng.beta(3, 5, 400_000)
    w = (1 - 0.6 * th) ** 3 * (1 - th) ** 2
    mc = (w * th).sum() / w.sum()
    assert posterior_mean_theta(3, 5, [(0.6, 3), (1.0, 2)]) == pytest.approx(mc, abs=2e-3)


def test_weather_filter():
    cfg = Config(weather=True, weather_observed=False)
    bt = BeliefTracker(cfg)
    P = np.asarray(cfg.weather_P)
    base = dict(difficulty=EASY, attempts=0, readings=())
    assert bt.p_weather(dict(base, elapsed=0, weather=None, weather_readings=())) \
        == pytest.approx(cfg.weather_init)
    seen_rain = dict(base, weather=None, weather_readings=((13, RAIN),))
    assert bt.p_weather(dict(seen_rain, elapsed=15)) == pytest.approx([0, 1, 0])
    assert bt.p_weather(dict(seen_rain, elapsed=22)) == pytest.approx(P[RAIN])
    # a reading that is impossible under the model falls back to the reading itself
    impossible = dict(base, weather=None, weather_readings=((3, RAIN),), elapsed=3)
    assert bt.p_weather(impossible) == pytest.approx([0, 1, 0])
    noisy = BeliefTracker(Config(weather=True, weather_observed=False, weather_sens_acc=0.8))
    pw = noisy.p_weather(dict(seen_rain, elapsed=15))
    assert pw[RAIN] < 1 and pw.sum() == pytest.approx(1)


def test_wait_costs_time_not_battery():
    cfg = Config(allow_wait=True)
    env = HarvestEnv(cfg)
    env.reset(fruits=[Fruit(0, EASY, True, 0.5)])
    env.battery = 0.05
    _, r, _, info = env.step(Action.WAIT)
    assert env.battery == 0.05 and info["duration"] == cfg.wait_time
    assert r == pytest.approx(cfg.r_low * cfg.wait_time)


def test_weather_config_roundtrip(tmp_path):
    cfg = Config(weather=True, weather_observed=False, allow_wait=True, weather_sens_acc=0.9)
    p = tmp_path / "c.json"
    cfg.save(p)
    assert Config.load(p) == cfg


@pytest.mark.parametrize("observed", [True, False])
def test_evaluate_with_weather(observed):
    cfg = Config(weather=True, weather_observed=observed, allow_wait=True)
    pols = baseline_policies(cfg)
    assert "rate (sensor, wait out weather)" in pols
    rows, _ = evaluate(pols, cfg, make_scenarios(10))
    by = {r["policy"]: r for r in rows}
    assert by["rate (sensor, wait out weather)"]["waits"] >= 0
    if not observed:
        assert sum(r["weather_checks"] for r in rows if "check weather" in r["policy"]) > 0


def test_hindsight_oracle():
    from copy import deepcopy

    from harvest.policies.baselines import HindsightOraclePolicy

    # Keep exhaustive search small.
    cfg = Config(session_time=5)
    env = HarvestEnv(cfg)
    env.reset(
        outcome_seed=11,
        fruits=[
            Fruit(0, EASY, True, 0.5),
            Fruit(0, HARD, False, 0.8),
            Fruit(1, EASY, True, 0.9),
        ],
    )

    def exhaustive_value(state):
        if state.done:
            return 0.0

        scores = []
        for action in state.valid_actions():
            child = deepcopy(state)
            _, reward, _, _ = child.step(action)
            scores.append(reward + exhaustive_value(child))

        return max(scores)

    expected = exhaustive_value(env)

    oracle = HindsightOraclePolicy(cfg)
    oracle.reset(np.random.default_rng(0))
    oracle.bind_env(env)

    assert oracle.optimal_reward == expected

    total = 0.0
    while not env.done:
        action = oracle.act(env.observe(), env.valid_actions())
        _, reward, _, _ = env.step(action)
        total += reward

    assert total == expected
    print(f"\nMaximum reward: {total}")
    print(f"States searched: {oracle.states_searched}")


@pytest.mark.parametrize("overrides", [
    dict(),
    dict(max_attempts=2, low_battery=0.5, harvest_cost={EASY: 0.08, HARD: 0.15}),
    dict(weather=True, weather_observed=False, allow_wait=True),
    dict(weather=True, weather_observed=True, allow_wait=True, low_battery=0.5),
])
def test_oracle_transitions_match_env(overrides):
    """The oracle re-implements HarvestEnv.step by hand. Check, on random walks over many
    seeds, that every (state, action) it predicts matches what the real env does, so the
    two can't silently drift apart when env.py changes."""
    from copy import deepcopy

    from harvest.policies.baselines import HindsightOraclePolicy

    cfg = Config(session_time=60, **overrides)
    n_checked = 0
    for seed in range(15):
        env = HarvestEnv(cfg)
        env.reset(field_seed=seed, outcome_seed=1000 + seed)
        oracle = HindsightOraclePolicy(cfg, prune=False)
        oracle.reset(np.random.default_rng(0))
        oracle.bind_env(env, solve=False)
        rng = np.random.default_rng(seed)
        while not env.done:
            state = oracle._state()
            predicted = {a: (r, s) for a, r, s in oracle._choices(state)}
            valid = env.valid_actions()
            assert set(predicted) == set(valid), state
            for a in valid:
                child = deepcopy(env)
                _, r, done, _ = child.step(a)
                pr, succ = predicted[a]
                assert pr == r, (state, a)
                if succ is None:
                    assert done and child.end_reason == "battery", (state, a)
                else:
                    units = child.battery / oracle.unit
                    assert abs(units - round(units)) < 1e-6
                    assert (child.idx, child.attempts, child.time_left, round(units)) == succ \
                        or (done and child.end_reason == "fruits"), (state, a)
                n_checked += 1
            env.step(valid[rng.integers(len(valid))])
    assert n_checked > 100


@pytest.mark.parametrize("overrides", [
    dict(),
    dict(low_battery=0.5, harvest_cost={EASY: 0.08, HARD: 0.15}),
    dict(weather=True, weather_observed=False, allow_wait=True),
    dict(weather=True, weather_observed=False, allow_wait=False),  # checks kept: only way to wait
    dict(weather=True, weather_observed=True, allow_wait=True, low_battery=0.5),
])
def test_oracle_pruning_keeps_optimum(overrides):
    """Dropping CHECK / CHECK_WEATHER must not change the oracle's optimal reward."""
    from harvest.policies.baselines import HindsightOraclePolicy

    cfg = Config(session_time=14, **overrides)
    for seed in range(8):
        values = []
        for prune in (True, False):
            env = HarvestEnv(cfg)
            env.reset(field_seed=seed, outcome_seed=500 + seed)
            oracle = HindsightOraclePolicy(cfg, prune=prune)
            oracle.reset(np.random.default_rng(0))
            oracle.bind_env(env)
            values.append((oracle.optimal_reward, oracle.states_searched))
        (pruned, n_pruned), (full, n_full) = values
        assert pruned == full, (seed, pruned, full)
        assert n_pruned <= n_full


# ---------------------------------------------------------------- belief-MDP planner (pi*)
from functools import lru_cache

from harvest.belief import posterior_mean_theta
from harvest.planner import BeliefMDP, PlannerFactory, PlannerModel, beta_mean_after_failures
from harvest.policies.baselines import battery_units


def test_beta_mean_after_failures():
    assert beta_mean_after_failures(4, 1, [(1.0, 3)]) == pytest.approx(4 / 8)
    fails = [(1.0, 1), (0.6, 2), (0.85, 1)]
    assert beta_mean_after_failures(4, 1, fails) == pytest.approx(posterior_mean_theta(4, 1, fails), abs=1e-6)


def test_belief_p_success_if_consistent():
    for observed in (True, False):
        cfg = Config(weather=True, weather_observed=observed)
        bt = BeliefTracker(cfg)
        obs = dict(difficulty=EASY, attempts=2, readings=(True,), elapsed=12)
        if observed:
            obs.update(weather=1, fail_weather=(1, 1, 0))
        else:
            obs.update(weather=None, weather_readings=((3, 1),))
        pw = bt.p_weather(obs)
        assert bt.p_success(obs) == pytest.approx(sum(pw[w] * bt.p_success_if(obs, w) for w in range(3)))
        assert bt.p_success_if(obs, 0) > bt.p_success_if(obs, 1)


def _brute_force_value(cfg, model, n_fruits, max_reads):
    """Independent scalar expectimax over the belief MDP (tiny problems only)."""
    unit, u = battery_units(cfg)
    nw = 3 if cfg.weather else 1
    P = np.asarray(cfg.weather_P) if cfg.weather else np.ones((1, 1))
    ms = [cfg.weather_mult(w)[0] for w in range(nw)]
    md = [cfg.weather_mult(w)[1] for w in range(nw)]

    def next_w(t, dur, w):
        e = cfg.session_time - t
        k = (e + dur) // cfg.weather_period - e // cfg.weather_period if cfg.weather else 0
        return np.linalg.matrix_power(P, k)[w]

    def end(b, dur):        # (dead?, penalty)
        if b <= 0:
            return True, cfg.r_dead
        return False, (cfg.r_low * dur if b < u["low"] else 0.0)

    @lru_cache(maxsize=None)
    def W(n, t, b, w):
        if n == 0:
            return 0.0
        return sum(p * V(n, d, (0,) * nw, 0, 0, t, b, w)
                   for d, p in ((EASY, 1 - model.p_hard), (HARD, model.p_hard)))

    def cont(fn, t, dur, b, w, base):
        dead, pen = end(b, dur)
        if dead:
            return base + pen
        return base + pen + sum(pw * fn(t - dur, b, w2) for w2, pw in enumerate(next_w(t, dur, w)) if pw)

    @lru_cache(maxsize=None)
    def V(n, d, fails, g, x, t, b, w):
        best = None
        leave = lambda t2, b2, w2: W(n - 1, t2, b2, w2)
        stay = lambda f2, g2, x2: (lambda t2, b2, w2: V(n, d, f2, g2, x2, t2, b2, w2))
        lg = model.sens_tp ** g * (1 - model.sens_tp) ** x
        lb = model.sens_fp ** g * (1 - model.sens_fp) ** x
        pg = model.p_good * lg / (model.p_good * lg + (1 - model.p_good) * lb)
        qs = []
        ht, mt = cfg.harvest_time[d], cfg.move_time
        k1 = sum(fails) + 1
        if ht + mt <= t:
            b1 = b - u[("harvest", d)]
            if b1 <= 0:
                qs.append(cfg.r_dead)
            else:
                a, bb = model.beta[d]
                ps = ms[w] * beta_mean_after_failures(a, bb, [(ms[v], k) for v, k in enumerate(fails)])
                pd = min(1.0, cfg.damage_base[d] * md[w] * k1)
                LV = cont(leave, t, ht + mt, b1 - u["move"], w, 0.0)
                val = ps * (pg * cfg.r_good + (1 - pg) * cfg.r_bad + LV) + (1 - ps) * pd * (cfg.r_damage + LV)
                if pd < 1:
                    f2 = tuple(k + (v == w) for v, k in enumerate(fails))
                    val += (1 - ps) * (1 - pd) * cont(stay(f2, g, x), t, ht, b1, w, 0.0)
                qs.append(val)
        if mt <= t:
            qs.append(cont(leave, t, mt, b - u["move"], w, 0.0))
        if g + x < max_reads and cfg.check_time <= t:
            b1 = b - u["sensor"]
            pr = pg * model.sens_tp + (1 - pg) * model.sens_fp
            if b1 <= 0:
                qs.append(cfg.r_dead)
            else:
                qs.append(pr * cont(stay(fails, g + 1, x), t, cfg.check_time, b1, w, 0.0)
                          + (1 - pr) * cont(stay(fails, g, x + 1), t, cfg.check_time, b1, w, 0.0))
        if cfg.recharge_time <= t:
            qs.append(cont(stay(fails, g, x), t, cfg.recharge_time, min(u["full"], b + u["recharge"]), w, 0.0))
        if cfg.allow_wait and cfg.wait_time <= t:
            qs.append(cont(stay(fails, g, x), t, cfg.wait_time, b, w, 0.0))
        return max(qs) if qs else 0.0

    w0 = np.asarray(cfg.weather_init) if cfg.weather else np.ones(1)
    return sum(p * W(n_fruits, cfg.session_time, u["full"], w) for w, p in enumerate(w0) if p)


@pytest.mark.parametrize("overrides", [
    dict(),
    dict(recharge_rate=0.2, harvest_cost={EASY: 0.25, HARD: 0.35}, low_battery=0.5, recharge_time=3),
    dict(weather=True, allow_wait=True, weather_period=3, recharge_time=4,
         harvest_cost={EASY: 0.2, HARD: 0.3}, low_battery=0.4),
])
def test_planner_matches_brute_force(overrides):
    cfg = Config(session_time=9, damage_base={EASY: 0.3, HARD: 0.5}, **overrides)
    model = PlannerModel.truth(cfg)
    mdp = BeliefMDP(cfg, max_reads=2, max_fails=None if not cfg.weather else 3)
    for n in (1, 3):
        assert mdp.value(n) == pytest.approx(_brute_force_value(cfg, model, n, 2), abs=1e-5)


def test_planner_prediction_matches_simulation_and_beats_heuristics():
    cfg = Config(session_time=25)
    sc = make_scenarios(1000, seed=2)
    pi = PlannerFactory(BeliefMDP(cfg))
    rows, _ = evaluate({"pi*": pi, "rate": lambda c: baseline_policies(c)["rate (sensor)"](c),
                        "threshold": lambda c: ThresholdPolicy(c)}, cfg, sc)
    s = {r["policy"]: r for r in summarize(rows, reference="pi*")}
    # exact expectation vs Monte Carlo mean: allow 2 x the 95% half-width (sanity check, not a test of luck)
    assert abs(s["pi*"]["reward"] - pi.predicted(sc)) < 2 * s["pi*"]["reward_ci95"]
    for name in ("rate", "threshold"):
        assert s[name]["diff_vs_ref"] < 0


def test_planner_act_matches_batch():
    cfg = Config(session_time=20, weather=True, allow_wait=True)
    pi = PlannerFactory(BeliefMDP(cfg, max_reads=2, max_fails=3))
    sc = make_scenarios(5, seed=2)
    batch_rows, _ = pi.batch(cfg, sc)
    for s, row in zip(sc, batch_rows):
        single = run_episode(HarvestEnv(cfg), pi(cfg), s)
        assert single["reward"] == row["reward"] and single["checks"] == row["checks"]


@pytest.mark.parametrize("overrides", [
    dict(),
    dict(weather=True, allow_wait=True),
    dict(weather=True, weather_observed=False, allow_wait=True),
    dict(weather=True),
    dict(harvest_cost={EASY: 0.1, HARD: 0.2}, max_attempts=3),
])
def test_fast_oracle_matches_recursive_oracle(overrides):
    from harvest.policies import FastHindsightOracle, HindsightOraclePolicy
    cfg = Config(session_time=30, **overrides)
    for sc in make_scenarios(3, seed=7):
        slow, fast = HindsightOraclePolicy(cfg), FastHindsightOracle(cfg)
        run_episode(HarvestEnv(cfg), slow, sc)
        row = run_episode(HarvestEnv(cfg), fast, sc)
        assert fast.optimal_reward == pytest.approx(slow.optimal_reward, abs=1e-9)
        assert row["reward"] == pytest.approx(fast.optimal_reward, abs=1e-9)


def test_plugin_equals_planner_when_weather_observed():
    from harvest.policies.pomcp import hidden_weather_factories
    cfg = Config(session_time=20, weather=True, allow_wait=True)
    mdp = BeliefMDP(cfg, max_reads=1, max_fails=3)
    sc = make_scenarios(20, seed=4)
    rows, _ = evaluate({"pi*": PlannerFactory(mdp),
                        "plug-in": hidden_weather_factories(cfg, mdp)["pi*_obs plug-in (ML weather)"]},
                       cfg, sc)
    by = {}
    for r in rows:
        by.setdefault(r["policy"], []).append(r["reward"])
    assert by["pi*"] == by["plug-in"]


def test_pomcp_hidden_weather_runs_and_is_reproducible():
    from harvest.policies.pomcp import hidden_weather_factories, observed_twin
    cfg = Config(session_time=15, weather=True, weather_observed=False, allow_wait=True)
    mdp = BeliefMDP(observed_twin(cfg), max_reads=1, max_fails=3)
    f = hidden_weather_factories(cfg, mdp, n_sims=30)["POMCP"]
    sc = make_scenarios(3, seed=1)
    a, _ = f.batch(cfg, sc)
    b, _ = f.batch(cfg, sc)
    assert [r["reward"] for r in a] == [r["reward"] for r in b]
