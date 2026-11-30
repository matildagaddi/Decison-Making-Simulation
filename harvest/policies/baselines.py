"""Heuristic baselines (ported from the original harvest_sim.py)."""
from ..config import NORMAL
from ..env import Action
from .base import Policy
import math
import sys
from fractions import Fraction
from functools import lru_cache

import numpy as np
from ..env import action_duration, enabled_actions

class RandomPolicy(Policy):
    name = "random"

    def act(self, obs, valid):
        return valid[self.rng.integers(len(valid))]


class GreedyPolicy(Policy):
    """Harvest everything, retry until success, recharge only when nearly empty."""
    name = "greedy"

    def __init__(self, cfg, recharge_below=0.08, **kw):
        super().__init__(cfg, **kw)
        self.recharge_below = recharge_below

    def act(self, obs, valid):
        if obs["battery"] < self.recharge_below and Action.RECHARGE in valid:
            return Action.RECHARGE
        return self.fallback(Action.HARVEST, valid)


class ThresholdPolicy(Policy):
    """Recharge below a battery threshold; optionally check quality; skip fruits whose
    P(good) or success belief is below a threshold."""
    name = "threshold"

    def __init__(self, cfg, recharge_below=0.25, min_p_good=0.5, min_p_success=0.3,
                 use_sensor=True, max_checks=1, guard=True, **kw):
        super().__init__(cfg, **kw)
        self.recharge_below, self.min_p_good, self.min_p_success = recharge_below, min_p_good, min_p_success
        self.use_sensor, self.max_checks, self.guard = use_sensor, max_checks, guard

    def act(self, obs, valid):
        if (obs["battery"] < self.recharge_below and Action.RECHARGE in valid
                and obs["time_left"] > self.cfg.recharge_time + 2):
            return Action.RECHARGE
        b = self.belief(obs)
        if self.use_sensor and obs["attempts"] == 0 and len(obs["readings"]) < self.max_checks:
            a = Action.CHECK
        elif b["p_good"] < self.min_p_good or b["p_success"] < self.min_p_success:
            a = Action.SKIP
        else:
            a = Action.HARVEST
        a = self.fallback(a, valid)
        return self.battery_guard(obs, a, valid) if self.guard else a


class RatePolicy(Policy):
    """Harvest only if immediate expected reward per unit harvest time >= min_rate.

    Weather options (only used when cfg.weather is on):
      weather_check_every  hidden weather: CHECK_WEATHER when the last reading is at least
                           this old (None = never check)
      wait_bad_weather     if WAIT is enabled and the fruit would pass the rate test in normal
                           weather but fails it under the current weather belief, WAIT
    """
    name = "rate"

    def __init__(self, cfg, recharge_below=0.25, min_rate=0.5, use_sensor=True, guard=True,
                 weather_check_every=None, wait_bad_weather=False, **kw):
        super().__init__(cfg, **kw)
        self.recharge_below, self.min_rate = recharge_below, min_rate
        self.use_sensor, self.guard = use_sensor, guard
        self.weather_check_every, self.wait_bad_weather = weather_check_every, wait_bad_weather

    def _rate(self, obs, p_success, p_good):
        c = self.cfg
        return p_success * (p_good * c.r_good + (1 - p_good) * c.r_bad) / c.harvest_time[obs["difficulty"]]

    def _needs_weather_check(self, obs, valid):
        if self.weather_check_every is None or Action.CHECK_WEATHER not in valid:
            return False
        reads = obs.get("weather_readings", ())
        return not reads or obs["elapsed"] - reads[-1][0] >= self.weather_check_every

    def act(self, obs, valid):
        c = self.cfg
        if (obs["battery"] < self.recharge_below and Action.RECHARGE in valid
                and obs["time_left"] > c.recharge_time + 2):
            return Action.RECHARGE
        if self._needs_weather_check(obs, valid):
            a = Action.CHECK_WEATHER
        elif self.use_sensor and obs["attempts"] == 0 and not obs["readings"]:
            a = Action.CHECK
        else:
            b = self.belief(obs)
            ok = self._rate(obs, b["p_success"], b["p_good"]) >= self.min_rate
            a = Action.HARVEST if ok else Action.SKIP
            if not ok and self.wait_bad_weather and Action.WAIT in valid and c.weather:
                p_normal = self.belief.p_success_if(obs, NORMAL, b["p_weather"])
                if self._rate(obs, p_normal, b["p_good"]) >= self.min_rate:
                    a = Action.WAIT
        a = self.fallback(a, valid)
        return self.battery_guard(obs, a, valid) if self.guard else a



class OracleSearchLimit(RuntimeError):
    pass

def battery_units(cfg, full=1.0, max_units=100_000):
    """Express every battery quantity as an integer count of one common unit.

    Battery is stored as a float in the env, so states that should be identical
    (e.g. 0.98 reached by two paths) differ by rounding error and defeat memoization.
    Counting in units of the largest step that divides every cost exactly (0.005 for
    the default Config) makes the state space finite: at most full/unit + 1 levels.
    Returns (unit, dict of integer quantities); raises ValueError if no such unit exists.
    """
    named = {
        "full": full,
        "low": cfg.low_battery,
        "sensor": cfg.sensor_cost,
        "move": cfg.move_cost,
        "recharge": cfg.recharge_rate,
        "weather_check": cfg.weather_check_cost,
        **{("harvest", d): v for d, v in cfg.harvest_cost.items()},
    }
    fracs = {k: Fraction(repr(float(v))) for k, v in named.items()}
    den = math.lcm(*(f.denominator for f in fracs.values()))
    g = math.gcd(*(int(f * den) for f in fracs.values()))
    unit = Fraction(g, den)
    if unit == 0 or fracs["full"] / unit > max_units:
        raise ValueError("Battery quantities have no common unit; oracle cannot discretize")
    return float(unit), {k: int(f / unit) for k, f in fracs.items()}


class HindsightOraclePolicy(Policy):
    """Maximize undiscounted reward with knowledge of all seeded outcomes.

    Battery is tracked in integer units (see battery_units), so the memoized search
    covers at most fruits x attempts x time x battery-levels states.
    """

    name = "oracle (hindsight optimal)"

    def __init__(self, cfg, max_states=10_000_000, prune=True):
        super().__init__(cfg)
        self.max_states = max_states
        self.prune = prune
        self._value = None
        self.reset(None)

    def reset(self, rng):
        super().reset(rng)
        if self._value is not None:
            self._value.cache_clear()
        self._value = self.optimal_reward = None
        self.states_searched = 0

    def bind_env(self, env, solve=True):
        """Call after env.reset() and policy.reset(). solve=False sets up the
        transition model without running the exhaustive search (used in tests)."""
        c = self.cfg
        if env.cfg != c:
            raise ValueError("Oracle and environment must use the same Config")

        durations = list(c.harvest_time.values()) + [
            action_duration(c, a, f.difficulty)
            for f in env.fruits
            for a in enabled_actions(c)
        ]
        if any(d <= 0 or int(d) != d for d in durations):
            raise ValueError("Oracle requires positive integer durations")

        self.unit, self.units = battery_units(c)
        self._skip = self._dominated_actions() if self.prune else frozenset()

        self.env = env
        self.fruits = tuple(env.fruits)
        self.weather_path = tuple(env.weather_path)
        self.draws = [
            np.random.default_rng([env.outcome_seed, i, 0]).random(
                (c.session_time // c.harvest_time[f.difficulty] + 1, 2)
            )
            for i, f in enumerate(self.fruits)
        ]

        @lru_cache(maxsize=None)
        def value(state):
            self.states_searched += 1
            if (
                self.max_states is not None
                and self.states_searched > self.max_states
            ):
                raise OracleSearchLimit(
                    f"Exceeded {self.max_states:,} states; no optimum returned."
                )
            return max((score for _, score in self._scores(state)), default=0.0)

        self._value = value
        if solve:
            # One recursion level per action (each takes >= 1 time unit), a few frames each.
            limit = sys.getrecursionlimit()
            sys.setrecursionlimit(max(limit, 5 * c.session_time + 1000))
            try:
                self.optimal_reward = value(self._state())
            finally:
                sys.setrecursionlimit(limit)

    def _dominated_actions(self):
        """Information actions the oracle can drop without changing its optimum.

        CHECK and CHECK_WEATHER only cost time and battery: the oracle already knows
        everything they would reveal. Value never decreases with more battery (battery
        affects reward only through death, the low-battery penalty and the recharge cap,
        given r_dead, r_low <= 0), so such an action can only help by letting time pass.
        That matters only with weather; there, WAIT of the same length does it for free.
        """
        c = self.cfg
        if c.r_dead > 0 or c.r_low > 0:
            return frozenset()
        skip = set()
        for action, t in ((Action.CHECK, c.check_time),
                          (Action.CHECK_WEATHER, c.weather_check_time)):
            if not c.weather or (c.allow_wait and c.wait_time == t):
                skip.add(action)
        return frozenset(skip)

    def _state(self):
        e = self.env
        b = e.battery / self.unit
        if abs(b - round(b)) > 1e-6:
            raise RuntimeError(f"Env battery {e.battery} is not a multiple of {self.unit}")
        return e.idx, getattr(e, "attempts", 0), e.time_left, int(round(b))

    def _scores(self, state):
        for action, reward, successor in self._choices(state):
            future = 0.0 if successor is None else self._value(successor)
            yield action, reward + future

    def _choices(self, state):
        """Mirror HarvestEnv.step, with battery in integer units."""
        c, u = self.cfg, self.units
        i, k, left, battery = state
        if i >= len(self.fruits) or battery <= 0:
            return

        fruit = self.fruits[i]
        elapsed = c.session_time - left
        weather = int(self.weather_path[min(elapsed, len(self.weather_path) - 1)])
        m_success, m_damage = c.weather_mult(weather)

        for action in enabled_actions(c):
            if action in self._skip or action_duration(c, action, fruit.difficulty) > left:
                continue

            b, duration, reward = battery, 0, 0.0
            leave, attempts = False, k

            if action == Action.HARVEST:
                duration += c.harvest_time[fruit.difficulty]
                b -= u[("harvest", fruit.difficulty)]

                if b > 0:
                    u_success, u_damage = self.draws[i][k]
                    if u_success < m_success * fruit.true_p:
                        reward += c.r_good if fruit.good else c.r_bad
                        leave = True
                    else:
                        attempts += 1
                        p_damage = min(
                            1.0,
                            c.damage_base[fruit.difficulty] * m_damage * attempts,
                        )
                        if u_damage < p_damage:
                            reward += c.r_damage
                            leave = True
                        elif (
                            c.max_attempts is not None
                            and attempts >= c.max_attempts
                        ):
                            leave = True

            elif action == Action.SKIP:
                leave = True

            elif action == Action.CHECK:
                duration += c.check_time
                b -= u["sensor"]

            elif action == Action.RECHARGE:
                duration += c.recharge_time
                b = min(u["full"], b + u["recharge"])

            elif action == Action.CHECK_WEATHER:
                duration += c.weather_check_time
                b -= u["weather_check"]

            elif action == Action.WAIT:
                duration += c.wait_time

            if leave and b > 0:
                duration += c.move_time
                b -= u["move"]

            remaining = left - duration
            if b <= 0:
                reward += c.r_dead
                successor = None
            else:
                if b < u["low"]:
                    reward += c.r_low * duration
                successor = (
                    (i + 1, 0, remaining, b)
                    if leave else (i, attempts, remaining, b)
                )

            yield action, reward, successor

    def act(self, obs, valid):
        if self.optimal_reward is None:
            raise RuntimeError("bind_env(env) must finish before act()")

        action = max(self._scores(self._state()), key=lambda x: x[1])[0]
        if action not in valid:
            raise RuntimeError("Oracle and environment action sets disagree")
        return action


def hindsight_solve(cfg, env):
    """Vectorised hindsight optimum for the episode env was just reset to.

    Same problem as HindsightOraclePolicy (every outcome known), solved by backward
    induction over time left t with arrays over (fruit i, failures k, battery units b).
    Returns (optimal undiscounted reward, actions[t, i, k, b] as int8 Action).
    """
    c = cfg
    unit, u = battery_units(c)
    B, T = u["full"], c.session_time
    fruits = env.fruits
    N = len(fruits)
    if N == 0:
        return 0.0, None
    d = np.array([f.difficulty for f in fruits])
    p = np.array([f.true_p for f in fruits])
    good = np.array([f.good for f in fruits])
    # a failure at total k + 1 >= K always damages, so k < K
    K = max(int(np.ceil(1.0 / min(c.damage_base.values()) - 1e-12)), 1)
    draws = np.ones((N, K, 2))
    for i in range(N):
        x = np.random.default_rng([env.outcome_seed, i, 0]).random((K, 2))
        draws[i] = x
    ht = np.array([c.harvest_time[x] for x in d])
    hc = np.array([u[("harvest", x)] for x in d])
    base = np.array([c.damage_base[x] for x in d])
    quality = np.where(good, c.r_good, c.r_bad)
    kk = np.arange(K)
    bidx = np.arange(B + 1)
    skip = HindsightOraclePolicy._dominated_actions(type("C", (), {"cfg": c})())
    acts_enabled = [a for a in enabled_actions(c) if a not in skip]
    maxdur = max(max(c.harvest_time.values()) + c.move_time, c.move_time, c.check_time,
                 c.recharge_time, c.wait_time, c.weather_check_time)
    ring = np.zeros((maxdur + 1, N + 1, K, B + 1))   # row N = no fruits left (value 0)
    acts = np.zeros((T + 1, N, K, B + 1), np.int8)
    low = u["low"]

    def end(b2, dur):
        """(alive, penalty) for battery b2 after an action of length dur."""
        alive = b2 >= 1
        return alive, np.where(alive & (b2 < low), c.r_low * dur, 0.0)

    for t in range(1, T + 1):
        w = int(env.weather_path[min(T - t, len(env.weather_path) - 1)])
        ms, md = c.weather_mult(w)
        V = np.full((N, K, B + 1), NEG_INF)
        best = np.zeros((N, K, B + 1), np.int8)

        def consider(a, Q):
            better = Q > V
            V[better] = Q[better]
            best[better] = a

        def prev(dur):
            return ring[(t - dur) % (maxdur + 1)]

        def leave_from(dur, cost):
            """value[i, b] of moving on from fruit i with battery b - cost after dur."""
            b2 = bidx - cost
            alive, pen = end(b2, dur)
            nxt = prev(dur)[1:, 0, :][:, np.clip(b2, 0, B)]            # (N, b): fruit i + 1, k = 0
            return np.where(alive[None], pen[None] + nxt, c.r_dead)

        for a in acts_enabled:
            if a == Action.HARVEST:
                ok_t = ht + c.move_time <= t                            # (N,)
                if not ok_t.any():
                    continue
                Q = np.full((N, K, B + 1), NEG_INF)
                for dv in np.unique(d):
                    rows = np.flatnonzero((d == dv) & ok_t)
                    if not len(rows):
                        continue
                    h, cost = c.harvest_time[dv], u[("harvest", dv)]
                    b1 = bidx - cost
                    alive1, pen1 = end(b1, h)
                    LV = leave_from(h + c.move_time, cost + u["move"])[rows]          # (r, b)
                    us, ud = draws[rows, :, 0], draws[rows, :, 1]                     # (r, K)
                    succ = us < ms * p[rows, None]
                    dmg = ~succ & (ud < np.minimum(1.0, base[rows, None] * md * (kk + 1)))
                    abandon = ~succ & ~dmg & (c.max_attempts is not None) & (
                        kk + 1 >= (c.max_attempts or 0))
                    stay_k = np.minimum(kk + 1, K - 1)
                    S = prev(h)[rows][:, stay_k][:, :, np.clip(b1, 0, B)]             # (r, K, b)
                    S = pen1[None, None] + S
                    val = np.where(succ[..., None], quality[rows, None, None] + LV[:, None],
                          np.where(dmg[..., None], c.r_damage + LV[:, None],
                          np.where(abandon[..., None], LV[:, None], S)))
                    Q[rows] = np.where(alive1[None, None], val, c.r_dead)
                consider(a, Q)
            elif a == Action.SKIP:
                if c.move_time <= t:
                    consider(a, np.broadcast_to(leave_from(c.move_time, u["move"])[:, None], (N, K, B + 1)))
            else:
                dur, cost = {Action.CHECK: (c.check_time, u["sensor"]),
                             Action.CHECK_WEATHER: (c.weather_check_time, u["weather_check"]),
                             Action.WAIT: (c.wait_time, 0),
                             Action.RECHARGE: (c.recharge_time, -u["recharge"])}[a]
                if dur > t:
                    continue
                b1 = np.minimum(B, bidx - cost)
                alive1, pen1 = end(b1, dur)
                Q = np.where(alive1[None, None], pen1[None, None] + prev(dur)[:N][:, :, np.clip(b1, 0, B)],
                             c.r_dead)
                consider(a, Q)

        V[V <= NEG_INF / 2] = 0.0
        V[:, :, 0] = 0.0
        ring[t % (maxdur + 1), :N] = V
        ring[t % (maxdur + 1), N] = 0.0
        acts[t] = best
    return float(ring[T % (maxdur + 1), 0, 0, B]), acts


NEG_INF = -1e18


class FastHindsightOracle(Policy):
    """Hindsight oracle via hindsight_solve; replays the optimal actions in the env."""
    name = "hindsight oracle"

    def bind_env(self, env):
        self.env = env
        self.optimal_reward, self._acts = hindsight_solve(self.cfg, env)
        self.unit = battery_units(self.cfg)[0]

    def act(self, obs, valid):
        e = self.env
        a = Action(int(self._acts[e.time_left, e.idx, e.attempts, int(round(e.battery / self.unit))]))
        if a not in valid:
            raise RuntimeError(f"oracle chose invalid {a.name}")
        return a


class FastOracleFactory:
    """evaluate() factory for FastHindsightOracle that runs episodes in worker processes."""
    name = "hindsight oracle"

    def __call__(self, cfg):
        return FastHindsightOracle(cfg)

    def batch(self, cfg, scenarios, n_log=0):
        from ..evaluate import parallel_chunks, run_episode
        from ..env import HarvestEnv

        def job(chunk):
            env, rows, traj = HarvestEnv(cfg), [], []
            for sc in chunk:
                log = [] if sc.index < n_log else None
                pol = FastHindsightOracle(cfg)
                row = run_episode(env, pol, sc, log)
                assert abs(row["reward"] - pol.optimal_reward) < 1e-6
                rows.append(dict(policy=self.name, **row))
                traj.extend(dict(policy=self.name, **s) for s in (log or ()))
            return rows, traj
        return parallel_chunks(job, scenarios)
