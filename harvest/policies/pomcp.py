"""Policies for hidden weather, built on the observed-weather planner pi*_obs.

With hidden weather the robot's belief includes a distribution over the weather, and the
failures on the current fruit are evidence about both the weather and the fruit's theta.
That belief MDP is too big to solve exactly, so we approximate:

PluginPolicy   certainty equivalence: act as pi*_obs would if the most likely weather were
               the truth (failures are attributed to the most likely weather at the time).
               Optionally checks the weather every `check_every` time units.

POMCPPolicy    POMCP (Silver & Veness 2010) over the current fruit. Each simulation samples
               a particle (theta, quality, weather now and during this fruit's failures)
               from the exact posterior given the weather readings and this fruit's
               failures, then searches a UCB tree over action/observation histories. Quality
               is Rao-Blackwellised: P(good | readings) is exact, so a success earns its
               expected reward and readings are drawn from the predictive. Leaving
               the fruit ends a simulation with pi*_obs's exact value W_{n-1}(t, b, w) for the
               particle's weather. Outside the tree, rollouts follow the plug-in policy (the
               believed weather changes only on a simulated CHECK_WEATHER). backup="mean"
               (standard) backs up sampled returns; "max" backs up the child's best action
               estimate (less pessimistic about CHECK, but optimistic about deep subtrees).

RolloutPolicy  one-step lookahead on the plug-in policy with common random numbers
               (rollout policy improvement); see its docstring.

All ignore the weak evidence about the weather in earlier fruits' harvest outcomes (as
BeliefTracker does). POMCP's leaf value assumes the weather is known after this fruit,
so it can only value CHECK_WEATHER for the current fruit's decisions.

Both need the planner for the observed-weather twin of the env's Config and are run in
lockstep (evaluate.run_lockstep) so each n's action table is loaded once.
"""
import math
from dataclasses import replace

import numpy as np

from ..config import Config
from ..env import Action, action_duration, enabled_actions
from ..evaluate import parallel_chunks, run_lockstep
from ..field import generate_field
from .base import Policy


def observed_twin(cfg: Config) -> Config:
    """The same world with the weather observed (what pi*_obs is solved for)."""
    return replace(cfg, weather_observed=True) if cfg.weather else cfg


class _Tables:
    """The current n's pi*_obs action table, shared by every episode in a lockstep run."""

    def __init__(self, mdp):
        self.mdp, self.n, self.acts = mdp, None, None

    def load(self, n):
        self.n, self.acts = n, self.mdp.actions(n)


class _HiddenWeatherBase(Policy):
    """Shared bookkeeping for the current fruit: failure times, and the weather the robot
    believed (most likely) at each failure."""

    def __init__(self, cfg, tables: _Tables):
        super().__init__(cfg)
        self.tables, self.mdp = tables, tables.mdp
        self._reset_history()

    def reset(self, rng):
        super().reset(rng)
        self._reset_history()

    def _reset_history(self):
        self._fruit, self._last, self.fail_times, self._fail_w, self._w_last = None, None, [], [], 0

    def _observe(self, obs):
        """Update the history; return (believed weather now, failure counts by believed
        weather) -- the pi*_obs table coordinates for this observation."""
        if obs["fruit_index"] != self._fruit:
            self._fruit, self.fail_times, self._fail_w = obs["fruit_index"], [], []
        elif self._last is not None and obs["attempts"] > self._last["attempts"]:
            self.fail_times.append(self._last.get("elapsed", 0))
            self._fail_w.append(self._w_last)
        self._last = obs
        c = self.cfg
        if not c.weather:
            w, fails = 0, (obs["attempts"],)
        elif obs.get("weather") is not None:
            w, fails = obs["weather"], tuple(obs["fail_weather"])
        else:
            w = int(np.argmax(self.belief.p_weather(obs)))
            fails = tuple(self._fail_w.count(v) for v in range(3))
        self._w_last = w
        return w, fails

    def table_action(self, obs, w, fail_weather):
        o = dict(obs, fail_weather=fail_weather, weather=w)
        try:
            j = self.mdp.node_of(o)
        except KeyError:            # beyond the planner's caps: move on
            return Action.SKIP
        return Action(int(self.tables.acts[obs["time_left"], j,
                                           self.mdp.battery_index(obs["battery"]), w]))


class PluginPolicy(_HiddenWeatherBase):
    """pi*_obs with the most likely weather plugged in (see module docstring)."""

    def __init__(self, cfg, tables, check_every=None):
        super().__init__(cfg, tables)
        self.check_every = check_every

    def act(self, obs, valid):
        w, fails = self._observe(obs)
        if self.check_every is not None and Action.CHECK_WEATHER in valid:
            reads = obs.get("weather_readings", ())
            if not reads or obs["elapsed"] - reads[-1][0] >= self.check_every:
                return Action.CHECK_WEATHER
        a = self.table_action(obs, w, fails)
        return a if a in valid else self.fallback(a, valid)


class POMCPPolicy(_HiddenWeatherBase):
    """POMCP over the current fruit with pi*_obs rollouts and leaf values."""

    def __init__(self, cfg, tables, n_sims=1000, c_ucb=1.0, n_proposals=4000, backup="mean"):
        super().__init__(cfg, tables)
        self.backup = backup
        self.n_sims, self.c_ucb, self.n_proposals = n_sims, c_ucb, n_proposals
        c, m = cfg, self.mdp.model
        self.u = self.mdp.u
        self.P = np.asarray(c.weather_P, dtype=float) if c.weather else np.ones((1, 1))
        self.cumP = np.cumsum(self.P, axis=1)
        self.ms = [c.weather_mult(w)[0] for w in range(3)]
        self.md = [c.weather_mult(w)[1] for w in range(3)]
        self.hidden = c.weather and not c.weather_observed
        self.max_reads = self.mdp.max_reads
        self.model = m
        self._enabled = enabled_actions(cfg)
        self._pg_cache = {}

    # ---------------- particles
    def _particles(self, obs, M):
        """M posterior samples given this fruit's history: theta, quality, weather now, and
        this fruit's failure counts by weather (needed to look up pi*_obs's tables)."""
        c, m, rng = self.cfg, self.model, self.rng
        d = obs["difficulty"]
        a, b = m.beta[d]
        g = sum(bool(r) for r in obs["readings"])
        x = len(obs["readings"]) - g
        lg, lb = m.sens_tp ** g * (1 - m.sens_tp) ** x, m.sens_fp ** g * (1 - m.sens_fp) ** x
        pg = m.p_good * lg / (m.p_good * lg + (1 - m.p_good) * lb)
        good = rng.random(M) < pg

        if not c.weather:
            theta = rng.beta(a, b + obs["attempts"], M)
            counts = np.tile([obs["attempts"], 0, 0], (M, 1))
            return theta, good, np.zeros(M, int), counts

        K = self.n_proposals
        theta = rng.beta(a, b, K)
        if not self.hidden:
            w_now = np.full(K, obs["weather"])
            counts = np.tile(obs["fail_weather"], (K, 1))
        else:
            w_now, fail_w = self._ffbs(obs, K)
            counts = np.stack([(fail_w == v).sum(1) for v in range(3)], axis=1)
        logw = sum(counts[:, v] * np.log1p(-self.ms[v] * theta) for v in range(3))
        p = np.exp(logw - logw.max())
        idx = rng.choice(K, size=M, p=p / p.sum())
        return theta[idx], good, w_now[idx], counts[idx]

    def _ffbs(self, obs, K):
        """Forward-filter / backward-sample the period weathers from CHECK_WEATHER readings.
        Returns (weather now, weather at each failure time on this fruit), K samples each."""
        c, rng = self.cfg, self.rng
        p, acc = c.weather_period, c.weather_sens_acc
        now = obs["elapsed"] // p
        alpha = np.empty((now + 1, 3))
        reads = {}
        for e, r in obs.get("weather_readings", ()):
            reads.setdefault(e // p, []).append(r)
        f = np.asarray(c.weather_init, dtype=float)
        for k in range(now + 1):
            if k:
                f = f @ self.P
            for r in reads.get(k, ()):
                like = np.full(3, (1 - acc) / 2)
                like[r] = acc
                f = f * like
            s = f.sum()
            f = f / s if s > 0 else np.full(3, 1 / 3)
            alpha[k] = f
        periods = sorted({e // p for e in self.fail_times})
        lo = min(periods, default=now)
        w = np.empty((now - lo + 1, K), int)
        w[-1] = (rng.random(K)[:, None] > np.cumsum(alpha[now])[None, :]).sum(1)
        for k in range(now - 1, lo - 1, -1):
            probs = alpha[k][None, :] * self.P[:, w[k - lo + 1]].T
            probs /= probs.sum(1, keepdims=True)
            w[k - lo] = (rng.random(K)[:, None] > np.cumsum(probs, 1)).sum(1)
        w = np.minimum(w, 2)
        fail_w = np.stack([w[e // p - lo] for e in self.fail_times], axis=1) if self.fail_times \
            else np.zeros((K, 0), int)
        return w[-1], fail_w

    # ---------------- generative model (mirrors HarvestEnv.step, battery in integer units)
    def _pg(self, g, x):
        """P(good | g good and x bad readings) under the planner's model."""
        key = (g, x)
        if key not in self._pg_cache:
            m = self.model
            lg, lb = m.sens_tp ** g * (1 - m.sens_tp) ** x, m.sens_fp ** g * (1 - m.sens_fp) ** x
            self._pg_cache[key] = m.p_good * lg / (m.p_good * lg + (1 - m.p_good) * lb)
        return self._pg_cache[key]

    def _valid(self, s):
        c, t = self.cfg, s[4]
        acts = [a for a in self._enabled if action_duration(c, a, self._d) <= t]
        if s[9] + s[10] >= self.max_reads:
            acts = [a for a in acts if a != Action.CHECK]
        return acts

    def _step(self, s, a):
        """s = [theta, believed w, true w, elapsed, t, b, k0, k1, k2, g, x], where k_v counts
        this fruit's failures by BELIEVED weather (pi*_obs table coordinates; the dynamics
        use theta, the true weather and the total). Returns (reward, obs, leaf), leaf None
        while still on this fruit, else the continuation value."""
        c, u, d = self.cfg, self.u, self._d
        r, dur, leave, o = 0.0, 0, False, None
        w = s[2]
        b = s[5]
        if a == Action.HARVEST:
            dur += c.harvest_time[d]
            b -= u[("harvest", d)]
            if b > 0:
                if self.rng.random() < self.ms[w] * s[0]:
                    pg = self._pg(s[9], s[10])          # quality is Rao-Blackwellised
                    r += pg * c.r_good + (1 - pg) * c.r_bad
                    leave, o = True, 0
                else:
                    s[6 + s[1]] += 1
                    k = s[6] + s[7] + s[8]
                    if self.rng.random() < min(1.0, c.damage_base[d] * self.md[w] * k):
                        r += c.r_damage
                        leave, o = True, 1
                    elif c.max_attempts is not None and k >= c.max_attempts:
                        leave, o = True, 2
                    else:
                        o = 3
        elif a == Action.SKIP:
            leave = True
        elif a == Action.CHECK:
            dur += c.check_time
            b -= u["sensor"]
            if b > 0:
                pg = self._pg(s[9], s[10])
                pr = pg * self.model.sens_tp + (1 - pg) * self.model.sens_fp
                o = bool(self.rng.random() < pr)
                if o:
                    s[9] += 1
                else:
                    s[10] += 1
        elif a == Action.RECHARGE:
            dur += c.recharge_time
            b = min(u["full"], b + u["recharge"])
        elif a == Action.CHECK_WEATHER:
            dur += c.weather_check_time
            b -= u["weather_check"]
            if b > 0:
                acc = c.weather_sens_acc
                if self.rng.random() < acc:
                    o = w
                else:
                    others = [v for v in range(3) if v != w]
                    o = others[int(self.rng.random() * 2)]
                s[1] = o
        elif a == Action.WAIT:
            dur += c.wait_time
        if leave and b > 0:
            dur += c.move_time
            b -= u["move"]
        if c.weather:
            p = c.weather_period
            for _ in range((s[3] + dur) // p - s[3] // p):
                w = int(np.searchsorted(self.cumP[w], self.rng.random(), side="right"))
                w = min(w, 2)
        if not self.hidden:
            s[1] = w
        s[2], s[3], s[4], s[5] = w, s[3] + dur, s[4] - dur, b
        if b <= 0:
            return r + c.r_dead, o, 0.0
        if b < u["low"]:
            r += c.r_low * dur
        if leave:
            return r, o, float(self._Wprev[s[4], b, w if c.weather else 0])
        if not self._valid(s):
            return r, o, 0.0
        return r, o, None

    def _rollout(self, s):
        total = 0.0
        while True:
            a = self._table(s)
            r, _, leaf = self._step(s, a)
            total += r
            if leaf is not None:
                return total + leaf

    def _table(self, s):
        fails = (s[6], s[7], s[8]) if self.cfg.weather else (s[6],)
        j = self.mdp.index.get((self._d, fails, s[9], s[10]))
        valid = self._valid(s)
        if j is None:
            return Action.SKIP if Action.SKIP in valid else valid[0]
        a = Action(int(self.tables.acts[s[4], j, s[5], s[1]]))
        return a if a in valid else (Action.SKIP if Action.SKIP in valid else valid[0])

    def _simulate(self, s, h):
        node = self._tree.get(h)
        if node is None:
            acts = self._valid(s)
            self._tree[h] = [0, {a: [0, 0.0] for a in acts}]
            return self._rollout(s)
        node[0] += 1
        logn = math.log(node[0])
        best, best_a = -math.inf, None
        for a, (na, qa) in node[1].items():
            score = math.inf if na == 0 else qa + self.c_ucb * math.sqrt(logn / na)
            if score > best:
                best, best_a = score, a
        a = best_a
        r, o, leaf = self._step(s, a)
        total = r + (leaf if leaf is not None else self._simulate(s, h + ((a, o),)))
        st = node[1][a]
        st[0] += 1
        st[1] += (total - st[1]) / st[0]
        if self.backup == "max":     # best action's estimate (optimistic for deep subtrees)
            return max(q for na, q in node[1].values() if na)
        return total                 # standard POMCP: the sampled return

    # ---------------- policy interface
    def _root_states(self, obs, M):
        """M root states (see _step) sampled from the belief."""
        w_bel, fails = self._observe(obs)
        c = self.cfg
        self._d = obs["difficulty"]
        self._Wprev = self.mdp.W[obs["fruits_left"] - 1]
        theta, _, w_now, _ = self._particles(obs, M)
        g = sum(bool(r) for r in obs["readings"])
        x = len(obs["readings"]) - g
        b = self.mdp.battery_index(obs["battery"])
        e = obs.get("elapsed", c.session_time - obs["time_left"])
        k = tuple(fails) + (0,) * (3 - len(fails))
        return [[float(theta[i]), w_bel, int(w_now[i]), e, obs["time_left"], b, *k, g, x]
                for i in range(M)], (w_bel, fails)

    def act(self, obs, valid):
        states, _ = self._root_states(obs, self.n_sims)
        if len(valid) == 1:
            return valid[0]
        self._tree = {}
        for s in states:
            self._simulate(s, ())
        root = self._tree[()][1]
        return max((a for a in root if a in valid), key=lambda a: (root[a][1], root[a][0]))


class RolloutPolicy(POMCPPolicy):
    """One-step lookahead on the plug-in policy (rollout policy improvement).

    For each valid action, average [reward + plug-in rollout] over n_sims belief samples,
    using the SAME sample and random numbers for every action (common random numbers), so
    near-ties between actions are resolved precisely. In expectation it is at least as good
    as the plug-in policy it rolls out (up to Monte Carlo error)."""

    def act(self, obs, valid):
        states, (w_bel, fails) = self._root_states(obs, self.n_sims)
        if len(valid) == 1:
            return valid[0]
        base = self.table_action(obs, w_bel, fails)
        cands = [a for a in self._valid(states[0]) if a in valid]
        if base in cands:                       # ties go to the base policy
            cands.remove(base)
            cands.insert(0, base)
        seeds = self.rng.integers(2 ** 63, size=len(states))
        main_rng, q = self.rng, np.zeros(len(cands))
        try:
            for s0, seed in zip(states, seeds):
                for j, a in enumerate(cands):
                    self.rng = np.random.default_rng(int(seed))
                    s = list(s0)
                    r, _, leaf = self._step(s, a)
                    q[j] += r + (leaf if leaf is not None else self._rollout(s))
        finally:
            self.rng = main_rng
        return cands[int(np.argmax(q))]


def hidden_weather_factories(cfg: Config, mdp, n_sims=1000, c_ucb=1.0, rollout_sims=100):
    """name -> factory with .batch, for the plug-in and POMCP policies (mdp solves
    observed_twin(cfg))."""
    if mdp.cfg != observed_twin(cfg):
        raise ValueError("mdp must be solved for observed_twin(cfg)")

    class _Factory:
        def __init__(self, make, name):
            self.make, self.name = make, name

        def __call__(self, cfg):
            raise RuntimeError("run through evaluate() (lockstep batch)")

        def batch(self, cfg, scenarios, n_log=0):
            n_max = max(len(generate_field(cfg, sc.field_seed)) for sc in scenarios)
            mdp.solve(n_max, keep_actions=True)

            def job(chunk):
                tables = _Tables(mdp)

                def make_policy(sc):
                    pol = self.make(cfg, tables)
                    pol.reset(np.random.default_rng(sc.policy_seed))
                    return pol
                return run_lockstep(cfg, chunk, make_policy, tables.load, n_log)
            return parallel_chunks(job, scenarios)

    out = {"pi*_obs plug-in (ML weather)": _Factory(lambda c, t: PluginPolicy(c, t), "plug-in")}
    if cfg.weather and not cfg.weather_observed:
        out["pi*_obs plug-in, check weather/10"] = _Factory(
            lambda c, t: PluginPolicy(c, t, check_every=10), "plug-in/10")
    out["POMCP"] = _Factory(lambda c, t: POMCPPolicy(c, t, n_sims=n_sims, c_ucb=c_ucb), "POMCP")
    out["rollout (plug-in base, CRN)"] = _Factory(
        lambda c, t: RolloutPolicy(c, t, n_sims=rollout_sims), "rollout")
    return out
