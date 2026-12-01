"""Exact belief-MDP planner (pi*): the Bayes-optimal policy for the robot's observations.

Why this is exact
-----------------
Fruits are i.i.d. (difficulty, quality, success chance theta), visited in a fixed order,
and their outcomes are independent of everything else. So what matters about the past is:

    fruits left n, time left t, battery b (integer units, see battery_units),
    weather w (observed weather only),
    and, for the current fruit: difficulty d, failures per weather type, and the
    numbers of "good" / "bad" sensor readings.

The current fruit's (failures, readings) is a sufficient statistic for its posterior:
P(good) is Bayes on the readings (sens_rho = 0), and theta's posterior is
Beta(a, b) * prod_w (1 - m_w theta)^{k_w}, whose predictive mean we compute exactly by
polynomial expansion. Future fruits only enter through

    W_n(t, b, w) = sum_d P(d) V_n(start node of d, t, b, w),

the value at the start of a fresh fruit with n fruits left. Every action takes >= 1 time
unit, so V at time t depends only on values at smaller t: one backward sweep over t per n,
vectorised over (belief node, battery, weather), solves the problem exactly.

The only truncations are caps on readings per fruit (max_reads) and, with weather, on
failures per fruit (max_fails). Without weather, failures are naturally bounded: once
damage_base * (k + 1) >= 1 a failure always damages the plant. Both caps restrict the
policy (the value is a lower bound on the uncapped optimum) and are checked by raising
them until the value stops changing (see tests and experiments/planners.py).

Model
-----
The planner plans with the TRUE generative model by default (Config.true_beta, p_good,
p_hard, sensor), not the heuristics' prior (Config.prior_beta). Every field of PlannerModel
can be overridden to study a misspecified planner.

Evaluation
----------
The optimal actions for every (n, node, t, b, w) are kept zlib-compressed (they are highly
regular, ~50x smaller). Episodes only ever move to smaller n, so `PlannerFactory.batch` runs
all scenarios in lockstep from the largest n down and decompresses each n's table once.
`PlannerPolicy.act` works on its own too (it caches the current n's table).
"""
from dataclasses import dataclass, replace
from itertools import product
import zlib
from math import ceil
from typing import Optional

import numpy as np

from .config import EASY, HARD, Config
from .env import Action
from .evaluate import parallel_chunks, run_lockstep
from .field import generate_field
from .policies.base import Policy
from .policies.baselines import battery_units

NEG = -1e18   # value of a disallowed action


@dataclass(frozen=True)
class PlannerModel:
    """What the planner believes about the world (defaults: the truth)."""
    beta: dict            # difficulty -> (a, b) prior on theta
    p_good: float
    p_hard: float
    sens_tp: float
    sens_fp: float

    @classmethod
    def truth(cls, cfg: Config, **overrides):
        m = cls(beta=dict(cfg.true_beta), p_good=cfg.p_good, p_hard=cfg.p_hard,
                sens_tp=cfg.sens_tp, sens_fp=cfg.sens_fp)
        return replace(m, **overrides)


def beta_mean_after_failures(a, b, fails):
    """E[theta | failures] for theta ~ Beta(a, b), where fails = [(m, k), ...] means k
    failures each with success probability m * theta. Exact: the m == 1 failures fold into b,
    the rest are expanded as a polynomial in theta and integrated against the Beta."""
    b = b + sum(k for m, k in fails if m == 1.0)
    poly = np.array([1.0])                     # coefficients of prod (1 - m theta)^k, low order first
    for m, k in fails:
        if m != 1.0:
            for _ in range(k):
                poly = np.convolve(poly, [1.0, -m])
    # E[theta^i] = prod_{j<i} (a + j) / (a + b + j)
    moments = np.cumprod(np.r_[1.0, [(a + j) / (a + b + j) for j in range(len(poly))]])
    return float(poly @ moments[1:len(poly) + 1] / (poly @ moments[:len(poly)]))


class BeliefMDP:
    """Backward-induction solver. See the module docstring."""

    def __init__(self, cfg: Config, model: PlannerModel = None, gamma=1.0,
                 max_reads=3, max_fails=None, use_check=True, use_wait=True):
        c = self.cfg = cfg
        if c.sens_rho != 0:
            raise NotImplementedError("planner assumes independent sensor readings (sens_rho=0)")
        if c.weather and not c.weather_observed:
            raise ValueError("exact planner needs observed weather (hidden weather: use POMCP)")
        self.model = model or PlannerModel.truth(cfg)
        self.gamma = gamma
        self.max_reads = max_reads if use_check else 0
        self.use_wait = use_wait and c.allow_wait
        self.unit, self.u = battery_units(c)
        self.B = self.u["full"]
        self.T = c.session_time

        # weather
        self.nw = 3 if c.weather else 1
        if c.weather:
            self.P = np.asarray(c.weather_P, dtype=float)
            self.m_succ = np.array([c.weather_success_mult[w] for w in range(3)])
            self.m_dmg = np.array([c.weather_damage_mult[w] for w in range(3)])
            self.w0 = np.asarray(c.weather_init, dtype=float)
        else:
            self.P = np.ones((1, 1))
            self.m_succ = self.m_dmg = np.ones(1)
            self.w0 = np.ones(1)
        self._Ppow = {0: np.eye(self.nw)}

        if max_fails is None and c.weather:
            max_fails = 6
        self.max_fails = max_fails
        self._build_nodes()
        self.W = {0: np.zeros((self.T + 1, self.B + 1, self.nw), dtype=np.float32)}
        self._A = {}

    # ------------------------------------------------------------------ nodes
    def _build_nodes(self):
        c, m = self.cfg, self.model
        R = self.max_reads
        self.nodes, self.index = [], {}
        self.groups = {}
        for d in (EASY, HARD):
            # natural bound: a failure at total k + 1 >= K always damages (any weather)
            K = ceil(1.0 / (c.damage_base[d] * self.m_dmg.min()) - 1e-12)
            kmax = K - 1
            if self.max_fails is not None:
                kmax = min(kmax, self.max_fails)
            if c.max_attempts is not None:
                kmax = min(kmax, c.max_attempts - 1)
            start = len(self.nodes)
            for fails in product(range(kmax + 1), repeat=self.nw):
                if sum(fails) > kmax:
                    continue
                for g in range(R + 1):
                    for x in range(R + 1 - g):
                        self.index[(d, fails, g, x)] = len(self.nodes)
                        self.nodes.append((d, fails, g, x))
            self.groups[d] = slice(start, len(self.nodes))
        J = len(self.nodes)
        nw = self.nw
        self.start = {d: self.index[(d, (0,) * nw, 0, 0)] for d in (EASY, HARD)}

        self.pg = np.empty(J)
        self.ps = np.empty((J, nw))              # P(success) of the next attempt in weather w
        self.pd = np.empty((J, nw))              # P(damage | failure) of the next attempt
        self.abandon = np.zeros((J, nw), bool)   # failure -> abandon (max_attempts)
        self.succ_fail = np.empty((J, nw), int)  # >= 0 node; -1 always leaves; -2 cap (no harvest)
        self.succ_good = np.full(J, -1)
        self.succ_bad = np.full(J, -1)
        for j, (d, fails, g, x) in enumerate(self.nodes):
            lg = m.sens_tp ** g * (1 - m.sens_tp) ** x
            lb = m.sens_fp ** g * (1 - m.sens_fp) ** x
            self.pg[j] = m.p_good * lg / (m.p_good * lg + (1 - m.p_good) * lb)
            a, b = m.beta[d]
            theta = beta_mean_after_failures(a, b, [(self.m_succ[w], k) for w, k in enumerate(fails)])
            k1 = sum(fails) + 1
            for w in range(nw):
                self.ps[j, w] = self.m_succ[w] * theta
                self.pd[j, w] = min(1.0, c.damage_base[d] * self.m_dmg[w] * k1)
                self.abandon[j, w] = c.max_attempts is not None and k1 >= c.max_attempts
                nxt = tuple(k + (v == w) for v, k in enumerate(fails))
                if self.pd[j, w] >= 1.0 or self.abandon[j, w]:
                    self.succ_fail[j, w] = -1
                else:
                    self.succ_fail[j, w] = self.index.get((d, nxt, g, x), -2)
            if g + x < self.max_reads:
                self.succ_good[j] = self.index[(d, fails, g + 1, x)]
                self.succ_bad[j] = self.index[(d, fails, g, x + 1)]
        self.q = self.pg * self.cfg.r_good + (1 - self.pg) * self.cfg.r_bad
        self.p_read_good = self.pg * self.model.sens_tp + (1 - self.pg) * self.model.sens_fp

    def node_of(self, obs):
        d = obs["difficulty"]
        if self.cfg.weather:
            fails = tuple(obs["fail_weather"])
        else:
            fails = (obs["attempts"],)
        g = sum(bool(r) for r in obs["readings"])
        return self.index[(d, fails, g, len(obs["readings"]) - g)]

    def battery_index(self, battery):
        b = battery / self.unit
        if abs(b - round(b)) > 1e-6:
            raise RuntimeError(f"battery {battery} is not a multiple of {self.unit}")
        return int(round(b))

    # ------------------------------------------------------------------ solve
    def _Pm(self, t, dur):
        """Weather transition matrix over an action of length dur starting with t left."""
        if not self.cfg.weather:
            return self._Ppow[0]
        e, p = self.T - t, self.cfg.weather_period
        k = (e + dur) // p - e // p
        if k not in self._Ppow:
            self._Ppow[k] = np.linalg.matrix_power(self.P, k)
        return self._Ppow[k]

    def solve(self, n_max, keep_actions=False):
        """Compute W_n for n = 1..n_max (W_n = value at the start of a fruit, n fruits left).
        keep_actions=True also keeps each n's optimal actions (zlib-compressed, ~50x smaller)."""
        for n in range(1, n_max + 1):
            if n not in self.W or (keep_actions and n not in self._A):
                self.W[n], acts = self.solve_fruit(n, store_actions=keep_actions)
                if keep_actions:
                    self._A[n] = (acts.shape, zlib.compress(acts.tobytes(), 1))
        return self

    def actions(self, n):
        """Optimal actions for the fruit with n fruits left: int8 array [t, node, b, w]."""
        if n in self._A:
            shape, z = self._A[n]
            return np.frombuffer(zlib.decompress(z), np.int8).reshape(shape)
        return self.solve_fruit(n, store_actions=True)[1]

    def value(self, n, w_dist=None):
        """Expected return at the start of a session with n fruits (full battery, all time)."""
        self.solve(n)
        w_dist = self.w0 if w_dist is None else w_dist
        return float(self.W[n][self.T, self.B] @ w_dist)

    def solve_fruit(self, n, store_actions=False):
        """One backward sweep over t for the fruit with n fruits left.
        Returns (W_n, actions) with actions[t, node, b, w] (int8 Action) or None."""
        if n - 1 not in self.W:
            self.solve(n - 1)
        c, u, g = self.cfg, self.u, self.gamma
        T, B, nw, J = self.T, self.B, self.nw, len(self.nodes)
        Wprev = self.W[n - 1].astype(np.float64)
        bidx = np.arange(B + 1)
        wr = np.arange(nw)
        durs = dict(skip=c.move_time, check=c.check_time, recharge=c.recharge_time,
                    wait=c.wait_time)
        maxdur = max(max(c.harvest_time.values()) + c.move_time, *durs.values())
        ring = np.zeros((maxdur + 1, J, B + 1, nw))
        acts = np.zeros((T + 1, J, B + 1, nw), np.int8) if store_actions else None
        Wn = np.zeros((T + 1, B + 1, nw), np.float32)
        low_u = u["low"]

        def after(b2, dur):
            """(alive mask, immediate low-battery penalty) for battery b2 after an action."""
            alive = b2 >= 1
            return alive, np.where(alive & (b2 < low_u), c.r_low * dur, 0.0)

        def leave(t, dur, cost):
            """Value over (b, w) of leaving the fruit: cost battery, dur time, then W_{n-1}."""
            b2 = bidx - cost
            alive, pen = after(b2, dur)
            nxt = Wprev[t - dur] @ self._Pm(t, dur).T            # (b, w): E over next weather
            return np.where(alive[:, None], pen[:, None] + g ** dur * nxt[np.clip(b2, 0, B)], c.r_dead)

        def stay(t, dur):
            """E over next weather of the in-fruit values at t - dur: (node, b, w)."""
            if dur not in cache:
                X = ring[(t - dur) % (maxdur + 1)]
                cache[dur] = X if nw == 1 else X @ self._Pm(t, dur).T
            return cache[dur]

        pH = self.model.p_hard
        for t in range(1, T + 1):
            cache = {}
            V = np.full((J, B + 1, nw), NEG)
            best = np.zeros((J, B + 1, nw), np.int8)

            def consider(action, Qa, sel=slice(None)):
                """Fold action into the running max (ties keep the earlier action)."""
                better = Qa > V[sel]
                V[sel] = np.where(better, Qa, V[sel])
                best[sel] = np.where(better, np.int8(action), best[sel])

            # HARVEST
            for d in (EASY, HARD):
                ht, sl = c.harvest_time[d], self.groups[d]
                if ht + c.move_time > t:
                    continue
                b1 = bidx - u[("harvest", d)]
                alive1, pen1 = after(b1, ht)
                LV = leave(t, ht + c.move_time, u[("harvest", d)] + u["move"])[None]     # (1, b, w)
                ps, pd, sf = self.ps[sl][:, None, :], self.pd[sl][:, None, :], self.succ_fail[sl]
                S = stay(t, ht)[np.maximum(sf, 0)[:, None, :], np.clip(b1, 0, B)[None, :, None],
                                wr[None, None, :]]
                S = pen1[None, :, None] + g ** ht * S
                fail_stay = np.where(self.abandon[sl][:, None, :], LV, S)
                fail = pd * (c.r_damage + LV) + (1 - pd) * fail_stay
                val = ps * (self.q[sl][:, None, None] + LV) + (1 - ps) * fail
                val = np.where(alive1[None, :, None], val, c.r_dead)
                consider(Action.HARVEST, np.where((sf == -2)[:, None, :], NEG, val), sl)

            # SKIP
            if c.move_time <= t:
                consider(Action.SKIP, leave(t, c.move_time, u["move"])[None])

            # CHECK
            if self.max_reads and c.check_time <= t:
                ok = np.flatnonzero(self.succ_good >= 0)
                b1 = bidx - u["sensor"]
                alive1, pen1 = after(b1, c.check_time)
                S = stay(t, c.check_time)
                bc = np.clip(b1, 0, B)
                pr = self.p_read_good[ok][:, None, None]
                val = pen1[None, :, None] + g ** c.check_time * (
                    pr * S[self.succ_good[ok]][:, bc] + (1 - pr) * S[self.succ_bad[ok]][:, bc])
                consider(Action.CHECK, np.where(alive1[None, :, None], val, c.r_dead), ok)

            # RECHARGE
            if c.recharge_time <= t:
                b1 = np.minimum(B, bidx + u["recharge"])
                _, pen1 = after(b1, c.recharge_time)
                consider(Action.RECHARGE,
                         pen1[None, :, None] + g ** c.recharge_time * stay(t, c.recharge_time)[:, b1])

            # WAIT
            if self.use_wait and c.wait_time <= t:
                _, pen1 = after(bidx, c.wait_time)
                consider(Action.WAIT, pen1[None, :, None] + g ** c.wait_time * stay(t, c.wait_time))

            V[V <= NEG / 2] = 0.0                     # no action fits: episode over
            V[:, 0] = 0.0                             # battery 0 is terminal (never queried)
            ring[t % (maxdur + 1)] = V
            if acts is not None:
                acts[t] = best
            Wn[t] = (1 - pH) * V[self.start[EASY]] + pH * V[self.start[HARD]]
        return Wn, acts


# ---------------------------------------------------------------------- policy
class PlannerPolicy(Policy):
    """Acts optimally under the planner's model. Usually run through PlannerFactory.batch."""

    def __init__(self, cfg, mdp: BeliefMDP, name="pi*"):
        super().__init__(cfg)
        self.mdp, self.name = mdp, name
        self._n, self._acts = None, None

    def set_actions(self, n, acts):
        self._n, self._acts = n, acts

    def act(self, obs, valid):
        n = obs["fruits_left"]
        if n != self._n:
            self.set_actions(n, self.mdp.actions(n))
        w = obs.get("weather") or 0
        a = Action(int(self._acts[obs["time_left"], self.mdp.node_of(obs),
                                  self.mdp.battery_index(obs["battery"]), w]))
        if a not in valid:
            raise RuntimeError(f"planner chose invalid {a.name} for {obs}")
        return a


class PlannerFactory:
    """Policy factory for evaluate(): solves once, then evaluates all scenarios in lockstep."""

    def __init__(self, mdp: BeliefMDP, name="pi*"):
        self.mdp, self.name = mdp, name

    def __call__(self, cfg):
        return PlannerPolicy(cfg, self.mdp, self.name)

    def batch(self, cfg, scenarios, n_log=0):
        if cfg != self.mdp.cfg:
            raise ValueError("planner and environment must use the same Config")
        n_max = max(len(generate_field(cfg, sc.field_seed)) for sc in scenarios)
        self.mdp.solve(n_max, keep_actions=True)
        policy = self(cfg)

        def job(chunk):
            return run_lockstep(cfg, chunk, lambda sc: policy,
                                lambda n: policy.set_actions(n, self.mdp.actions(n)), n_log)
        return parallel_chunks(job, scenarios)

    def predicted(self, scenarios, cfg=None):
        """Model-predicted mean return: average of the exact expected return over fields with
        each scenario's fruit count (matches the simulated mean in expectation)."""
        cfg = cfg or self.mdp.cfg
        ns = [len(generate_field(cfg, sc.field_seed)) for sc in scenarios]
        return float(np.mean([self.mdp.value(n) for n in ns]))
