# Paper Draft

Draft text for the sections whose content is final. Structure and remaining sections are in
`PAPER_OUTLINE.md`. All numbers come from commit `96e5699` (clean tree); see `CHANGELOG.md` for
the run folders.

---

## 3. Problem formulation

A robot works through a field of fruit in a fixed order, for a session of T = 200 time units.
For each fruit it decides whether to check the fruit's quality, try to pick it, or move on.
It also has to manage its battery. Two things about each fruit are hidden: whether it is good
or rotten, and how likely a pick is to succeed. In the weather variants, a third quantity, the
weather, changes the odds over time and may also be hidden.

**Field.** There are 20 plants. Each has max(1, Poisson(5)) fruits, about 100 in total. Each
fruit is independently:
- hard with probability p_hard = 0.4 (otherwise easy);
- good with probability p_good = 0.6;
- given a success probability θ ~ Beta(8, 2) if easy, Beta(3, 5) if hard.

**State.** s = (n, t, b, d, k, q, θ, w):
- n: fruits left, including the current one;
- t: time left;
- b: battery, a fraction in [0, 1];
- d: the current fruit's difficulty (observed);
- k: failed picks so far on this fruit (observed);
- q: the fruit's quality, good or bad (hidden);
- θ: its success probability (hidden);
- w: the weather, one of normal / rain / heat (observed, hidden, or switched off, depending on
  the setting).

**Actions.**

| Action | Time | Battery | Effect |
|---|---|---|---|
| HARVEST | 1 (easy) / 2 (hard) | 0.02 / 0.06 | Succeeds w.p. m_w·θ. Success: +2 if good, −1 if rotten, then move on. Failure: k ← k+1, and the plant is damaged w.p. min(1, δ_d·μ_w·k) (−2, then move on). |
| CHECK | 1 | 0.005 | Quality reading: says "good" w.p. 0.85 if good, 0.15 if rotten. |
| SKIP | — | — | Move on. |
| RECHARGE | 10 | +0.30 (capped at 1) | — |
| CHECK_WEATHER* | 1 | 0.005 | Reveals the current weather (hidden-weather setting). |
| WAIT* | 1 | 0 | Do nothing. |

\* weather settings only. Moving to the next fruit always costs 1 time unit and 0.005 battery.
The damage rates are δ_easy = 0.05 and δ_hard = 0.10.

**Weather.** A Markov chain that steps every 10 time units, starting in normal weather:

| from \ to | normal | rain | heat |
|---|---|---|---|
| normal | 0.7 | 0.2 | 0.1 |
| rain | 0.4 | 0.6 | 0 |
| heat | 0.4 | 0 | 0.6 |

It multiplies the success probability by m_w = 1 / 0.6 / 0.85 and the damage probability by
μ_w = 1 / 1.5 / 1. The weather path depends only on the clock, not on what the robot does.

**Rewards.**
- Fruit: +2 for a good fruit picked, −1 for a rotten one, −2 for a damaged plant.
- Low battery: −2 per time unit spent below 10% battery.
- Empty battery: −10, and the session ends.

The session also ends when time or fruit runs out. Results are scored on undiscounted total
reward. Planners may discount by γ per time unit, so an action of duration τ is discounted by
γ^τ (studied in §6.3).

**Observations.**
- The robot sees n, t, b, d, k, and every sensor reading and pick outcome on the current fruit.
- It never sees q or θ directly.
- With observed weather it sees w at every step. With hidden weather it sees w only by
  spending a CHECK_WEATHER.

**Belief.** Fruits are drawn independently, so nothing learned about one fruit says anything
about the next. The belief over the hidden part of the current fruit is therefore summarised by:
- (d, g, x): difficulty, and the number of "good" and "bad" readings. This gives
  P(good | g, x) by Bayes' rule.
- (d, k_normal, k_rain, k_heat): failures counted by the weather they happened in. This gives
  the posterior on θ:

  p(θ | k) ∝ θ^{a−1} (1−θ)^{b−1} ∏_w (1 − m_w θ)^{k_w}

  Its mean is a ratio of polynomial moments of the Beta prior, so we compute it exactly.

With hidden weather the belief also includes a filtered distribution over w, and θ and w
become coupled. That breaks the finite summary above, which is why §4.5 needs approximate
methods.

**Table 1** (parameters): the values above. Source of truth: `harvest/config.py`.

---

## 4.4 Pseudocode: exact belief-MDP solver π*

π* is optimal when the weather is off or observed. The belief state is

  (n, t, b, w, ν)

- b is the battery in integer units of 0.005 (full = 200).
- ν is a node (d, k⃗, g, x) of the current fruit's belief.
- Each node stores, for a pick: the success probability p_s(ν, w); the damage probability
  p_d(ν, w); the expected reward of a successful pick, r̄(ν); and its successor nodes.

W_n(t, b, w) is the value of starting a fresh fruit with n fruits left. Because fruits are
independent, the solver works one fruit at a time and stores only W_n and the action tables.

```
Input:  model (Beta priors, p_good, p_hard, sensor), caps on readings and failures, γ
Output: W_n(t, b, w) for n = 0..N, and π_n(t, ν, b, w)

W_0 ≡ 0
for n = 1..N:                                   # one backward sweep per fruit
    for t = 1..T:                               # increasing time left
        for all (ν, b, w) at once (vectorised):
            # Leave(τ, c) = value of moving on after τ time and c battery units
            Leave(τ, c) = R_low(b−c, τ) + γ^τ · E_{w'|w,τ}[ W_{n−1}(t−τ, b−c, w') ]
            # Stay(ν', τ, c) = value of continuing at node ν' of this fruit
            Stay(ν', τ, c) = R_low(b−c, τ) + γ^τ · E_{w'|w,τ}[ V_n(t−τ, ν', b−c, w') ]

            Q[SKIP]     = Leave(τ_move, c_move)
            Q[CHECK]    = Σ_{r ∈ {good, bad}} P(r | ν) · Stay(ν + r, τ_check, c_sensor)
            Q[RECHARGE] = Stay(ν, τ_recharge, −c_recharge)          # battery capped at full
            Q[WAIT]     = Stay(ν, τ_wait, 0)                        # weather settings only
            Q[HARVEST]  = p_s · ( r̄(ν) + L )
                        + (1 − p_s) · ( p_d · (r_damage + L) + (1 − p_d) · F )
                where L = Leave(τ_h + τ_move, c_h + c_move)
                      F = Stay(ν + failure in w, τ_h, c_h), or L at the failure cap
            (any action that empties the battery is valued r_dead; any action that does
             not fit in t is excluded)

            V_n(t, ν, b, w) = max_a Q[a];   π_n(t, ν, b, w) = argmax_a Q[a]
        W_n(t, b, w) = (1 − p_hard) · V_n(t, ν_easy, b, w) + p_hard · V_n(t, ν_hard, b, w)
```

**Cost.**
- Time: O(N · T · |ν| · B · |W| · |A|).
- Memory: V_n is kept only in a ring buffer over the longest action duration, and π_n is
  stored compressed.
- At T = 200 with about 100 fruits: about 2.5 min without weather (450 nodes), and about 1 h
  with observed weather (1008 nodes).

**Validation.**
- On small instances it matches a brute-force expectimax over the full belief tree exactly.
- At full size its predicted value matches the simulated mean: 47.87 vs 47.84 without
  weather, 44.03 vs 44.06 with observed weather.

---

## 5. Experimental setup

**Scenarios.** Every policy is evaluated on the same 1000 scenarios (seed 0). A scenario fixes
two things:
- the field: the fruits, each one's quality and θ;
- one random stream of pick and sensor outcomes. Two policies that take the same action in the
  same situation see the same result.

We therefore report paired differences between policies, with 95% confidence intervals. Pairing
removes most field-to-field variation: a typical paired CI is ±0.2–0.4, against ±0.5 for a
single policy's mean. The POMCP study uses the first 200 scenarios because the search is slow.

**Settings.**

| Setting | Weather | Actions |
|---|---|---|
| No weather | off | HARVEST, CHECK, SKIP, RECHARGE |
| Weather observed | Markov chain, seen every step | + WAIT |
| Weather hidden | Markov chain, seen only by checking | + WAIT, CHECK_WEATHER |

**Policies.**
- Heuristics (§4.2): random, greedy, threshold (with / without sensor, strict), and
  rate-based (plain, picky, check weather every 10, wait out bad weather).
- π* (§4.4), with ablations: no sensor, no WAIT.
- Hidden weather (§4.5): plug-in, one-step rollout (100 simulations per action), POMCP (1000
  simulations, c = 1).
- The hindsight oracle (§4.3), as the upper bound.
- The heuristics use the agent prior Beta(4, 1) / Beta(2, 3) on θ. π* plans with the true
  model, except in the misspecification study (§6.4).

**Planner caps.** π* limits each fruit to 4 readings (no weather), or 2 readings and 6
failures (with weather). Each cap was raised until the value stopped changing. The chosen caps
are within about 0.001 of the next cap up without weather, and within about 0.01 with weather.
A cap of 1 reading with weather is too tight: it loses 0.66 when time is plentiful.

**Metrics.**
- Mean undiscounted reward per session.
- Gap A = oracle − π*, the cost of not knowing.
- Gap B = π* − best heuristic, the cost of not planning.
- Behaviour counts: good / rotten fruit picked, damage, checks, recharges.

**Reproducibility.**
- Each run writes `results/<study>_<stamp>/` with the config, git commit, dirty flag, seed,
  per-episode rows and summaries.
- Every reported run is from commit `96e5699` with a clean tree.
- Commands are in the README (`python -m harvest.experiments.planners {ladder,pomcp,gamma,misspec}`).

---

## 6. Results

Unless noted, every number is a mean over the same 1000 scenarios at T = 200. ± is a 95% CI,
and differences between policies are paired.

### 6.1 The ladder: where the shortfall comes from

**Table 2.** Best heuristic, best planner and hindsight oracle per setting.
Share of B = gap B / (gap A + gap B).

| Setting | Best heuristic (rate) | Best planner | Oracle | Gap B (planning) | Gap A (not knowing) | Share of B |
|---|---|---|---|---|---|---|
| No weather | 40.13 | π* 47.84 | 86.83 | 7.71 ± 0.21 | 38.99 ± 0.36 | 17% |
| Weather observed | 36.26 | π* 44.06 | 84.74 | 7.81 ± 0.28 | 40.68 ± 0.40 | 16% |
| Weather hidden | 36.26 | plug-in 43.03 | 84.74 | 6.77–7.81 | 40.68–41.72 | 14–16% |

**Figure 1:** `results/figures/ladder.png`.

**Both gaps are real, but they differ in size by a factor of five.**
- Planning (gap B) improves on the best rule by 19–22%: 7.7–7.8 points on a base of 36–40.
- That closes only about a sixth of the distance to perfect play.
- The other 39–42 points (gap A) are the cost of not knowing in advance. No policy can recover
  them.

This holds in all three settings. The weather lowers every robot's score by about 4 points
(π* 47.84 → 44.06, rate 40.13 → 36.25), but it leaves both gaps almost unchanged. For the
planner, weather acts as a uniform tax, not an opportunity.

**What the oracle knows.** Its advantage is visible in what it does. It picks 43.4 good fruit
and no rotten ones, never checks, and never wastes attempts on a fruit whose pick will fail.
π* picks 26.1 good and 3.1 rotten fruit and spends 53 time units checking.

**Hidden weather: bounding the gaps.** No exact planner exists here (§4.5), so we bound the
optimum from both sides:
- From below, by the plug-in policy (43.03).
- From above, by π* when the weather is observed (44.06). Seeing the weather for free can only
  help.

So the true gap B lies between 6.77 ± 0.30 and 7.81, and the true gap A between 40.68 and
41.72.

**Heuristic ranking.** The heuristics rank the same way in every setting:

rate > threshold (strict) > threshold > threshold without sensor > random > greedy

Greedy never skips a fruit. It damages plants, and its battery dies in 31% of sessions (score
−31 to −36).

### 6.2 Value of information

**Table 3.** What each piece of information, or each information action, is worth.

| Information | Measured as | Value (points per session) |
|---|---|---|
| Quality sensor, to π* | π* − π* without CHECK | 7.31 ± 0.46 |
| Quality sensor, to the threshold rule | threshold − threshold without sensor | 13.43 ± 0.52 |
| Seeing the weather for free | π* (observed) − plug-in (hidden) | ≤ 1.04 ± 0.17 |
| Checking the weather every 10 time units | plug-in with checks − plug-in | −3.33 ± 0.27 |
| Option to WAIT | π* − π* without WAIT | 0.17 ± 0.09 |
| Perfect information (gap A) | oracle − π* | 38.99 – 40.68 |

**The sensor is the information that matters.** Without CHECK, π* picks 21.2 rotten fruit per
session instead of 3.1, and loses 7.3 points, about as much as gap B. In fact π* without a
sensor (40.53) roughly ties the rate rule with one (40.13): here, planning and sensing are
substitutes. Planning also makes the robot less dependent on the sensor. Losing the sensor
costs the threshold rule 13.4 points but π* only 7.3, because π* reallocates the time instead.

**Weather information is worth little.** A robot told the weather for free gains at most 1.04
points (about 2%) over one that just assumes the most likely weather. The robot's main
decisions (check easy fruit, pick what reads good, skip hard fruit) rarely change with the
weather. Paying 1 time unit per check, 19 checks per session, costs 3.3 points, more than the
whole 1.04 available. The rate rule's version loses 3.58 ± 0.23. WAIT is used about twice per
session and is worth 0.17.

### 6.3 Discount factor

**Table 4.** π* planned with discount γ per time unit, scored undiscounted. The discounted
column is the environment's metric (γ = 0.99).

| Planning γ | Reward vs γ = 1 | Discounted reward | Checks | Rotten picked |
|---|---|---|---|---|
| 1 | 47.84 (ref.) | 21.86 | 53.3 | 3.1 |
| 0.99 | −0.02 ± 0.05 | **21.88** | 52.8 | 3.2 |
| 0.98 | −0.14 ± 0.07 | 21.86 | 52.3 | 3.2 |
| 0.95 | −0.25 ± 0.07 | 21.85 | 51.9 | 3.2 |
| 0.9 | −3.42 ± 0.33 | 20.61 | 24.6 | 13.0 |

**Figure 2:** `results/figures/gamma.png`.

**Discounting only distorts this objective.** The session has a hard time limit, so the
finite-horizon problem is well defined with γ = 1, and γ = 1 is optimal for the undiscounted
score. γ = 0.99 is best on the discounted metric, as it must be, since that is the objective
it optimises. But the two objectives disagree by less than 0.05.

**Strong discounting breaks the planner.** At γ = 0.9 the effective horizon is about 10 time
units. A check costs time now and pays off later, so π* checks half as often and picks four
times as many rotten fruit. Even then it beats the rate rule (44.43 vs 40.13).

### 6.4 Robustness to a wrong model

π* is planned with a wrong belief, while the environment is unchanged. Each error is compared
with the same robot using the true model.

**Table 5.**

| Planner believes | π* reward | π* loss | Checks | Rotten picked | Rate-rule loss |
|---|---|---|---|---|---|
| (true model) | 47.84 | — | 53.3 | 3.1 | — |
| heuristics' prior on θ: Beta(4, 1) / Beta(2, 3) | 47.85 | 0.00 ± 0.04 | 53.3 | 3.1 | 0 |
| sensor 0.95 / 0.05 (overconfident) | 47.81 | −0.03 ± 0.06 | 53.0 | 3.1 | 0 |
| p_good = 0.4 (pessimistic) | 47.41 | −0.43 ± 0.10 | 55.6 | 2.8 | 0 |
| sensor 0.70 / 0.30 (underconfident) | 43.21 | −4.63 ± 0.41 | 13.3 | 17.9 | 0 |
| p_good = 0.8 (optimistic) | 41.25 | −6.59 ± 0.46 | 3.3 | 20.6 | 0 |

**Figure 3:** `results/figures/misspec.png`.

**π* tolerates errors that keep it checking.**
- A wrong prior on θ costs nothing. The two priors have similar means, and few decisions sit
  close enough to a cut-off for the difference to flip them.
- An overconfident sensor costs nothing.
- Pessimism about quality makes it check slightly more, and costs 0.4.

**Errors that make the sensor look worthless are costly.** An underconfident sensor, or
believing most fruit is good, makes checking look pointless. π* stops checking (13 and 3
checks per session) and picks 18–21 rotten fruit. This is the same failure as γ = 0.9 and
"no sensor" in §6.2: every large loss in this paper comes from giving up the sensor. Even the
worst case still beats the rate rule (41.25 vs 40.13).

**The rate rule is robust only because it is coarse.** Its decisions depend on the belief only
through one cut-off test (§4.2), and none of these errors move a fruit across it. The same
coarseness is why it cannot use a correct model either: it leaves the 7.7 points of gap B on
the table.

### 6.5 Behaviour: what π* does differently

**Figure 4:** `results/figures/policy_map.png` (`python -m harvest.experiments.policy_map --plot`).
It shows π*'s action by belief (difficulty, sensor history) and failures so far, at four
points in the session. No weather; 60 fruits left.

The rule π* learns is simple enough to state:
- **Easy fruit:** check first, and harvest a fruit that reads good. It keeps retrying such a
  fruit after failures, because the reward (+2) outweighs the growing damage risk.
- **Easy fruit that reads bad:** early in the session it takes a second reading, since time
  is plentiful and a false "bad" (15% of good fruit) is worth catching. Later it is skipped at
  once.
- **Hard fruit:** skipped unchecked. A hard fruit costs twice the time and battery, and has a
  lower success rate (mean θ 0.375 vs 0.8). The "hard, read good" row is never reached, since
  π* does not check hard fruit. It shows that even a good reading would earn only one attempt,
  and only at the start of the session.
- **Low battery (11%):** recharging is worth it only for an easy fruit that reads good;
  everything else is skipped.
- **Last 4 time units:** it harvests an easy fruit without checking. There is no time left to
  use the information.

Compared with the rate rule, π* checks less (53 vs 74 checks per session) and visits more
fruit (about 88 vs 74). It ends with 26.1 good fruit against 21.8.

### 6.6 Online search against the known optimum

Weather observed is the one weather setting where the optimum is known. We used it to measure
how much the online methods lose purely from search error. These runs use 200 scenarios, so
the CIs are wider.

**Table 6.** Rollout and POMCP vs exact solutions.

| Policy | Weather observed: reward | vs π* | Weather hidden: reward | vs plug-in | Checks (hidden) | Rotten picked (hidden) |
|---|---|---|---|---|---|---|
| π* (exact; weather observed) | 43.74 | — | — | — | 50.8* | 3.1* |
| plug-in | 43.74 | 0 (= π*) | 42.36 | — | 50.3 | 3.1 |
| one-step rollout (100 sims, CRN) | 42.10 | −1.64 | 41.02 | −1.34 | 47.5 | 4.1 |
| POMCP (1000 sims, c = 1) | 38.09 | −5.65 ± 0.99 | 35.59 | −6.76 ± 1.03 | 12.6 | 14.9 |
| rate rule | 35.69 | — | 35.70 | — | 71.5 | 2.5 |

\* weather observed. With the weather observed, POMCP makes 18.3 checks and picks 13.4 rotten fruit.

**Simulation-based search loses to the plug-in.**
- POMCP loses 5.7 points against the known optimum, and is no better than the rate rule when
  the weather is hidden.
- Rollout loses about 1.5 points, even though its base policy is the plug-in itself.

**Why: near-ties between CHECK and HARVEST.** The values of the two actions often differ by
only about 0.03. A Monte Carlo estimate from 1000 simulations cannot resolve that difference.
POMCP resolves the near-tie toward harvesting, so it checks a third as often as π* and picks
four times as many rotten fruit. Each mistake is small, but they happen on almost every fruit.

**The lesson for this problem.** The structure (independent fruits, a finite belief per fruit)
makes an exact solve affordable. The exact solution plus certainty equivalence for the weather
beats general-purpose online search by a wide margin.
