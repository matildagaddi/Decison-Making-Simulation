# Paper Draft

Draft text for the paper (abstract, §1–§8, references). Structure and remaining sections are in
`PAPER_OUTLINE.md`. All numbers come from commit `96e5699` (clean tree); see `CHANGELOG.md` for
the run folders.

---

## Abstract

Harvesting robots work under a time limit and a finite battery, and they cannot see fruit
quality or the chance that a pick will succeed. They are usually run by simple rules, so it
is rarely known how far those rules are from optimal, or why. We model single-robot
harvesting as a POMDP with hidden fruit quality, hidden success probabilities and Markov
weather. We then rank policies on a ladder: simple heuristics, the exact optimal POMDP policy
π*, and a hindsight oracle that knows every outcome in advance. Because fruit are
independent, π* can be computed exactly at full scale by backward induction over a compact
belief MDP. With hidden weather we bound the optimum between a certainty-equivalent plug-in
policy and the observed-weather solution. In 1000 shared scenarios across three weather
settings, optimal planning beats the best rule by 6.8–7.8 points per session (19–22%).
Perfect knowledge would add another 39–42 points. Most of the distance to perfect play is therefore missing
information, which no planner can recover. π*'s advantage comes mainly from using the
quality sensor more selectively. Every large loss we measure (no sensor, heavy discounting,
or a model that undervalues the sensor) comes from a robot that stops checking quality.
Weather information is worth at most 1 point. General-purpose online search does worse than the
exact solve. Where the optimum is known (weather observed), POMCP loses 5.7 points to it and
one-step rollout 1.6. With the weather hidden, both also trail the plug-in. They cannot
resolve near-ties between checking and harvesting. For this task, better sensing pays more than better
planning, and planning pays mostly by making better use of the sensor.

---

## 1. Introduction

**The setting.** A harvesting robot in the field works under hard limits. It has a fixed
session and a finite battery. It cannot be sure what it is looking at. A fruit may look ripe
and be rotten. A pick may fail, and each failure risks damaging the plant. Conditions such as
rain change the odds, and the robot may not know the current conditions without stopping to
check. Every action spends time and battery that could have gone to another fruit.
(Bac et al., 2014; Kootstra et al., 2021)

**The question.** Deployed systems handle these trade-offs with simple rules: harvest if the
fruit looks good enough, give up after a few failures, recharge below some level. Such rules
are easy to build and easy to trust, but it is rarely known how far they are from the best
possible behaviour. Even when a rule does well, it is unclear where the remaining shortfall
comes from:
- from the rule itself, which could be fixed with better planning;
- or from what the robot cannot see, which no planner can fix.

Which of the two it is decides where to invest: in a smarter planner, or in better sensing.

**The ladder.** We answer it with a three-rung ladder of policies, all evaluated on the same
fields with the same luck:

| Rung | What it is | The gap below it |
|---|---|---|
| Hindsight oracle | knows every outcome in advance; an upper bound no robot can reach | gap A: the cost of not knowing |
| Optimal policy π* | the best possible decisions given what the robot actually observes | gap B: the cost of using a simple rule |
| Best heuristic | the best of several simple rules | |

**The model.** We model the task as a POMDP:
- Each fruit has a hidden quality and a hidden success probability.
- A noisy sensor reads quality at a cost.
- The weather follows a Markov chain and is either visible to the robot or hidden.

Fruit are independent, so the belief can be summarised one fruit at a time. That makes π*
computable exactly at full scale by backward induction over a belief MDP. With hidden weather
no exact solution is available, so we bound π* between an observed-weather upper bound and a
certainty-equivalent plug-in policy. We also compare both against POMCP and rollout.

**The finding.**
- Planning matters: π* beats the best rule by 7.7–7.8 points per session, or 19–22%.
- But most of the distance to perfect play, 39–42 points, is the cost of not knowing.
- What π* gains, it gains mainly by using the quality sensor more selectively. Every large
  loss we observe comes from a robot that gives up on the sensor.

**Contributions.**
1. A POMDP model of single-robot harvesting with a time limit, a battery and hidden
   quality, success probability and weather, implemented as a reproducible simulator.
2. An exact solver for the belief MDP when the weather is observed. It was validated against
   brute-force search, and its predicted value matches simulation (47.87 vs 47.84).
3. A hindsight oracle that bounds every policy on every scenario, computed exactly by a
   vectorised DP.
4. The ladder itself: the split of the shortfall into gap B (planning) and gap A (not knowing)
   in three weather settings, with paired 95% confidence intervals.
5. Studies built on the exact optimum:
   - the value of information (the quality sensor, weather information, waiting);
   - the effect of planning with a discount factor when scoring is undiscounted;
   - robustness to a wrong model;
   - the search error of POMCP and rollout, measured against a known optimum.

**Roadmap.**
- §2 reviews related work.
- §3 defines the problem.
- §4 describes the beliefs, the heuristics, the oracle, π* and the hidden-weather methods.
- §5 gives the experimental setup.
- §6 reports the results.
- §7 discusses what they mean and where they stop.
- §8 concludes.

## 2. Related work

**Harvesting robots.**
- **Success rates are low.** Bac et al. (2014) reviewed 50 harvesting robots for high-value
  crops. The average harvest success was 66%, the average cycle time 33 s, and none had been
  commercialised.
- **Uncertainty is the core difficulty.** Kootstra et al. (2021) name high variation and
  incomplete information, alongside safety, as the main obstacles to selective harvesting.
- **Real systems are slow and unreliable.** The SWEEPER sweet-pepper robot (Arad et al., 2020)
  averaged 24 s per cycle. Its success rate was 61% under the best crop conditions and 18%
  under current ones.

These numbers motivate our model: picks fail often, failures are costly, and time per fruit
is the binding constraint. Most of this literature is about perception and manipulation. We
take those capabilities as given, summarised by a success probability and a noisy sensor, and
study the decisions made on top of them.

**Decision-making for harvesting.** Closer to our question:
- Kurtser and Edan (2020) plan the sequence of sensing and harvesting actions as a travelling
  salesman problem. They weigh the cost of each action against travel time.
- Kurtser and Edan (2018) decide online whether to take a second camera viewpoint, using a
  heuristic that predicts how many extra fruit it would reveal.
- van Essen et al. (2022) take an extra viewpoint for maturity classification only when the
  expected economic gain justifies it. This is a value-of-information rule for ripeness
  sensing, and the closest prior work to our §6.2.

All three use hand-designed rules or deterministic planners. We provide the optimal policy
under uncertainty and a hindsight bound, against which rules of this kind can be measured.

**POMDPs and their solution.**
- We model the task as a POMDP and solve it through its belief MDP (Kaelbling et al., 1998;
  Kochenderfer et al., 2022, ch. 19–20).
- Exact solutions are usually out of reach for problems of this size. We exploit independence
  between fruit to make backward induction over a finite belief exact.
- Where that structure breaks (hidden weather), we use certainty equivalence, the plug-in
  policy. We dropped QMDP (Littman et al., 1995; Kochenderfer et al., 2022, ch. 21), the
  closest standard offline approximation, because the plug-in fills the same role without an
  extra solve.

**Online planning.**
- **POMCP** (Silver and Veness, 2010; Kochenderfer et al., 2022, ch. 22) combines particle beliefs with UCT tree search (Kocsis
  and Szepesvári, 2006). It needs only a simulator, and is a standard online solver for large
  POMDPs.
- **DESPOT** (Somani et al., 2013) instead searches over a fixed set of sampled scenarios.
- **Rollout** (Bertsekas et al., 1997) improves on a base policy with one step of lookahead,
  and under mild conditions does at least as well as the base policy.

Our one-step rollout shares random numbers across actions. That is the same idea as DESPOT's
scenarios, and as PEGASUS's fixed random seeds for comparing policies (Ng and Jordan, 2000),
which we also use for paired evaluation (§5). Because we have the exact optimum, we can
measure the search error of these methods directly. That is rarely possible, since a known
optimum is rarely available.

**Hindsight bounds and the value of information.**
- **Hindsight bounds.** Our oracle is a perfect-information relaxation: the policy is allowed
  to see the future. Brown et al. (2010) formalise this as an upper bound on any
  non-anticipative policy. They also show how adding a penalty tightens it into a dual bound.
  We use the plain relaxation. Its gap to π* is the value of perfect information.
- **Value of information.** The value of information as a decision-theoretic quantity goes
  back to Howard (1966). We measure it for specific information sources (the quality sensor,
  weather readings) as the difference between optimal policies with and without them.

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

## 4. Methods

We compare four kinds of policy, one per rung of the ladder:
- simple heuristics (§4.2);
- a hindsight oracle that bounds every policy from above (§4.3);
- the exact optimal policy π* when the weather is off or observed (§4.4);
- approximations to the optimum when the weather is hidden (§4.5).

The heuristics and the planners share the same belief computations (§4.1).

### 4.1 Belief updates

**Quality.** Readings are independent given the quality, so by Bayes' rule

  P(good | g good, x bad readings) = p_good · L_good / (p_good · L_good + (1 − p_good) · L_bad),

with L_good = 0.85^g · 0.15^x and L_bad = 0.15^g · 0.85^x. Each reading is worth a constant
log-likelihood ratio of ±log(0.85 / 0.15). The simulator can also correlate repeated readings
(each repeat copies the first with probability ρ), but every experiment uses ρ = 0, and π*
requires it.

**Success probability.**
- **No weather:** after k failures the posterior on θ is Beta(a, b + k), and the chance the
  next pick succeeds is a / (a + b + k).
- **Weather observed:** a failure in weather w has likelihood (1 − m_w θ), so

  p(θ | k⃗) ∝ θ^{a−1} (1 − θ)^{b−1} ∏_w (1 − m_w θ)^{k_w}

  This is no longer a Beta. For π* we compute its mean exactly. Failures in normal weather
  (m = 1) fold into b. The other factors expand into a polynomial Σ_j c_j θ^j, and each term
  integrates in closed form using the Beta moments E[θ^j] = ∏_{i<j} (a + i) / (a + b + i).
  The heuristics evaluate the same posterior on a 4000-point grid. The chance of success is
  then m_w · E[θ | k⃗].
- **Weather hidden:** the heuristics weight every failure, and the next pick, by the
  belief-mean multiplier m̄ = Σ_w P(w) m_w. §4.5 does this exactly by sampling.

**Weather (hidden).** The robot runs a forward filter (Kochenderfer et al., 2022, ch. 19) over
the 10-unit weather periods:
- it predicts with powers of the transition matrix between readings;
- it updates on each CHECK_WEATHER reading, which is exact in our setting.

Pick outcomes also carry weak evidence about the weather (failures are likelier in rain). The
heuristics' filter and the plug-in ignore it; POMCP's particles use it for the current fruit.

**Priors.** The heuristics use the agent prior Beta(4, 1) / Beta(2, 3) on θ, with means 0.8 /
0.4. The truth is Beta(8, 2) / Beta(3, 5), with means 0.8 / 0.375. π* plans with the true
model. §6.4 shows that switching π* to the agent prior makes no difference (0.00 ± 0.04).

### 4.2 Heuristic baselines

Each heuristic is a few lines of rules on top of the beliefs in §4.1.

- **Random:** a uniformly random valid action.
- **Greedy:** always harvest, retry until success, and recharge below 8% battery.
- **Threshold:**
  - recharge below 25% battery (if more than 12 time units remain);
  - check a new fruit once;
  - skip if P(good) < 0.5 or P(success) < 0.3, otherwise harvest.

  Variants: *strict* (30%, 0.7, 0.4) and *no sensor* (never checks).
- **Rate:** the same recharge rule, and check once. Then harvest only if the expected reward
  per unit of harvest time clears a cut-off:

  P(success) · [2 · P(good) − 1 · (1 − P(good))] / τ_harvest ≥ 0.5

  The rate is recomputed after each failure, so the rule gives up on a fruit once failures
  have lowered P(success) enough.

  Variants:
  - *picky*: cut-off 0.8;
  - *check weather/10*: CHECK_WEATHER whenever the last reading is 10 or more time units old;
  - *wait out weather*: WAIT if the fruit fails the test now but would pass in normal weather,
    using p_success_if, with the same evidence on both sides.

The threshold and rate rules also use a battery guard. An action that could empty the battery
is replaced by RECHARGE, or by the cheapest action that is safe.

### 4.3 Hindsight oracle

**Definition.** In our simulator all the randomness in a scenario is fixed in advance:
- the field: each fruit's difficulty, quality and θ;
- the weather path;
- for every fruit i and attempt number k, a pair of uniform draws (u_s, u_d). Attempt k on
  fruit i succeeds iff u_s < m_w θ_i, and a failure damages the plant iff
  u_d < min(1, δ_d μ_w k).

The oracle is the best action sequence for that fixed scenario. It is given every quantity
above and maximises the undiscounted reward. Any policy, however clever, produces some
feasible action sequence on each scenario. So the oracle bounds every policy on every
scenario, not just on average. It is not achievable: gap A measures how much information is
worth, not how much a better algorithm could win.

**Solution.** With everything known, the problem is a deterministic shortest path over
(i, k, t, b):
- i is the fruit index, k the failures so far, t the time left;
- b is the battery in integer units of 0.005, so battery levels are exact and finitely many.

We solve it by backward induction over t, with arrays over (i, k, b). Failures are bounded by
K = ⌈1 / min_d δ_d⌉ = 20, because a 20th failure always damages the plant.

**Pruning.**
- **CHECK and CHECK_WEATHER:** both are dominated, so the oracle never considers them. They
  reveal nothing the oracle doesn't already know, and they cost time and battery. Value never
  falls with more battery, because battery enters the reward only through the penalties for
  low and empty battery and the recharge cap. So an information action can only help by
  letting time pass.
- **Letting time pass:** this matters only when the weather might change, and there WAIT of
  the same length does it for free. Without weather, time passing never helps.

**Validation.**
- The vectorised solver matches the original memoised recursion exactly on 5 configurations,
  and is about 25× faster (about 5 s per episode at T = 200).
- Its action sequence is replayed in the simulator for every episode, and an assertion checks
  that the replayed reward equals the computed optimum.

### 4.4 Exact belief-MDP solver π*

π* is optimal when the weather is off or observed. It is exact backward induction on the
belief MDP (Kochenderfer et al., 2022, ch. 20), made tractable by the per-fruit belief
summary. The belief state is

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

### 4.5 Hidden weather: plug-in, rollout and POMCP

**Why there is no exact solution.** With the weather hidden, each failure on a fruit is
evidence about two things at once: the fruit's θ and the weather at the time. The posterior
couples θ with the whole weather history of the fruit's failures, so the per-fruit belief of
§4.4 no longer has finitely many values. All three methods below reuse π*_obs, the exact
solution of the same problem with the weather observed. They use its action table and its
values W_n(t, b, w).

**Plug-in (certainty equivalence).**
- Take the most likely weather from the filter (§4.1).
- Attribute each failure to the weather believed most likely when it happened.
- Act as π*_obs would in that observed-weather state.

A variant also checks the weather every 10 time units. When the weather is observed, the
plug-in is exactly π* (checked by a unit test). We dropped QMDP (Kochenderfer et al., 2022,
ch. 21), the other standard approximation, because the plug-in fills the same role and needs no extra solve.

**Particles.** Rollout and POMCP sample the hidden state of the current fruit from its exact
posterior given the weather readings and the fruit's failures:
1. Draw the weather in each period with forward-filter / backward-sample. This gives the
   weather at each past failure and now.
2. Draw θ from its prior.
3. Weight each sample by ∏_j (1 − m_{w_j} θ) over the fruit's failures j, and resample from
   4000 proposals: one particle per simulation, so 1000 for POMCP and 100 for rollout.

Quality is Rao-Blackwellised. P(good | readings) is exact, so a simulated success earns its
expected reward, and simulated readings are drawn from the predictive distribution.

**One-step rollout** (Bertsekas et al., 1997).
- For each valid action a, average r(a) plus the value of following the plug-in afterwards,
  over 100 particles.
- When the simulation leaves the fruit, the rest of the session is valued with
  W_{n−1}(t, b, w) for the particle's weather.
- Every action uses the same particles and random numbers (common random numbers), so the
  comparison between actions has less noise. Ties go to the plug-in's action.

**POMCP** (Silver and Veness, 2010; Kochenderfer et al., 2022, ch. 22), with UCT tree search
(Kocsis and Szepesvári, 2006).
- A UCB1 search tree over the action–observation histories of the current fruit:
  c = 1, 1000 simulations per decision, standard mean backup.
- Below the tree, rollouts follow the plug-in policy.
- A simulation ends when it leaves the fruit, with leaf value W_{n−1}(t, b, w_true) for the
  particle's true weather.

**Limitations.**
- Both searches plan only within the current fruit.
- Through their leaf values, they treat the weather as known from the next fruit on. This is
  optimistic about the future, and it means CHECK_WEATHER can only be valued for its effect on
  the current fruit.
- Because the plug-in equals π* when the weather is observed, running rollout and POMCP in
  that setting measures their pure search error against a known optimum (§6.6).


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

---

## 7. Discussion

### 7.1 Which story the data supports

The outline allowed for two stories: either a simple rule is near-optimal (gap B small), or
planning matters (gap B large). The data supports a mix of the two.

**Planning matters, but it isn't the main story.**
- Gap B is real and stable: 7.7–7.8 points, a 19–22% improvement over the best rule, in every
  setting.
- But gap A is five times larger. A robot that plans perfectly still recovers only about a
  sixth of the distance from the best rule to perfect play.

So if the goal is a better harvest, better information is worth more than better
decision-making. The comparison is not a perfect one, though: gap A prices perfect information
about everything (quality, θ, and the outcome of every pick), and no sensor provides that.

**What planning buys is better use of the sensor.**
- π*'s advantage over the rate rule is almost entirely in how it spends checks and time
  (§6.5). It checks easy fruit, skips hard fruit without checking, and re-reads a "bad" easy
  fruit while time is plentiful.
- Every large loss in the paper comes from giving up the sensor:
  - no CHECK: −7.3;
  - γ = 0.9: −3.4;
  - an underconfident sensor model: −4.6;
  - believing most fruit is good: −6.6.
- π* without a sensor roughly ties the rate rule with one (40.53 vs 40.13). Planning and
  sensing substitute for each other to a large degree.

### 7.2 Why the rate rule does well, and how it could do better

**The rate rule works because it uses the right currency.** It judges a fruit by expected
reward per unit of time, and time is the binding constraint in a fixed-length session. The
threshold rules ignore that a hard fruit takes twice as long, and lose 3–6 points to it.

**Where it falls short.** Its remaining shortfall is mostly in when it checks:
- it checks every fruit, including hard ones it will almost always skip (74 checks per
  session vs 53);
- it never takes a second reading.

A hand-written rule of the form "skip hard fruit unchecked; check easy fruit, and re-check a
bad reading early in the session" would probably close much of gap B. That is a hypothesis
we have not tested.

**Its robustness has a cost.** It is robust to every model error we tried (§6.4) because its
single cut-off is coarse. The same coarseness means it cannot use a correct model either.

### 7.3 Weather: a tax, not an opportunity

**Weather costs every robot about the same.** It lowers every robot's score by about 4 points
and leaves both gaps nearly unchanged. Information about it is worth at most 1 point.

**Why weather information is worth so little.** We see three reasons in the model:
- **Decisions rarely change.** Rain lowers the success rate to 0.6 θ, but π*'s main decisions
  (check easy fruit, pick it if it reads good, skip hard fruit) stay the same.
- **Waiting is rarely worth it.** A weather spell lasts about 10 time units, and there is
  almost always another fruit to work on.
- **Checking is expensive.** A weather check costs a full time unit, the same as an easy
  harvest attempt.

Weather information would matter more if spells lasted longer, were more severe, or were
cheaper to observe. Our result is about this weather model, not weather in general.

### 7.4 Exact solutions versus online search

**Why POMCP fails here.** The values of the competing actions (check again vs harvest now)
often differ by about 0.03. Each simulated return varies by a few points (a single pick is
worth +2, −1 or −2). UCB also splits the 1000 simulations across the actions. So the noise in
each action's estimate is about as large as the gap it has to resolve, or larger. Common random numbers help
(rollout loses 1.5 points; POMCP loses 5.7), but do not remove the problem.

**Why an exact solve is affordable.** The problem has structure: fruit are independent, and
each one's belief is finite. That makes the exact solve cheap: 2.5 minutes without weather,
about an hour with it. Certainty equivalence then handles the hidden weather at a cost of
about 1 point.

**The lesson.** Look for structure that makes an exact or near-exact solution affordable,
before reaching for general-purpose online search. A better-tuned POMCP with far more
simulations might close the gap. Our negative result holds for the budget we tested (1000
simulations per decision, c = 1).

### 7.5 Limitations

- **A simple world.**
  - The fruit order is fixed. There is no travel between plants, no dock, and no routing.
  - Fruit are independent, so nothing learned on one fruit carries over to the next. In a
    real field, success rates are likely correlated within a plant.
  - Difficulty and battery are observed exactly.
  - Repeated sensor readings are independent (ρ = 0).
- **One parameter setting.** We tested one setting: T = 200, about 100 fruit, a sensor
  accuracy of 0.85, and +2 / −1 / −2 rewards. The parameters are plausible but not calibrated
  to a real robot. We have not tested how the gap split changes with sensor accuracy, the
  reward ratios or the session length.
- **Caps on the exact solver.** π* is exact up to its caps on readings and failures per
  fruit, which cost about 0.001 without weather and about 0.01 with it. It requires
  independent readings and observed weather.
- **Approximations for hidden weather.**
  - The approximate methods ignore the weak evidence about the weather in earlier fruits'
    outcomes.
  - The search methods treat the weather as known after the current fruit.
  - The hidden-weather gaps are therefore bounds (§6.1), not exact values.
- **Simulation only.** No result here has been checked on hardware.

### 7.6 Extensions

- **Split gap A into its parts.** Solve π* with a perfect quality sensor (true positive 1,
  false positive 0). The difference from π* is the value of perfect information about
  quality. The rest of gap A is the value of knowing θ and the pick outcomes, which a robot
  can only buy with better manipulation. This needs one extra solve (about 3 minutes) and
  would make the "invest in sensing" conclusion precise.
- **Sensitivity sweeps.** Show how gaps A and B move with sensor accuracy, the size of the
  rotten-fruit penalty, and the session length. This would show when planning matters most.
- **Spatial structure.** Add travel between plants and a recharge dock, so that routing and
  recharge timing become real decisions. Our exact method would no longer apply, and the
  comparison with online search becomes the interesting one.
- **Correlated fruit.** Share θ or quality within a plant. The robot then learns across fruit,
  and the belief no longer resets at each fruit.
- **Learned policies.** Compare reinforcement learning trained in the simulator against π*,
  which provides an exact target that most RL benchmarks lack.
- **Several robots** sharing one field, and a limited budget of sensor checks.

---

## 8. Conclusion

We asked how far simple decision rules are from optimal for a harvesting robot under
uncertainty, and where the shortfall comes from.

**The answer.** We placed every policy on a ladder between a hindsight oracle and the exact
optimal POMDP policy. Across three weather settings:
- the best simple rule falls 7.7–7.8 points short of π* (19–22%), so planning is worth having;
- π* itself falls 39–42 points short of perfect play, five times more, and no policy can
  recover that.

**How planning helps.** π* gains by spending its sensor checks and time more selectively, and
every large loss we measured comes from a robot that stops using its sensor. Weather
information is worth at most 1 point. A discount factor below 1 only distorts the objective
here. π* tolerates model errors that keep it checking, but not errors that make the sensor
look worthless. The problem's structure made an exact solution affordable, and that solution,
plus a simple certainty-equivalence step for hidden weather, beat general-purpose online
search: by 1.3–1.6 points over one-step rollout, and by 5.7–6.8 over POMCP.

**The practical lesson.** In this task, better sensing pays more than better planning. And a
planner pays mostly by making better use of the sensor the robot already has.

---

## References

- Arad, B., Balendonck, J., Barth, R., Ben-Shahar, O., Edan, Y., Hellström, T., Hemming, J., Kurtser, P., Ringdahl, O., Tielen, T., & van Tuijl, B. (2020). Development of a sweet pepper harvesting robot. *Journal of Field Robotics*, 37(6), 1027–1039. doi:10.1002/rob.21937
- Bac, C. W., van Henten, E. J., Hemming, J., & Edan, Y. (2014). Harvesting robots for high-value crops: State-of-the-art review and challenges ahead. *Journal of Field Robotics*, 31(6), 888–911. doi:10.1002/rob.21525
- Bertsekas, D. P., Tsitsiklis, J. N., & Wu, C. (1997). Rollout algorithms for combinatorial optimization. *Journal of Heuristics*, 3(3), 245–262. doi:10.1023/A:1009635226865
- Brown, D. B., Smith, J. E., & Sun, P. (2010). Information relaxations and duality in stochastic dynamic programs. *Operations Research*, 58(4), 785–801. doi:10.1287/opre.1090.0796
- Howard, R. A. (1966). Information value theory. *IEEE Transactions on Systems Science and Cybernetics*, 2(1), 22–26. doi:10.1109/TSSC.1966.300074
- Kaelbling, L. P., Littman, M. L., & Cassandra, A. R. (1998). Planning and acting in partially observable stochastic domains. *Artificial Intelligence*, 101, 99–134.
- Kochenderfer, M. J., Wheeler, T. A., & Wray, K. H. (2022). *Algorithms for Decision Making*. MIT Press. Cited chapters: 19 Beliefs (p. 379), 20 Exact Belief State Planning (p. 407), 21 Offline Belief State Planning (p. 427), 22 Online Belief State Planning (p. 453).
- Kocsis, L., & Szepesvári, C. (2006). Bandit based Monte-Carlo planning. In *ECML 2006*, LNCS 4212, 282–293. doi:10.1007/11871842_29
- Kootstra, G., Wang, X., Blok, P. M., Hemming, J., & van Henten, E. (2021). Selective harvesting robotics: Current research, trends, and future directions. *Current Robotics Reports*, 2(1), 95–104. doi:10.1007/s43154-020-00034-1
- Kurtser, P., & Edan, Y. (2018). The use of dynamic sensing strategies to improve detection for a pepper harvesting robot. In *IEEE/RSJ IROS 2018*. doi:10.1109/IROS.2018.8593746 *(check: author list not confirmed from the search results)*
- Kurtser, P., & Edan, Y. (2020). Planning the sequence of tasks for harvesting robots. *Robotics and Autonomous Systems*, 131, 103591. doi:10.1016/j.robot.2020.103591 *(check: some sources give 2019)*
- Littman, M. L., Cassandra, A. R., & Kaelbling, L. P. (1995). Learning policies for partially observable environments: Scaling up. In *ICML 1995*, 362–370. *(check in the PDF that QMDP is introduced here)*
- Ng, A. Y., & Jordan, M. I. (2000). PEGASUS: A policy search method for large MDPs and POMDPs. In *UAI 2000*, 406–415.
- Silver, D., & Veness, J. (2010). Monte-Carlo planning in large POMDPs. In *NeurIPS 23*, 2164–2172.
- Somani, A., Ye, N., Hsu, D., & Lee, W. S. (2013). DESPOT: Online POMDP planning with regularization. In *NeurIPS 26*, 1772–1780.
- van Essen, R., Harel, B., Kootstra, G., & Edan, Y. (2022). Dynamic viewpoint selection for sweet pepper maturity classification using online economic decisions. *Applied Sciences*, 12(9), 4414.

Still to check in the book PDF:
- that QMDP is in ch. 21 and POMCP in ch. 22; add section numbers if wanted;
- whether the book discusses certainty equivalence / most-likely-state policies. If it does,
  cite that passage at "Plug-in (certainty equivalence)" in §4.5 and §2; if not, the term can
  stay uncited.

Optional: a reference on constrained or resource-limited POMDPs.
