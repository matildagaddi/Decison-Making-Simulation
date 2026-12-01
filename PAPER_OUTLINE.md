# Paper Outline

Working outline for the CS238 / AA228 final paper. Fill in bullets as results come in.
Status tags: ✅ have it · 🟡 partial · ❌ not yet.

---

## The core idea

**When a robot does well under uncertainty, how much better could it do, and where does the
shortfall come from?**

We rank policies on a ladder:

```
Hindsight oracle    knows every outcome in advance   → upper bound, not achievable
        │  gap A = cost of not knowing (hidden quality, luck, weather). No policy can close it.
Optimal POMDP π*    best possible with what the robot actually observes
        │  gap B = cost of using a simple rule instead of planning
Heuristics          rate-based, threshold, greedy
```

**Result (T=200, 1000 shared scenarios):** the total gap of about 47 points splits into
**gap B ≈ 7.7–7.8** (planning) and **gap A ≈ 39–41** (not knowing), in both the no-weather and
observed-weather settings (hidden weather: 6.8 and 41.7, using the plug-in policy) (`results/figures/ladder.png`, `ladder_gaps.csv`). Both gaps are real.
The story is a mix of the two below: planning buys about 19% over the best rule, but most of the
distance to perfect play is information.

Questions we answer with that split:
- **Value of information:** what is the quality sensor worth? What is checking the weather worth,
  compared with seeing it for free?
- **Discount factor:** does planning with γ<1 help or hurt when scoring is undiscounted with a
  hard time limit?
- **Robustness:** what happens when the robot's model is wrong?

Two possible stories, depending on the π* numbers:
1. **Gap B is small:** a cheap rate-based rule is near-optimal, and almost all the loss comes
   from uncertainty. Takeaway: spend on better sensors, not smarter planning.
2. **Gap B is large:** planning matters, and we show where (hidden weather? near the battery
   limit?). That makes the case for POMCP.

---

## Abstract ✅ (drafted in `PAPER_DRAFT.md`)
- One sentence each: problem, the ladder, methods (exact DP + POMCP), headline gap A / gap B
  numbers, takeaway.

## 1. Introduction ✅ (drafted in `PAPER_DRAFT.md`)
- Robots in the field have limited time and battery and can't be sure what they're looking at.
- In practice people use simple rules. Nobody knows how far those are from optimal.
- Our question: how good is "good"? Introduce the ladder.
- Contributions list: (1) POMDP model of the task, (2) exact π* and a hindsight bound,
  (3) the gap split across weather settings, (4) value of information, discount-factor and
  robustness studies.

## 2. Related work ✅ (drafted in `PAPER_DRAFT.md`)
- Agricultural / harvesting robotics, decision-making under uncertainty.
- POMDPs with resource limits (time, battery).
- Online POMDP solvers: QMDP, POMCP.
- Value of information; perfect-information (hindsight) bounds.

## 3. Problem formulation ✅ (drafted in `PAPER_DRAFT.md`)
- State: fruit index, attempts, time left, battery, hidden quality, hidden success chance θ,
  weather.
- Actions: HARVEST, SKIP, CHECK, RECHARGE; with weather also CHECK_WEATHER and WAIT.
- Dynamics: success w.p. `weather_success_mult[w] * θ`; damage w.p.
  `min(1, damage_base * failures) * weather_damage_mult[w]`; move costs; recharge.
- Observations: sensor (TP 0.85, FP), harvest outcomes, weather (observed or checked).
- Weather: Markov chain over normal/rain/heat, steps every `weather_period`.
- Rewards: +2 good, −1 rotten, −2 damage, −2 per time unit at low battery, −10 dead.
- Discounting per time unit (`gamma ** duration`).
- **Figure:** decision diagram for one fruit. **Table:** rewards and parameters.

## 4. Methods
### 4.1 Belief updates ✅
- Beta prior on θ; with weather, a posterior using failures counted per weather type.
- Bayes update for P(good) from sensor readings (with correlated repeats, `sens_rho`).
- Hidden weather: forward filter over the weather chain.

### 4.2 Heuristic baselines ✅
- Random, greedy, threshold (with/without sensor, strict), rate-based (picky, weather-check,
  wait-out-weather).

### 4.3 Hindsight oracle ✅
- Memoized search over (fruit, attempts, time, battery in whole units) with all outcomes known.
- Pruning: CHECK / CHECK_WEATHER are useless to the oracle (argument in `_dominated_actions`).
- Vectorised backward DP over (fruit, failures, battery) per episode (`hindsight_solve`), ~5 s/episode
  at T=200 (25x faster than the recursion, identical values; replayed in the env as a check).

### 4.4 Exact belief-MDP solver π* ✅ (`harvest/planner.py`)
- Belief state: fruits left n, time t, battery units b, weather w (observed), and for the current
  fruit (difficulty, failures per weather type, #good / #bad readings). Sufficient because fruits
  are i.i.d.; E[θ | failures] is exact (polynomial expansion against the Beta).
- Backward DP over t, vectorised over (belief node, battery, weather), one sweep per n; only
  W_n(t, b, w) (fresh-fruit values) and compressed action tables are kept.
- Plans with the TRUE model (true_beta), not the heuristics' prior.
- Caps (checked by raising them): readings per fruit 4 (no weather) / 2, failures 6 (weather).
- Validation: brute-force expectimax on small problems (exact match); predicted vs simulated
  mean 47.87 / 47.84 (no weather), 44.03 / 44.06 (observed weather).
- Cost: ~2.5 min (no weather, 450 nodes), ~1 h (observed weather, 1008 nodes).
- **Pseudocode:** drafted in `PAPER_DRAFT.md` §4.4.

### 4.5 Hidden weather: plug-in, rollout, POMCP ✅ (`harvest/policies/pomcp.py`)
- No exact solution (belief over weather couples with θ). Particles from the exact posterior
  given weather readings and this fruit's failures (forward-filter / backward-sample).
- Plug-in (certainty equivalence): π*_obs with the most likely weather. QMDP was dropped: the
  plug-in plays the same role and is cheaper.
- One-step rollout on the plug-in (common random numbers), and POMCP (UCB, mean backup,
  plug-in rollouts, π*_obs leaf values, quality Rao-Blackwellised).
- Checked against π* with the weather observed, where the optimum is known.

## 5. Experimental setup ✅ (drafted in `PAPER_DRAFT.md`)
- All policies tested on the same 1000 fields with the same luck (shared seeds); paired
  differences with 95% CI.
- Default: T=200, about 100 fruits. Settings: no weather / observed weather / hidden weather.
- Reproducibility: every run saves config, git commit and seed (`results/<exp>_<stamp>/`);
  all reported runs are from commit `96e5699` with a clean tree.
- **Table:** config.

## 6. Results (drafted in `PAPER_DRAFT.md`, §6.1–6.6)
### 6.1 The ladder and the gap split ✅ (headline)
- **Figure:** `results/figures/ladder.png` (`python -m harvest.experiments.ladder_plot`).
- No weather: rule 40.13, π* 47.84, oracle 86.83 → gap B 7.71 ± 0.21, gap A 38.99 ± 0.36.
- Observed weather: rule 36.26, π* 44.06, oracle 84.74 → gap B 7.81 ± 0.28, gap A 40.68 ± 0.40.
- Hidden weather: rule 36.26, plug-in 43.03, oracle 84.74 → gap B ≥ 6.77 ± 0.30, gap A ≤ 41.72
  (the plug-in is not exact, so these bound the true split).

### 6.2 Value of information ✅
- Sensor: π* 47.84 vs π* without CHECK 40.53 → **7.3 points** (threshold rule: 13.43 ± 0.52).
- WAIT: π* 44.06 vs π* without WAIT 43.89 → **0.17 ± 0.09**.
- Free weather information: π*(observed) − plug-in(hidden) = **1.04 ± 0.17** (1000 scenarios). Checking the weather every 10 time units costs more than it gains (−3.33 ± 0.27).
- Perfect information (gap A): ~39–41.
- Search error, measured against the known optimum (observed weather, 200 scenarios): POMCP
  −5.65 ± 0.99, one-step rollout −1.6. Both mis-resolve near-ties between CHECK and HARVEST
  (Q gap ~0.03); POMCP checks 18 times per session vs 51.
- **Table:** value of information.

### 6.3 Discount-factor sweep ✅
- Planning γ (per time unit) vs undiscounted reward: 1 → 47.84; 0.99 → −0.02 ± 0.05;
  0.98 → −0.14; 0.95 → −0.25; 0.9 → −3.42 ± 0.33 (stops checking, 13 rotten fruit picked).
  γ=0.99 is best on the env's own discounted metric, as it should be.
- **Figure:** `results/figures/gamma.png`.

### 6.4 Robustness to a wrong model ✅
- π* planned with a wrong model (env unchanged), loss vs π* with the true model: heuristics'
  prior on θ 0.00; sensor believed 0.95/0.05 −0.03; p_good 0.4 −0.43; sensor 0.70/0.30 −4.63;
  p_good 0.8 −6.59. Even the worst is above the rate rule (41.25 vs 40.13).
- The rate rule is unchanged under every one of these errors: no belief crosses its cut-off.
- **Figure:** `results/figures/misspec.png`.

### 6.5 Behavior: what does π* do differently? ✅
- `python -m harvest.experiments.policy_map`: checks every easy fruit; harvests "good" easy
  fruit and keeps retrying it; skips hard fruit unchecked unless time is plentiful; re-checks
  after a bad reading when time-rich; recharges only for a good easy fruit at low battery.
- vs rate rule: 53 vs 74 checks, ~88 vs ~74 fruits visited, 26.1 vs 21.8 good fruit.
- **Figure:** `results/figures/policy_map.png` (`policy_map --plot`); text in `PAPER_DRAFT.md`.

## 7. Discussion ✅ (drafted in `PAPER_DRAFT.md`)
- Which of the two stories the data supports.
- Limitations: fixed fruit order; exact solve only on small/medium instances; simple weather
  model.
- Extensions: choosing the fruit order, several robots, learned models.

## 8. Conclusion ✅ (drafted in `PAPER_DRAFT.md`)
- One paragraph.

## Contributions ❌
- Who did what.

---

## Before writing, to do
1. ~~Oracle at T=200~~, ~~wait bug~~, ~~π*~~, ~~POMCP~~, ~~§6.1–6.5 experiments~~ (done).
2. ~~Commit and re-run from the clean commit~~ (done: all runs from `96e5699`, identical numbers).
3. Figures: ~~ladder~~, ~~γ curve~~ (`gamma.png`), ~~misspecification bars~~ (`misspec.png`); ~~policy-map table~~ (`policy_map.png`).
4. ~~Pseudocode for the π* sweep (§4.4)~~ (`PAPER_DRAFT.md`).
5. ~~Draft §3, §5 and §6~~ (`PAPER_DRAFT.md`; §6.6 is the POMCP search-error study); ~~§1, §2, §4, §7, §8, references~~ (`PAPER_DRAFT.md`); ~~abstract~~; next: contributions (who did what); check the flagged references and the book chapters.
