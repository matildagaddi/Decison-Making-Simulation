# Decision-Making Simulation
CS238 / AA228 — time and battery allocation for a fruit-harvesting robot.

## What we're trying to do (in plain words)

Imagine a robot picking fruit in a field. It has **limited time** (one work session) and a
**limited battery**. Its goal is to collect as many good fruits as possible without wasting
time, draining its battery or damaging plants.

The robot goes down a row of fruit, one at a time. At each fruit, it chooses between four things:

- **Pick it.** This might fail, and if it keeps failing, the robot might damage the plant.
- **Skip it** and move on.
- **Check it** with a sensor to see whether it's good or rotten. The sensor isn't always right.
- **Recharge** its battery. This takes a long time.

### Why it's tricky

The robot **can't see everything**. It doesn't know for sure whether a fruit is good, or how
hard it will be to pick. It only has guesses, and the guesses get better as it checks the
fruit or tries and fails to pick it.

Every choice has a trade-off:
- Checking costs time, but helps avoid picking rotten fruit.
- Retrying a hard fruit might work, or it might waste time and damage the plant.
- Recharging protects the battery, but uses up time that could go to picking.

### Rewards and penalties

| Event | Points |
|---|---|
| Pick a good fruit | +2 |
| Pick a rotten fruit | −1 |
| Damage a plant | −2 |
| Each time unit with a nearly empty battery | −2 |
| Battery dies completely | −10 |

### What we're trying to find out

**What's the smartest strategy for the robot?** We test different strategies, or "policies,"
in a simulation, run each one a thousand times, and compare their scores.

### Results so far

The robot has 200 time units to work through a field of about 100 fruits. Every strategy is
tested on the **same 1000 randomly generated fields with the same luck**, so differences in
score come from the strategy and not from chance.

#### Without weather

| Strategy | What it does | Avg. score |
|---|---|---|
| **Rate-based** (with sensor) | Picks a fruit only if it's worth the time | **40.1** |
| Threshold, strict (with sensor) | Skips fruit that looks bad or hard, with stricter cut-offs | 36.9 |
| Threshold (with sensor) | Skips fruit that looks bad or hard | 34.5 |
| Threshold (no sensor) | Same, but never checks fruit quality | 21.1 |
| Random | Picks actions at random | 5.7 |
| **Greedy** | Picks everything and never gives up | **−31.1** |

- **Being selective wins.** In a typical session, the best strategy picks about 22 good fruits
  and only 2–3 rotten ones, and damages a plant less than once. It skips about half the fruit,
  because spending time on unpromising fruit isn't worth it.
- **Greedy is a disaster.** It picks about as many good fruits as the best strategy (21), but
  also about 14 rotten ones, damages about 5 plants, and drains its battery completely in about
  29% of sessions.
- **The quality sensor is worth using.** With the sensor, the threshold strategy scores about
  13.5 points more. Without it, the strategy picks slightly *more* good fruit but also 15
  rotten ones, because it can't tell them apart.
- **Fine-tuning barely matters.** A "pickier" version of the rate-based strategy scores the same
  (40.1). What matters is the overall approach, not the exact cut-off.

#### With weather

Rain and heat make picking harder, and rain makes damaging plants more likely. We tried two
versions: one where the robot can see the weather, and one where it has to spend time checking.

| Strategy | Can see weather | Hidden weather |
|---|---|---|
| Rate-based | 36.2 | 36.2 |
| Rate-based, waits out bad weather | 36.2 | 32.7* |
| Rate-based, checks weather every 10 time units | not applicable | 32.7 |
| Greedy | −35.7 | −35.7 |

\* This strategy never actually waits, so it behaves exactly like the "checks weather" strategy.
We first thought this was a bug. There was a bug (it misjudged fruit after failures), but even
after the fix it never waits: no fruit is worth picking in normal weather but not in rain under
its cut-off. pi\* confirms waiting is worth very little (0.17 points; see below).

- **Bad weather costs about 4 points per session** (40 → 36). Fewer picks succeed, so the robot
  picks about 1–2 fewer good fruits and damages a few more plants.
- **Knowing the weather doesn't help yet.** The rate-based strategy scores the same whether it
  can see the weather or not.
- **Checking the weather costs more than it's worth.** Checking every 10 time units uses up time
  that could go to picking, and scores about 3.6 points worse.
- **Waiting out bad weather barely helps** (+0.002 points). Weather only lasts about 10 time
  units, and the robot usually has another fruit to work on.

**The big picture:** simple rules already do well, and the rate-based rule is the best so far.
But we don't know yet how good "well" is. That's what the next steps are for.

Full numbers: `results/baseline_20261130_105534/summary.csv`,
`results/weather_observed_20261130_105633/summary.csv`,
`results/weather_hidden_20261130_105821/summary.csv`.

### How good is "good"? The planners (new)

We built two reference robots and measured every strategy against them (T = 200, the same
1000 fields and luck for every robot):

- **The cheating robot (hindsight oracle)** knows everything in advance: which fruit is good,
  and which picks will work. Nobody can beat it, and no real robot can match it. Its score is
  exact, not an estimate: it searches every possible plan for the session, counting battery in
  whole steps of 0.005 so the search stays finite, and it skips sensor checks, which can't
  help a robot that already knows the answer. Tests check it against a brute-force search,
  step by step against the simulator, and against the faster version used for the T = 200 runs.
- **pi\*** makes the best possible decision with only what the robot can actually see. It is
  exact (checked against a brute-force solver on small problems), and the score it predicts
  for itself matches the simulation (47.87 predicted, 47.84 simulated).

| | Best simple rule | pi\* | Cheating robot |
|---|---|---|---|
| No weather | 40.1 | **47.8** | 86.8 |
| Weather the robot can see | 36.3 | **44.1** | 84.7 |
| Hidden weather | 36.3 | **43.0** (plug-in, see below) | 84.7 |

So the gap between the best rule and the cheating robot (about 47 points) splits into:

- **About 8 points from planning** (rule vs. pi\*). Better decisions recover these.
- **About 39–42 points from not knowing** (pi\* vs. cheating robot). No strategy can recover
  these. Only better information can, for example a better sensor.

![ladder](results/figures/ladder.png)

**Shorter sessions.** With only 50 time units (100 fields, no weather), the cheating robot
scores 27.0 and the best simple rules about 11.2 (strict threshold 11.18, rate-based 11.12),
so the rules get about 41% of the maximum. That's a little less than at T = 200, where they get
46% (40.1 of 86.8). In a short session the rules spend a bigger share of their time checking
fruit (about 18 checks for 6 good fruits). The cheating robot never checks, never picks rotten
fruit, and simply skips fruit it knows won't pay off. Full numbers:
`results/oracle_qtr_time_20261129_201525/summary.csv`.

What pi\* does differently (`python -m harvest.experiments.policy_map`): it checks every
easy fruit, keeps retrying an easy fruit that read "good" no matter how many times it fails,
skips hard fruit without checking unless time is plentiful, and checks again after a bad
reading when time allows. The rate rule checks *every* fruit first, including hard fruit it
always ends up skipping (74 checks per session vs. pi\*'s 53), so it gets through about 74
fruits per session instead of 88, and picks 22 good ones instead of 26.

Other findings:

- **The sensor is worth about 7 points to pi\*** (47.8 with it, 40.5 without).
- **Waiting out bad weather is worth only 0.17 points** (± 0.09).
- **Seeing the weather for free is worth about 1.0 point** (± 0.2). With hidden weather, the
  simplest fix works best: act like pi\* would, assuming the most likely weather. The
  tree-search methods we tried (POMCP, and a one-step rollout) score lower than this, because
  checking a fruit is worth only a few hundredths of a point per decision and their noisy
  estimates can't tell that apart from harvesting right away (POMCP checks 4x less and picks
  5x more rotten fruit). Checking the weather every 10 time units costs 3.3 points. With the
  weather visible, where the true optimum is known, POMCP loses 5.7 points to pi\*: a direct
  measurement of its search error.
- **Discounting** (planning as if later rewards are worth less): planning with gamma = 0.99
  costs nothing (−0.02 ± 0.05), 0.95 costs 0.25, and 0.9 costs 3.4 points, because an
  impatient robot stops checking and picks rotten fruit.
- **A wrong model hurts pi\* but it still matches or beats the rules.** Believing the sensor is
  weaker than it is (0.70 instead of 0.85) costs 4.6 points, and believing 80% of fruit is good
  (instead of 60%) costs 6.6. The rate rule doesn't change at all under the same mistakes,
  because none of them move a fruit across its cut-off.

Full numbers: `results/ladder_none_*`, `results/ladder_weather_observed_*`,
`results/ladder_weather_hidden_*`, `results/pomcp_weather_*`, `results/gamma_sweep_*`,
`results/misspec_*` (each has `summary.csv` and `planner.json`), and
`results/figures/ladder_gaps.csv`.

**In one sentence:** we're teaching a robot to make good choices when it has limited time
and battery and can't be sure what it's looking at.

## Layout
```
harvest/
  config.py            Config dataclass (+ JSON save/load)
  field.py             generate_field(cfg, seed): fruits, seeded separately from outcomes
  env.py               HarvestEnv dynamics: step(), valid_actions(), per-step info dict
  belief.py            BeliefTracker: Beta success belief + Bayes P(good) (supports misspecification)
  policies/            heuristic baselines, hindsight oracle (baselines.py), hidden-weather
                       planners: plug-in, rollout, POMCP (pomcp.py)
  planner.py           exact belief-MDP solver (pi*) and its policy
  evaluate.py          shared scenarios, paired comparisons, lockstep/parallel runners, saving
  experiments/         one script per study
tests/                 sanity tests for the dynamics, beliefs and evaluation
results/<exp>_<stamp>/ config.json, meta.json (git commit, seed), summary/episodes/trajectories CSVs
```

## Run
```
python -m harvest.experiments.baseline --episodes 1000 --seed 0
# weather (observed / hidden) and the WAIT action are opt-in Config fields:
python -m harvest.experiments.baseline --set weather=true --set allow_wait=true --name weather_observed
python -m harvest.experiments.baseline --set weather=true --set weather_observed=false --set allow_wait=true --name weather_hidden
python -m harvest.experiments.baseline --episodes 100 --set session_time=50 --oracle --name oracle_qtr_time
#   --oracle adds the exact hindsight oracle (off by default; about 5 s per episode at T=200)
python -m harvest.experiments.plot [results/<run>]   # figures -> <run>/figures (default: latest baseline)
# planners (T=200, 1000 scenarios; the weather ladder solves pi* for ~1 h, cached afterwards)
python -m harvest.experiments.planners ladder --setting none      # heuristics, pi*, pi* (no sensor), oracle
python -m harvest.experiments.planners ladder --setting weather   # observed + hidden weather
python -m harvest.experiments.planners pomcp                      # POMCP / rollout, 200 scenarios
python -m harvest.experiments.planners gamma                      # discount-factor sweep
python -m harvest.experiments.planners misspec                    # wrong planner model
python -m harvest.experiments.ladder_plot                         # results/figures/ladder.png
python -m harvest.experiments.policy_map [--plot]                 # print pi*'s decision rule (--plot: figure)
# HARVEST_WORKERS=n sets the number of worker processes (default: cores - 2)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
```

## Model
Actions: HARVEST, SKIP, CHECK (noisy quality sensor), RECHARGE. Fruits are visited in a fixed order.

- Leaving a fruit (harvest success, damage, abandon, skip) costs `move_time` and `move_cost`.
- An action is valid only if its worst-case duration fits in the remaining session time.
- Discounting is per time unit (`gamma ** duration`); the low-battery penalty is per time unit.
- Damage probability on a failed attempt is `min(1, damage_base * failures)`; `max_attempts` optionally abandons a fruit.
- Sensor readings: `sens_tp` / `sens_fp`; with `sens_rho > 0` each repeat reading copies the first one w.p. rho.
- **Weather (opt-in, `weather=True`).** Markov chain over normal/rain/heat that steps every `weather_period` time units (proposal transition matrix by default). Success is `weather_success_mult[w] * theta`; damage probability is scaled by `weather_damage_mult[w]`. The weather path depends only on elapsed time and the outcome seed, so it is shared across policies.
  - `weather_observed=True`: the robot sees the weather; failures are counted per weather type, which is a sufficient statistic for the success posterior `Beta(a,b) * prod_w (1 - m_w theta)^k_w`.
  - `weather_observed=False`: weather is hidden; `CHECK_WEATHER` returns a reading that is correct w.p. `weather_sens_acc`. `BeliefTracker.p_weather` is an exact HMM filter over those readings (it ignores the weak evidence from harvest outcomes), and `p_success` uses the belief-mean multiplier (approximation).
- **WAIT (opt-in, `allow_wait=True`)** idles for `wait_time` with no battery cost (low-battery penalty still applies).
- Every scenario has its own field seed, and each fruit gets its own harvest and sensor RNG, so policies face the same fields and the same per-fruit outcomes (common random numbers). Comparisons use paired differences.

## Known limitations / future work
- **Spatial structure (recommended next model extension).** Plants currently only set fruit counts. Adding travel between plants, a dock location, and plant-level damage (losing the plant's remaining fruit) would make routing and recharge timing real decisions, at the cost of a much larger state space.
- No idle/stop action unless `allow_wait=True` (default off to keep earlier results reproducible).
- `prior_beta` differs from `true_beta` by default, so the agent's success belief is not the true posterior. Set them equal for Bayes-optimal benchmarks.
- Quality, difficulty and success probability are independent; difficulty and battery are observed exactly.
- pi\* is exact up to two caps, each checked by raising it until the value stops changing:
  sensor readings per fruit (4 without weather: within ~0.001 of 5 at ~100 fruits) and, with
  weather, 2 readings and 6 failures per fruit (within ~0.01). It needs `sens_rho = 0`.
- With hidden weather there is no exact planner. The plug-in, rollout and POMCP policies
  ignore the weak weather evidence in earlier fruits' outcomes, and rollout/POMCP value
  leaving a fruit as if the weather were known afterwards.

`results/legacy_20261110_112751/` holds the output of the original single-file sim (it was run with `recharge_time=6` and per-action discounting; not comparable with current results).
