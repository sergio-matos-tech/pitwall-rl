# PitWall RL v2.1 benchmark

The 50 test seeds were held out from checkpoint selection and heuristic calibration. Policies share seeded weather, neutralizations and random draws. The forecast-aware baseline uses the same noisy five-lap wetness scalar and remaining neutralization laps as the learned policies. Its thresholds were selected by mean validation return over 64 validation seeds and frozen before evaluation (48 candidates). [Calibration record](forecast_calibration.json)

The dry three-stop reference pushes between SOFT stops on laps 13, 26 and 39. It is a diagnostic for the dry-green regime and was examined during the earlier release audit.

## PPO paired finish-time comparisons

Positive seconds favour PPO. W/N counts strict PPO wins among joint finishers. IQR lists the 25th and 75th percentiles. The 95% percentile bootstrap resamples paired seed deltas (20,000 draws, RNG seed 42). It measures race-seed variation for these checkpoints.

| Regime | Reference | Paired N | PPO wins/N | Mean saved (s) | IQR (s) | 95% CI (s) |
|:--|:--|--:|--:|--:|:--|:--|
| overall | ForecastAwareHeuristicBot | 49 | 22/49 | +1.9 | [-8.7, +11.5] | [-4.8, +9.4] |
| overall | ReactiveHeuristicBot | 49 | 47/49 | +60.1 | [+42.0, +64.8] | [+50.9, +69.9] |
| overall | Double-DQN | 49 | 37/49 | +11.0 | [+0.5, +29.7] | [+4.6, +17.5] |
| dry_green | ForecastAwareHeuristicBot | 9 | 0/9 | -8.8 | [-7.8, -5.0] | [-14.0, -5.5] |
| dry_green | ReactiveHeuristicBot | 9 | 9/9 | +60.0 | [+60.4, +64.3] | [+54.6, +63.4] |
| dry_green | Double-DQN | 9 | 7/9 | +7.4 | [+0.5, +9.3] | [-3.7, +19.7] |
| dry_green | Dry fixed three-stop | 9 | 2/9 | -4.0 | [-3.7, +0.0] | [-9.0, -0.8] |
| safety_car | ForecastAwareHeuristicBot | 10 | 4/10 | -5.4 | [-13.8, +3.9] | [-10.9, -0.0] |
| safety_car | ReactiveHeuristicBot | 10 | 10/10 | +56.0 | [+47.2, +63.0] | [+50.2, +61.8] |
| safety_car | Double-DQN | 10 | 7/10 | +4.4 | [+0.4, +8.8] | [-1.3, +9.3] |
| wet_mixed | ForecastAwareHeuristicBot | 30 | 18/30 | +7.5 | [-8.2, +15.0] | [-2.8, +18.8] |
| wet_mixed | ReactiveHeuristicBot | 30 | 28/30 | +61.5 | [+32.1, +72.0] | [+46.8, +77.3] |
| wet_mixed | Double-DQN | 30 | 23/30 | +14.3 | [+1.8, +34.6] | [+4.5, +23.7] |
| wet_and_sc | ForecastAwareHeuristicBot | 18 | 8/18 | +1.8 | [-18.9, +12.2] | [-12.7, +19.2] |
| wet_and_sc | ReactiveHeuristicBot | 18 | 16/18 | +53.7 | [+26.2, +64.7] | [+34.9, +74.3] |
| wet_and_sc | Double-DQN | 18 | 12/18 | +9.0 | [-7.3, +31.0] | [-4.3, +21.8] |

## By race regime

**Overall (all seeds)** — 50 races (seeds 20000..20049)

| Policy | Mean return | Mean finish time (s) | DNF | FIA rule among finishers | Mean pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -248.2 | 4765.9 | 1/50 (2.0%) | 49/49 (100.0%) | 3.26 |
| Double-DQN | -259.1 | 4776.9 | 1/50 (2.0%) | 49/49 (100.0%) | 2.68 |
| ForecastAwareHeuristicBot | -250.1 | 4767.8 | 1/50 (2.0%) | 49/49 (100.0%) | 2.86 |
| ReactiveHeuristicBot | -307.6 | 4826.0 | 1/50 (2.0%) | 49/49 (100.0%) | 2.12 |
| Random | -1051.3 | 5635.6 | 14/50 (28.0%) | 36/36 (100.0%) | 27.16 |

**Dry Green** — 9 races (seeds 20000..20049)

| Policy | Mean return | Mean finish time (s) | DNF | FIA rule among finishers | Mean pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -70.7 | 4590.7 | 0/9 (0.0%) | 9/9 (100.0%) | 3.11 |
| Double-DQN | -78.1 | 4598.1 | 0/9 (0.0%) | 9/9 (100.0%) | 2.33 |
| ForecastAwareHeuristicBot | -62.0 | 4582.0 | 0/9 (0.0%) | 9/9 (100.0%) | 2.00 |
| ReactiveHeuristicBot | -130.7 | 4650.7 | 0/9 (0.0%) | 9/9 (100.0%) | 1.00 |
| Dry fixed three-stop | -66.7 | 4586.7 | 0/9 (0.0%) | 9/9 (100.0%) | 3.00 |
| Random | -992.5 | 5512.5 | 0/9 (0.0%) | 9/9 (100.0%) | 29.67 |

**Safety Car (dry)** — 10 races (seeds 20000..20049)

| Policy | Mean return | Mean finish time (s) | DNF | FIA rule among finishers | Mean pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -183.7 | 4703.7 | 0/10 (0.0%) | 10/10 (100.0%) | 3.20 |
| Double-DQN | -188.1 | 4708.1 | 0/10 (0.0%) | 10/10 (100.0%) | 2.20 |
| ForecastAwareHeuristicBot | -178.3 | 4698.3 | 0/10 (0.0%) | 10/10 (100.0%) | 2.00 |
| ReactiveHeuristicBot | -239.7 | 4759.7 | 0/10 (0.0%) | 10/10 (100.0%) | 1.00 |
| Random | -1077.3 | 5597.3 | 0/10 (0.0%) | 10/10 (100.0%) | 32.10 |

**Wet / Mixed** — 31 races (seeds 20000..20049)

| Policy | Mean return | Mean finish time (s) | DNF | FIA rule among finishers | Mean pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -320.6 | 4839.2 | 1/31 (3.2%) | 30/30 (100.0%) | 3.32 |
| Double-DQN | -334.5 | 4853.6 | 1/31 (3.2%) | 30/30 (100.0%) | 2.94 |
| ForecastAwareHeuristicBot | -327.9 | 4846.8 | 1/31 (3.2%) | 30/30 (100.0%) | 3.39 |
| ReactiveHeuristicBot | -380.9 | 4900.7 | 1/31 (3.2%) | 30/30 (100.0%) | 2.81 |
| Random | -1060.0 | 5723.2 | 14/31 (45.2%) | 17/17 (100.0%) | 24.84 |

**Wet/Mixed with SC/VSC (subset of Wet)** — 18 races (seeds 20000..20049)

| Policy | Mean return | Mean finish time (s) | DNF | FIA rule among finishers | Mean pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -385.6 | 4905.6 | 0/18 (0.0%) | 18/18 (100.0%) | 3.56 |
| Double-DQN | -394.7 | 4914.7 | 0/18 (0.0%) | 18/18 (100.0%) | 3.11 |
| ForecastAwareHeuristicBot | -387.4 | 4907.4 | 0/18 (0.0%) | 18/18 (100.0%) | 3.44 |
| ReactiveHeuristicBot | -439.4 | 4959.4 | 0/18 (0.0%) | 18/18 (100.0%) | 3.11 |
| Random | -1145.0 | 5785.5 | 7/18 (38.9%) | 11/11 (100.0%) | 26.44 |


## Seed 20036 failure replay

The shared lap-2 incident draw was below the crash threshold for PPO, DDQN and the reactive heuristic. A pit call changes the compound after the timed lap, so a lap-2 WET call still evaluates lap-2 risk on INTER.

| Policy | Lap | Action | Tyre on entry | Wetness | Incident draw | Crash threshold | Outcome |
|:--|--:|:--|:--|--:|--:|--:|:--|
| PPO-Clip + GAE | 2 | PUSH | INTER | 75.7% | 0.000072 | 0.024614 | crash |
| Double-DQN | 2 | CONSERVE | INTER | 75.7% | 0.000072 | 0.013675 | crash |
| ReactiveHeuristicBot | 2 | PIT_WET | INTER | 75.7% | 0.000072 | 0.018233 | crash |
| ForecastAwareHeuristicBot | 2 | CONSERVE | INTER | 75.7% | 0.000072 | 0.013675 | crash |

## Frozen-checkpoint sensitivity

The main tables use v2.0 physics. The following replays use the same checkpoints and seeds with the listed switches. Fuel enforcement retires the car on the first attempted lap whose burn exceeds the remaining fuel. Post-lap tyre credit counts a compound after a completed lap on that compound. It also updates the rule flag in the policy observation.

| Rules | Policy | DNF | FIA rule among finishers | Mean finish time (s) | Finishers at zero fuel |
|:--|:--|:--|:--|--:|:--|
| v2.0 baseline | PPO-Clip + GAE | 1/50 (crash: 1) | 49/49 | 4765.9 | 45/49 |
| v2.0 baseline | Double-DQN | 1/50 (crash: 1) | 49/49 | 4776.9 | 21/49 |
| Strict fuel | PPO-Clip + GAE | 46/50 (crash: 1, fuel_exhausted: 45) | 4/4 | 5071.7 | 0/4 |
| Strict fuel | Double-DQN | 22/50 (crash: 1, fuel_exhausted: 21) | 28/28 | 4867.5 | 0/28 |
| Post-lap tyre credit | PPO-Clip + GAE | 1/50 (crash: 1) | 49/49 | 4767.0 | 45/49 |
| Post-lap tyre credit | Double-DQN | 1/50 (crash: 1) | 49/49 | 4776.4 | 22/49 |
| Both | PPO-Clip + GAE | 46/50 (crash: 1, fuel_exhausted: 45) | 4/4 | 5071.7 | 0/4 |
| Both | Double-DQN | 23/50 (crash: 1, fuel_exhausted: 22) | 27/27 | 4870.5 | 0/27 |

Mean finish times in this table use each row’s finishers. The seed set can change across rows.

## Top highlight seeds (PPO vs ReactiveHeuristicBot)

### #1 — seed 20003 (PASSING_SHOWERS, score 241.0, final gap PPO vs Heuristic +142.9s)
- Tags: mid-race rain (lap 14); track dries (lap 48); SC/VSC L17-17 VSC; rain + Safety Car; pit anticipated the rain (forecast); comeback from -11.8s deficit
- Rain onset lap: 14, dries out lap: 48, max wetness 0.765
- SC/VSC windows: [(17, 17, 'VSC')]
- PPO stints M->I->I->S | pits [(13, 'GREEN', 'INTER'), (31, 'GREEN', 'INTER'), (45, 'GREEN', 'SOFT')] | time 4805.65s | return -285.65
- Heuristic stints M->I->M->I->W->I->S | pits [(14, 'GREEN', 'INTER'), (32, 'GREEN', 'MEDIUM'), (34, 'GREEN', 'INTER'), (36, 'GREEN', 'WET'), (42, 'GREEN', 'INTER'), (48, 'GREEN', 'SOFT')] | time 4948.57s | return -428.57
- Double-DQN: time 4854.6s, return -334.6, pits [(14, 'GREEN', 'INTER'), (36, 'GREEN', 'WET'), (39, 'GREEN', 'INTER')]
- Timeline:
    - L13: PPO BOX -> INTER (GREEN, wetness 0.00, wear 43%, pit loss 22s) | gap vs heuristic -11.8s
    - L14: RAIN onset (wetness 0.26, forecast 0.49); Heuristic BOX -> INTER (GREEN, wetness 0.26) | gap vs heuristic +12.4s
    - L17: VSC deployed | gap vs heuristic +13.8s
    - L18: back to GREEN | gap vs heuristic +14.7s
    - L31: PPO BOX -> INTER (GREEN, wetness 0.17, wear 67%, pit loss 22s) | gap vs heuristic +3.5s
    - L32: Heuristic BOX -> MEDIUM (GREEN, wetness 0.14) | gap vs heuristic +26.9s
    - L34: Heuristic BOX -> INTER (GREEN, wetness 0.33) | gap vs heuristic +53.3s
    - L36: Heuristic BOX -> WET (GREEN, wetness 0.77) | gap vs heuristic +76.7s
    - L42: Heuristic BOX -> INTER (GREEN, wetness 0.40) | gap vs heuristic +126.4s
    - L45: PPO BOX -> SOFT (GREEN, wetness 0.26, wear 59%, pit loss 22s) | gap vs heuristic +106.2s
    - L48: track drying (wetness 0.15); Heuristic BOX -> SOFT (GREEN, wetness 0.15) | gap vs heuristic +142.6s

### #2 — seed 20043 (PASSING_SHOWERS, score 181.0, final gap PPO vs Heuristic +42.4s)
- Tags: mid-race rain (lap 23); track dries (lap 43); SC/VSC L42-45 SC; rain + Safety Car; cheap stop under SC; pit anticipated the rain (forecast); comeback from -12.5s deficit
- Rain onset lap: 23, dries out lap: 43, max wetness 0.584
- SC/VSC windows: [(42, 45, 'SC')]
- PPO stints M->S->I->S->I | pits [(12, 'GREEN', 'SOFT'), (22, 'GREEN', 'INTER'), (39, 'GREEN', 'SOFT'), (45, 'SC', 'INTER')] | time 4880.28s | return -360.28
- Heuristic stints M->I->I->S->I | pits [(23, 'GREEN', 'INTER'), (42, 'SC', 'INTER'), (43, 'SC', 'SOFT'), (44, 'SC', 'INTER')] | time 4922.67s | return -402.67
- Double-DQN: time 4882.2s, return -362.2, pits [(23, 'GREEN', 'INTER'), (49, 'GREEN', 'INTER')]
- Timeline:
    - L12: PPO BOX -> SOFT (GREEN, wetness 0.00, wear 38%, pit loss 22s) | gap vs heuristic -12.5s
    - L22: PPO BOX -> INTER (GREEN, wetness 0.00, wear 51%, pit loss 22s) | gap vs heuristic -12.3s
    - L23: RAIN onset (wetness 0.26, forecast 0.41); Heuristic BOX -> INTER (GREEN, wetness 0.26) | gap vs heuristic +12.3s
    - L39: PPO BOX -> SOFT (GREEN, wetness 0.30, wear 66%, pit loss 22s) | gap vs heuristic +6.9s
    - L42: SC deployed; Heuristic BOX -> INTER (SC, wetness 0.18) | gap vs heuristic +24.9s
    - L43: track drying (wetness 0.14); Heuristic BOX -> SOFT (SC, wetness 0.14) | gap vs heuristic +35.9s
    - L44: Heuristic BOX -> INTER (SC, wetness 0.29) | gap vs heuristic +46.9s
    - L45: PPO BOX -> INTER (SC, wetness 0.38, wear 15%, pit loss 11s) | gap vs heuristic +35.9s
    - L46: back to GREEN | gap vs heuristic +37.2s

### #3 — seed 20016 (PASSING_SHOWERS, score 179.3, final gap PPO vs Heuristic +67.1s)
- Tags: mid-race rain (lap 33); SC/VSC L41-43 SC; rain + Safety Car; pit anticipated the rain (forecast); comeback from -11.8s deficit
- Rain onset lap: 33, dries out lap: None, max wetness 0.973
- SC/VSC windows: [(41, 43, 'SC')]
- PPO stints M->S->S->I->W | pits [(13, 'GREEN', 'SOFT'), (27, 'GREEN', 'SOFT'), (32, 'GREEN', 'INTER'), (37, 'GREEN', 'WET')] | time 4881.12s | return -361.12
- Heuristic stints M->H->I->W->I | pits [(26, 'GREEN', 'HARD'), (33, 'GREEN', 'INTER'), (36, 'GREEN', 'WET'), (49, 'GREEN', 'INTER')] | time 4948.2s | return -428.2
- Double-DQN: time 4876.0s, return -356.0, pits [(22, 'GREEN', 'SOFT'), (30, 'GREEN', 'INTER'), (36, 'GREEN', 'WET')]
- Timeline:
    - L13: PPO BOX -> SOFT (GREEN, wetness 0.00, wear 43%, pit loss 22s) | gap vs heuristic -11.8s
    - L26: Heuristic BOX -> HARD (GREEN, wetness 0.00) | gap vs heuristic +40.4s
    - L27: PPO BOX -> SOFT (GREEN, wetness 0.00, wear 76%, pit loss 22s) | gap vs heuristic +19.3s
    - L32: PPO BOX -> INTER (GREEN, wetness 0.23, wear 22%, pit loss 22s) | gap vs heuristic +12.7s
    - L33: RAIN onset (wetness 0.34, forecast 0.62); Heuristic BOX -> INTER (GREEN, wetness 0.34) | gap vs heuristic +43.9s
    - L36: Heuristic BOX -> WET (GREEN, wetness 0.71) | gap vs heuristic +70.1s
    - L37: PPO BOX -> WET (GREEN, wetness 0.84, wear 16%, pit loss 22s) | gap vs heuristic +40.6s
    - L41: SC deployed | gap vs heuristic +44.4s
    - L44: back to GREEN | gap vs heuristic +45.7s
    - L49: Heuristic BOX -> INTER (GREEN, wetness 0.43) | gap vs heuristic +73.9s
