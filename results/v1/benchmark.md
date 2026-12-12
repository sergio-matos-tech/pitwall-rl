**Overall (all seeds)** — 50 races (seeds 20000..20049)

| Policy | Mean return | Mean race time (s) | Time saved vs Heuristic (s) | DNF % | FIA % | Pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -248.2 | 4765.9 | +60.1 | 2.0 | 98.0 | 3.26 |
| Double-DQN | -259.1 | 4776.9 | +49.1 | 2.0 | 98.0 | 2.68 |
| ReactiveHeuristicBot | -307.6 | 4826.0 | — | 2.0 | 98.0 | 2.12 |
| Random | -1051.3 | 5635.6 | -860.6 | 28.0 | 72.0 | 27.16 |

**Dry Green** — 9 races (seeds 20000..20049)

| Policy | Mean return | Mean race time (s) | Time saved vs Heuristic (s) | DNF % | FIA % | Pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -70.7 | 4590.7 | +60.0 | 0.0 | 100.0 | 3.11 |
| Double-DQN | -78.1 | 4598.1 | +52.6 | 0.0 | 100.0 | 2.33 |
| ReactiveHeuristicBot | -130.7 | 4650.7 | — | 0.0 | 100.0 | 1.00 |
| Random | -992.5 | 5512.5 | -861.8 | 0.0 | 100.0 | 29.67 |

**Safety Car (dry)** — 10 races (seeds 20000..20049)

| Policy | Mean return | Mean race time (s) | Time saved vs Heuristic (s) | DNF % | FIA % | Pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -183.7 | 4703.7 | +56.0 | 0.0 | 100.0 | 3.20 |
| Double-DQN | -188.1 | 4708.1 | +51.7 | 0.0 | 100.0 | 2.20 |
| ReactiveHeuristicBot | -239.7 | 4759.7 | — | 0.0 | 100.0 | 1.00 |
| Random | -1077.3 | 5597.3 | -837.6 | 0.0 | 100.0 | 32.10 |

**Wet / Mixed** — 31 races (seeds 20000..20049)

| Policy | Mean return | Mean race time (s) | Time saved vs Heuristic (s) | DNF % | FIA % | Pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -320.6 | 4839.2 | +61.5 | 3.2 | 96.8 | 3.32 |
| Double-DQN | -334.5 | 4853.6 | +47.2 | 3.2 | 96.8 | 2.94 |
| ReactiveHeuristicBot | -380.9 | 4900.7 | — | 3.2 | 96.8 | 2.81 |
| Random | -1060.0 | 5723.2 | -873.5 | 45.2 | 54.8 | 24.84 |

**Wet/Mixed with SC/VSC (subset of Wet)** — 18 races (seeds 20000..20049)

| Policy | Mean return | Mean race time (s) | Time saved vs Heuristic (s) | DNF % | FIA % | Pits |
|:--|--:|--:|--:|--:|--:|--:|
| PPO-Clip + GAE | -385.6 | 4905.6 | +53.7 | 0.0 | 100.0 | 3.56 |
| Double-DQN | -394.7 | 4914.7 | +44.7 | 0.0 | 100.0 | 3.11 |
| ReactiveHeuristicBot | -439.4 | 4959.4 | — | 0.0 | 100.0 | 3.11 |
| Random | -1145.0 | 5785.5 | -891.2 | 38.9 | 61.1 | 26.44 |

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
