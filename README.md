# PitWall RL v2 — Real-Time Stochastic F1 Race Strategy (`RaceStrategy-v1`)

[![Environment](https://img.shields.io/badge/Gymnasium-RaceStrategy--v1-E10600.svg)](#3-racestrategy-v1--stochastic-interlagos-mdp)
[![State Space](https://img.shields.io/badge/State%20Space-%E2%84%9D%C2%B9%C2%B3%20Normalized-0EA5E9.svg)](#31-observation-space-13-normalized-features)
[![Action Space](https://img.shields.io/badge/Action%20Space-Discrete(8)%20S%7CM%7CH%7CI%7CW-F59E0B.svg)](#32-action-space--stochastic-f1-physics)
[![RL Agents](https://img.shields.io/badge/Agents-PPO--Clip%20%2B%20GAE%20%7C%20Double--DQN-00E5A8.svg)](#2-50-seed-unseen-stochastic-benchmark)
[![Broadcast UI](https://img.shields.io/badge/Broadcast%20UI-1080p%2060%20FPS-8B5CF6.svg)](#4-quickstart--commands)
[![Tests](https://img.shields.io/badge/pytest-88%20passed-22C55E.svg)](#4-quickstart--commands)

**PitWall RL v2** trains deep reinforcement learning agents (**PPO-Clip + GAE** and **Double-DQN**) to act as real-time Formula 1 Pit Wall strategists across 50-lap Grands Prix at **Autódromo de Interlagos** under **Dynamic Markovian Weather**, **Safety Cars (`SC` / `VSC`)**, **Traffic / Dirty Air**, and **FIA Sporting Regulations**.

Where static 1-stop/2-stop schedules collapse in mixed weather and forecast-blind reactive rules fall for brief dry lulls, the trained RL policies exploit a noisy 5-lap weather radar, cheap Safety Car pit windows (`11.0s` vs. `22.0s`), and undercut/overcut traffic windows — saving **`+60.1s` per race** over a weather- and SC-aware **`ReactiveHeuristicBot`** across 50 unseen stochastic seeds.

![PitWall RL v2 — Safety Car Cheap Pit Window at Interlagos (Seed 20043)](docs/figures/pitwall_v1_sc_window.png)

![PitWall RL v2 — 1-Lap Anticipatory Rain Undercut via 5-Lap Forecast Radar (Seed 20003)](docs/figures/pitwall_v1_rain_undercut.png)

> **60 FPS 1080p H.264 Broadcast Demo Clips:**
> - [`docs/videos/pitwall_v1_seed20003.mp4`](docs/videos/pitwall_v1_seed20003.mp4) — *Seed 20003 (`+142.9s` PPO win):* 1-lap anticipatory rain undercut + holding `INTER` through a false-dry lull before a `0.77` downpour.
> - [`docs/videos/pitwall_v1_seed20043.mp4`](docs/videos/pitwall_v1_seed20043.mp4) — *Seed 20043 (`+42.4s` PPO win):* Forecast rain undercut + Lap 45 cheap **`11.0s` Safety Car** pit stop onto fresh `INTER`.

---

## 1. Emergent F1 Pit Wall Behaviors

All three competitors (**PPO-Clip + GAE**, **Double-DQN**, and **`ReactiveHeuristicBot`**) race synchronously under **Common Random Numbers** — facing the exact same weather trajectory, forecast noise, and Safety Car incidents on every seed:

- **Anticipatory Rain Undercut (`seed = 20003`, Lap 13):** While the track is still `0%` dry (`SLICK ZONE`), PPO reads the rising `forecast_5lap` radar (`29% -> 49%`) and boxes one lap early for green `INTER` tires (`-11.8s` temporary deficit). When rain hits on Lap 14 (`26%` wetness), `ReactiveHeuristicBot` gets caught on slicks and loses `24.2s` in a single lap, vaulting PPO to a **`+12.4s` lead**.
- **Rejecting the "False-Dry Trap" (`seed = 20003`, Laps 31–42):** When track wetness briefly dips to `14%` between storm cells, the forecast-blind `ReactiveHeuristicBot` switches to `MEDIUM` slicks — right before a `77%` Interlagos downpour forces it into 6 total stops. PPO reads the incoming rain forecast, fits fresh `INTER` tires on Lap 31, crosses over early to `SOFT` on Lap 45, and wins by **`+142.9s`**.
- **Cheap Safety Car Pit Window (`seed = 20043`, Lap 45):** When a late Safety Car deploys (cutting pit-lane time loss from **`22.0s` to `11.0s`**) as rain returns, PPO times a cheap `11.0s` stop onto fresh `INTER` tires on Lap 45 right before the green-flag restart to win by **`+42.4s`**.
- **Dry Attack into Tropical Deluge (`seed = 20016`, Laps 1–50):** Both RL agents run high-pace `SOFT` stints in the dry opening half, anticipate the Lap 33 storm onset onto `INTER`, and escalate to blue **`FULL WET`** tires as wetness peaks at `97.3%` (`+67.1s` PPO / `+72.2s` Double-DQN ahead of Heuristic).

---

## 2. 50-Seed Unseen Stochastic Benchmark

Strict seed hygiene separates **Training** (`>= 42,000,000`), **Validation** (`10,000..10,063`), and **Unseen Test Evaluation** (`20,000..20,049`). Full per-seed logs and highlight timelines live in [`results/v1/benchmark.md`](results/v1/benchmark.md) and [`results/v1/highlight_seeds.json`](results/v1/highlight_seeds.json).

### Overall Performance (`50 Unseen Seeds: 20000..20049`)

| Policy | Paradigm | Mean Return | Mean Race Time (s) | Time Saved vs. Heuristic (s) | DNF (%) | FIA Compliance (%) | Mean Pits |
|:---|:---:|---:|---:|---:|---:|---:|---:|
| **PPO-Clip + GAE** | On-Policy Actor-Critic | **-248.2** | **4,765.9** | **+60.1 s** | **2.0%** | **98.0%** | 3.26 |
| **Double-DQN** | Off-Policy Value-Based | **-259.1** | **4,776.9** | **+49.1 s** | **2.0%** | **98.0%** | 2.68 |
| **ReactiveHeuristicBot** | Weather + SC Rule Baseline | -307.6 | 4,826.0 | — | 2.0% | 98.0% | 2.12 |
| **Random** | Uniform Stochastic | -1,051.3 | 5,635.6 | -860.6 s | 28.0% | 72.0% | 27.16 |

> Across all 50 unseen races, **PPO-Clip + GAE** saves **`+60.1s`** over `ReactiveHeuristicBot` and **`+11.0s`** over **Double-DQN**, winning every race regime:

### Regime Breakdown

| Race Regime | Seeds | PPO Time (s) | Double-DQN Time (s) | Heuristic Time (s) | PPO Saved vs. Heuristic | DDQN Saved vs. Heuristic | RL FIA (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **Dry Green** | 9 | **4,590.7** | 4,598.1 | 4,650.7 | **+60.0 s** | +52.6 s | 100.0% |
| **Safety Car (Dry)** | 10 | **4,703.7** | 4,708.1 | 4,759.7 | **+56.0 s** | +51.7 s | 100.0% |
| **Wet / Mixed Weather** | 31 | **4,839.2** | 4,853.6 | 4,900.7 | **+61.5 s** | +47.2 s | 96.8% |
| **Wet + SC/VSC Overlap** *(subset)* | 18 | **4,905.6** | 4,914.7 | 4,959.4 | **+53.7 s** | +44.7 s | 100.0% |

---

## 3. `RaceStrategy-v1` — Stochastic Interlagos MDP

Implemented in [`src/envs/race_strategy_env_v1.py`](src/envs/race_strategy_env_v1.py) (with declarative parameters in [`src/envs/race_v1_config.py`](src/envs/race_v1_config.py) and pure physics/schedule generators in [`src/envs/race_v1_dynamics.py`](src/envs/race_v1_dynamics.py)).

### 3.1. Observation Space (`13` Normalized Continuous Features)

| Idx | Feature | Bounds | Physical & Strategic Meaning |
|---:|:---|:---:|:---|
| `0` | `lap_progress` | `[0, 1]` | `current_lap / 50` |
| `1` | `tire_wear` | `[0, 1]` | Accumulated degradation (`0.0 = fresh`, `1.0 = puncture DNF`) |
| `2` | `compound_code` | `[0, 1]` | `{SOFT, MEDIUM, HARD, INTER, WET} -> {0.0, 0.25, 0.50, 0.75, 1.0}` |
| `3` | `fuel_ratio` | `[0, 1]` | Remaining fuel mass ratio (`fuel_kg / 100.0`, `0.033 s/kg` mass penalty) |
| `4` | `pit_stops` | `[0, 1]` | Normalized pit count `min(1.0, pit_stops / 5.0)` |
| `5` | `last_lap_delta` | `[-1, 1]` | `clip((last_lap_time - 90.0) / 60.0, -1, 1)` |
| `6` | `fia_rule_satisfied` | `{0, 1}` | `1.0` once `>= 2` dry compounds used **or** waived by fitting `INTER`/`WET` |
| `7` | `track_wetness` | `[0, 1]` | Instantaneous Interlagos surface water level |
| `8` | `forecast_5lap` | `[0, 1]` | Noisy 5-lap lookahead of mean upcoming wetness ($\sigma = 0.08$) |
| `9` | `is_vsc` | `{0, 1}` | `1.0` when Virtual Safety Car is active (`14.0s` pit loss) |
| `10` | `is_sc` | `{0, 1}` | `1.0` when full Safety Car is active (`11.0s` pit loss) |
| `11` | `traffic` | `[0, 1]` | Dirty-air / car-ahead density (`> 0.5` adds up to `+0.8s/lap` & `+18%` wear) |
| `12` | `neutral_laps_left` | `[0, 1]` | Remaining neutralization laps `/ 4.0` |

### 3.2. Action Space & Stochastic F1 Physics

- **8 Discrete Actions (`Discrete(8)`):** `0: PUSH`, `1: BALANCED`, `2: CONSERVE`, `3: PIT_SOFT` (Red), `4: PIT_MEDIUM` (Yellow), `5: PIT_HARD` (White), `6: PIT_INTER` (Green), `7: PIT_WET` (Blue).
- **Compound-to-Wetness Crossovers:**
  - **Slicks (`S`, `M`, `H`):** Optimal for `wetness <= 0.20`; steep `+70 s/unit` pace cliff and spin/crash DNF hazard above `0.25`.
  - **Intermediate (`I`):** Optimal in `0.20 <= wetness <= 0.65`; overheats up to `6x` wear rate on bone-dry tarmac (`< 0.10`).
  - **Full Wet (`W`):** Optimal and zero spin risk for `wetness >= 0.65`; heavy drag penalty and rapid wear on dry/damp asphalt.
- **Real FIA Wet-Race Regulation:** Mandatory 2-dry-compound requirement in dry races (`-100.0` DSQ penalty if violated; `+20.0` legal finish bonus), automatically **waived** whenever `INTER` or `WET` tires are used.
- **Safety Car (`SC`) & Virtual Safety Car (`VSC`):** Incident probability scales with track wetness; pit-lane loss drops from **`22.0s` (`GREEN`)** to **`14.0s` (`VSC`)** and **`11.0s` (`SC`)** while lap times are neutralized and tire/fuel burn drop.

---

## 4. Quickstart & Commands

### Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Launch the Live 1080p F1 Broadcast Pit Wall (`RaceStrategy-v1`)

```bash
# Default highlight seed 20003 (+142.9s forecast rain undercut & false-dry masterclass)
python scripts/run_pitwall_v1.py

# Seed 20043 (tight thriller featuring the Lap 45 cheap 11.0s Safety Car pit stop)
python scripts/run_pitwall_v1.py --seed 20043 --speed 2.0
```

**Live Interactive Controls:** `[SPACE]` Pause/Resume · `[→]` +1 Lap · `[1–4]` Speed (`1x`, `2x`, `4x`, `8x`) · `[S]` Cycle Highlight Seeds (`20003` → `20043` → `20016`) · `[F]` Toggle 5-Lap Forecast Radar · `[R]` Restart.

### Benchmark, Retrain, Export 60 FPS MP4s & Run Tests

```bash
# Evaluate PPO, Double-DQN, ReactiveHeuristicBot, and Random across 50 unseen seeds
python scripts/benchmark_v1.py

# Export clean broadcast-mode 1080p 60 FPS H.264 MP4 clips + 1080p PNG screenshots
python scripts/record_pitwall_v1_video.py --phase2-bundle

# Retrain vectorized PPO-Clip + GAE and Double-DQN from scratch
python scripts/train_ppo_v1.py --episodes 30000 --seed 42
python scripts/train_dqn_v1.py --episodes 12000 --seed 42

# Run the complete v0 + v1 + UI test suite (88 tests)
pytest -q
```

### Repository Structure

```text
pitwall-rl/
├── checkpoints/                 # Trained RaceStrategy-v1 weights (v1_ppo.pt, v1_ddqn.pt)
├── docs/
│   ├── figures/                 # 1080p v2 broadcast PNGs + 300 DPI v0 academic plots
│   └── videos/                  # 60 FPS 1080p H.264 MP4 showcase clips (20003 & 20043)
├── models/                      # Preserved v1.0-academic RaceStrategy-v0 weights
├── results/v1/                  # 50-seed unseen benchmark tables & highlight seed logs
├── scripts/                     # CLI entry points (run_pitwall_v1, record_pitwall_v1_video, benchmark_v1, train_*_v1)
├── src/
│   ├── agents/                  # PPOAgentV1, DQNAgentV1, ReactiveHeuristicBot (+ v0 agents)
│   ├── envs/                    # RaceStrategy-v1 (config, dynamics, env) + untouched RaceStrategy-v0
│   ├── evaluation/              # Common-random-numbers race runner, regime classifier, highlight scorer
│   ├── training/                # Lock-step vectorized environment runner & disjoint seed ranges
│   └── ui/                      # 1920x1080 60 FPS F1 Broadcast UI (pitwall_v1_ui, interlagos_renderer_v1, race_playback_v1)
└── tests/                       # 88 unit, determinism, Markov, checkpoint & headless UI tests
```

---

## 5. Academic Baseline (`v1.0-academic` — `RaceStrategy-v0`)

This project originated as a 3-stage academic benchmark for **Artificial Intelligence (GBC063 — UFU)**. The exact original deterministic benchmark (`RaceStrategy-v0`, $\mathcal{S} \subset \mathbb{R}^7$, $\mathcal{A} = \mathrm{Discrete}(6)$ dry compounds only) is permanently preserved under the annotated Git tag **`v1.0-academic`** and remains 100% runnable and tested alongside `v1`:

- **Reproduce or checkout the academic release:** `git checkout v1.0-academic` (or run `python scripts/compare_agents.py` and `python scripts/run_pitwall_ui.py` directly on `main` — all `v0` environments, [`models/`](models/) checkpoints, figures in [`docs/`](docs/), and `v0` tests are kept intact).
- **Academic `RaceStrategy-v0` Summary (`20` evaluation seeds `42..61`):** Both **Double-DQN** (`-57.40`, `4,577.40s`) and **PPO-Clip + GAE** (`-58.04`, `4,578.04s`) independently discovered an aggressive **`2-Stop M -> S -> S`** strategy at `100%` FIA compliance and `0%` DNF, beating the deterministic 1-stop `M -> H` baseline (`4,647.96s`) by **`~70.5s`**.

![Academic Baseline v0 — PPO vs. Double-DQN Learning Curves](docs/figures/ppo_vs_dqn_learning_curves.png)

---

## 6. References

1. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
2. **Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016).** *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR.
3. **Van Hasselt, H., Guez, A., & Silver, D. (2016).** *Deep Reinforcement Learning with Double Q-Learning*. AAAI.
4. **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
5. **Heilmeier, A., Graf, M., & Lienkamp, M. (2018).** *A Race Simulation for Strategy Decisions in Circuit Motorsports*. 21st IEEE ITSC, pp. 2986–2993.
6. **Fédération Internationale de l'Automobile (FIA).** *Formula One Sporting Regulations* — Dry-weather two-compound requirement and wet-weather (`INTER` / `WET`) exemption.
