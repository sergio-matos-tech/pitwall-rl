# RaceStrategy-v1 technical notes

## Environment and policy inputs

The simulator pre-draws the exogenous schedule at reset. On the same seed, policies face identical weather, neutralization, and incident draws. The transition is deterministic given the internal state, schedule, and action. Policies receive a partial observation.

| Index | Feature | Encoding |
| ---: | --- | --- |
| 0 | `lap_progress` | Completed laps / 50 |
| 1 | `tire_wear` | Accumulated wear in [0, 1] |
| 2 | `compound_code` | SOFT, MEDIUM, HARD, INTER, WET map to 0, 0.25, 0.50, 0.75, 1 |
| 3 | `fuel_ratio` | Remaining fuel / initial fuel |
| 4 | `pit_stops` | Stops / 5, capped at 1 |
| 5 | `last_lap_delta` | (Last lap time − base lap time) / 60 s, clipped to [−1, 1] |
| 6 | `fia_rule_satisfied` | Two dry compounds credited or wet-weather tyre waiver |
| 7 | `track_wetness` | Current surface water level in [0, 1] |
| 8 | `forecast_5lap` | Realized mean of the next five laps’ wetness plus Gaussian noise (σ = 0.08), clipped to [0, 1] |
| 9 | `is_vsc` | Virtual Safety Car active |
| 10 | `is_sc` | Safety Car active |
| 11 | `traffic` | Dirty-air density proxy in [0, 1] |
| 12 | `neutral_laps_left` | Remaining neutralization laps / 4, capped at 1 |

The forecast is a synthetic lookahead proxy. Its noise models imperfect information, while the simulator supplies the realized future mean. The SC/VSC input gives the exact remaining duration within the normalized horizon. The forecast-aware bot and the learned policies receive both inputs. In the broadcast, the scalar is shown as a decimal and the per-lap bars are labeled **REPLAY OVERLAY (REALIZED)**.

Actions are PUSH, BALANCED, CONSERVE, and pit for SOFT, MEDIUM, HARD, INTER, or WET. A pit call costs 22 s under green, 14 s under VSC, or 11 s under SC. The entry lap uses the old compound for timing and incident risk, then the new compound takes effect. The simulator approximates pack effects with stochastic traffic and a neutralized pace floor. Reward charges time relative to a 90 s base lap and adds terminal terms for the tyre rule and DNFs.

## Experiment protocol

- **Training and selection.** PPO and DDQN use disjoint training episode seeds and greedy checkpoint selection on seeds 10000–10063. The released checkpoints contain configuration, training seed, and validation metadata.
- **Forecast-aware baseline.** A 48-candidate grid varies crossover, dry-stint wear, and neutralized-stop thresholds. It selects the highest mean return on 10000–10063, with grid order breaking ties. The checked-in calibration contains the full grid, results, and selected thresholds. The benchmark reads that frozen configuration and never fits on the test split.
- **Held-out evaluation.** Seeds 20000–20049 use the released dynamics. Pairwise time deltas use joint finishers. The paired bootstrap resamples race seeds for fixed checkpoints. DNF uses all entered races and tyre-rule compliance uses finishers. Dry-green uses the benchmark regime classifier (fewer than three laps at ≥20% wetness and zero SC/VSC laps). The fixed three-stop script was examined during the v2.0 audit and serves as a dry-green diagnostic.
- **Sensitivity.** The strict-fuel variant retires the car on the first attempted lap whose prescribed burn exceeds fuel remaining. The post-lap-tyre variant credits only compounds driven on completed laps and feeds the changed compliance flag back to the frozen policy. The report shows both switches individually and together. A DNF has no `fuel_at_finish`, and its final attempted lap carries no `tyre_used` if incomplete. Each row’s mean finish time uses its own survivors.

[Calibration artifact](../results/v1/forecast_calibration.json) · [Benchmark report](../results/v1/benchmark.md) · [Machine-readable results](../results/v1/benchmark.json)

## Reproduce

From the project root in the pinned Python environment:

```bash
# Optional validation-only calibration reproduction, in a separate file
python scripts/benchmark_v1.py --calibrate-forecast --forecast-config results/v1/validation-recheck.json

# Full benchmark, sensitivity audit, and chart using the frozen release configuration
python scripts/benchmark_v1.py --plot docs/figures/pitwall_v1_paired_deltas.png

# Capture only the README preview
python scripts/record_pitwall_v1_video.py --rain-undercut-crop

# CI checks
python -m pip check
python -m ruff check --select E9,F63,F7,F82 src tests
python -m pytest -q -p no:cacheprovider
python scripts/run_pitwall_v1.py --check-headless
python scripts/benchmark_v1.py --smoke
```

The benchmark smoke covers one dry and one mixed seed and writes no result files. The replay parity test compares every action and cumulative lap time for PPO, DDQN, and the reactive heuristic on seed 20003. For headless environments use `SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`, `MPLBACKEND=Agg`, and `OMP_NUM_THREADS=1`, as in the [CI job](../.github/workflows/ci.yml).

## Methods

- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
- van Hasselt et al., [Deep Reinforcement Learning with Double Q-Learning](https://arxiv.org/abs/1509.06461)
- FIA, [2025 Formula One Sporting Regulations, Art. 30.5](https://api.fia.com/system/files/documents/fia_2025_formula_1_sporting_regulations_-_issue_5_-_2025-04-30.pdf#page=37)
