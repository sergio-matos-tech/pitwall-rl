# PitWall RL · Stochastic Formula 1 strategy

PPO and Double-DQN make lap-by-lap tyre and pace calls at Interlagos as rain, Safety Cars, and dirty air change the race. Click the replay below to watch PPO box for intermediates one lap before the rain arrives.

[![Interlagos replay 20003. On lap 13, PPO boxes for intermediates on a dry track. Lap 14 starts at 26% track wetness.](docs/figures/pitwall_v1_rain_undercut_crop.png)](https://github.com/sergio-matos-tech/pitwall-rl/blob/v2.0/docs/videos/pitwall_v1_seed20003.mp4)

## How much faster?

**PPO gained 1.9 s on average against a forecast-aware heuristic** across 49 joint finishes (95% paired bootstrap CI **−4.8 to +9.4 s**, **22/49** wins). The interval spans zero. The same checkpoint gained 60.1 s against the forecast-blind reactive bot. Both heuristics and both learned policies retired on the same seed, 20036.

| PPO reference | Joint finishes | PPO wins | Mean seconds saved | 95% CI |
| --- | ---: | ---: | ---: | ---: |
| ForecastAwareHeuristicBot | 49 | 22 | +1.9 | −4.8 to +9.4 |
| ReactiveHeuristicBot | 49 | 47 | +60.1 | +50.9 to +69.9 |
| Double-DQN | 49 | 37 | +11.0 | +4.6 to +17.5 |
| Fixed three-stop, dry-green only | 9 | 2 | −4.0 | −9.0 to −0.8 |

These are seeded simulator results with the released checkpoints. The forecast-aware baseline uses the same forecast scalar and remaining neutralization laps and was calibrated on a separate 64-seed validation split. Under a strict fuel budget, frozen PPO retired for fuel exhaustion in **45/50** races. [Full benchmark, validation protocol, and sensitivity audit](results/v1/benchmark.md)

## Run the pit wall

Use Python 3.14. The checkout includes both checkpoints.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python scripts/run_pitwall_v1.py
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`, or invoke `.\.venv\Scripts\python.exe` directly for the last two commands.

**Space** pauses, **→** steps a lap, **1–4** changes playback speed, **S** switches highlight seeds, and **F** toggles the circuit radar. The timing view replays a rollout of the local checkpoints. The policy panel shows the scalar that entered each learned policy, and the realized overlay shows what happened next.

## Architecture

| Layer | Responsibility |
| --- | --- |
| [Simulator](src/envs/race_strategy_env_v1.py) | 50-lap Gymnasium environment with seeded weather and SC/VSC schedules, tyre, fuel, and traffic dynamics |
| [Policies](src/agents/) | PPO-Clip + GAE, Double-DQN, reactive and forecast-aware rules |
| [Evaluation](src/evaluation/) | Common random numbers, regime classification, paired seed statistics, and frozen-checkpoint sensitivity |
| [Broadcast](src/ui/) | Pygame replay and policy telemetry, also used by the headless screenshot and MP4 exporter |

![Paired PPO finish-time deltas against forecast-aware, reactive, Double-DQN, and dry fixed baselines](docs/figures/pitwall_v1_paired_deltas.png)

[Technical notes](docs/TECHNICAL_NOTES.md) cover the 13-feature observation, actions, seed splits, assumptions, and reproduction commands. The earlier broadcast is preserved at [v2.0](https://github.com/sergio-matos-tech/pitwall-rl/tree/v2.0), and the deterministic UFU coursework at [v1.0-academic](https://github.com/sergio-matos-tech/pitwall-rl/tree/v1.0-academic).
