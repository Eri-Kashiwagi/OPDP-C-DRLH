# OPDP-C replication package

This package supports *A Deep Reinforcement Learning-enhanced Hyperheuristic for the On-Demand Pickup and Delivery Problem with Collective Drones*. It includes training and search code, 120 benchmark files, four inference policies, and the nonconvex MIQCP formulation.

## Getting started

Use a Python 3.10 environment and run the commands from the package root. To train DRLH50 with seed 0 and evaluate the resulting actor against ALNS and RANDOM, use the following commands.

```sh
python -m pip install -r requirements.txt
python train.py --methods DRLH50
python evaluate.py --orders 50 --methods DRLH50 ALNS RANDOM --models-dir runs/training --output runs/retrained_main50
```

To evaluate all five methods immediately with the bundled actors, run `python evaluate.py`. The default covers 750 searches at 50 requests. For a smaller first run, `python evaluate.py --datasets lc101 --seeds 0 --output runs/lc101` evaluates all five methods on one instance with the full 1,400 iterations. `python evaluate.py --plan` checks the inputs and reports the task count.

To retrain the three 50-request actors and run the full comparison with those weights, use the following commands.

```sh
python train.py --methods DRLH50 DRLH50_operator_only DRLH50_parameter_only
python evaluate.py --orders 50 --models-dir runs/training --output runs/retrained_five50
```

Per-seed JSON files contain the initial and final costs, final routes, feasibility checks and search wall time. The accompanying CSV files contain iteration numbers, actions, acceptance decisions, best and current costs, and elapsed time. The combined observations are written to `runs/evaluation/summary.csv`. Repeating a command resumes completed searches from its output directory.

## Instances

| Directory | Files | Use |
| --- | ---: | --- |
| `Benchmarks/pdp_200` | 60 | Draw one file uniformly per training episode. Use the first 50 request pairs for the three 50-request policies and the first ten for DRLH10. |
| `Benchmarks/pdp_100` | 30 | Evaluate the first 5, 10, 20, 30 or 50 requests. |
| `Benchmarks/pdp_400` | 30 | Evaluate the first 70, 80 or 100 requests. Sensitivity studies use 100. |

The numbers in the pool names refer to benchmark tasks. Each request comprises a pickup and its linked delivery. Each test pool contains five files from each of the six LC, LR and LRC groups. The loader preserves request pairs, applies zero service times, and scales demands using a reference collective size of six and single-drone capacity of two. File hashes appear in `Benchmarks/manifest.json`.

The data originate from H. Li and A. Lim, “A Metaheuristic for the Pickup and Delivery Problem with Time Windows,” *International Journal on Artificial Intelligence Tools* 12 (2003), 173–186. [Original article](https://doi.org/10.1142/S0218213003001186) · [SINTEF benchmark collection](https://www.sintef.no/projectweb/top/pdptw/li-lim-benchmark/)

## Training and inference

```sh
python train.py
python train.py --methods DRLH50_operator_only DRLH50_parameter_only DRLH10 --seeds 0
```

The default trains DRLH50 using seed 0. The second command completes the other three policies with the same training seed. `--seeds` accepts a list for independent training runs. Each policy uses 12 environments, 1,000 search iterations per episode and a nominal target of 600,000 environment steps. Rollouts contain 512 steps per environment, giving 98 full rollouts and 602,112 steps. A new global best yields a reward of five. Other transitions yield zero.

PPO trains and evaluates on CPU. It uses two 64-unit tanh layers per actor and critic, batch size 512, four optimization epochs, learning rate 0.0002, discount factor 0.995, GAE parameter 0.97, clipping parameter 0.1, value coefficient 0.5 and entropy coefficient 0.03.

| Method | Destroy and repair operators | Removal rate and temperature |
| --- | --- | --- |
| DRLH50, DRLH10 | Sample from PPO | Sample from PPO |
| DRLH50_operator_only | Sample from PPO | Independently uniform over discrete levels |
| DRLH50_parameter_only | Independently uniform over operators | Sample from PPO |
| RANDOM | Independently uniform over operators | Independently uniform over discrete levels |
| ALNS | Adaptive roulette selection | Continuous uniform removal rate and linear cooling |

The full action has six destroy operators, six repair operators, ten removal-rate levels from 0.02 to 0.10, and ten temperature levels from 0.1 to 2.0. Policy inference samples actions from the learned categorical distributions. All methods use matched search seeds 0–4 and seven blocks of 200 iterations. Repair samples up to eight pickup and eight subsequent delivery positions and tests collective sizes at each candidate insertion.

The supplied DRLH10 policy and both ablation policies use the final checkpoints from the study. The DRLH50 policy comes from a seed-0 repeat that reproduced the recorded training returns. All four policies are ready for evaluation. [Model inventory](models/README.md)

```sh
python evaluate.py --orders 5 10 --output runs/small
python evaluate.py --orders 20 30 70 80 100 --output runs/transfer
python evaluate.py --orders 50 --models-dir runs/training --output runs/retrained
```

By default, evaluation looks for the named policy and training seed in `models/`, then in `runs/training/`. Use `--models-dir` to select all learned policies from a specific training run. Training outputs comprise six numerical actor arrays, their checksum, the training seed and step count, and a CSV of mean returns over the latest 100 completed episodes.

For a short installation check, the following commands train and use a policy over 32 transitions in two environments.

```sh
python train.py --short-check --seeds 11
python evaluate.py --methods DRLH50 --models-dir runs/training_check --training-seed 11 --allow-short-training --datasets lr101 --seeds 3 --blocks 1 --iterations-per-block 4 --output runs/evaluation_check
```

## Sensitivity studies

```sh
python sensitivity.py --plan
python sensitivity.py
```

Choose individual studies with `--studies`. Each comparison uses DRLH50 and the 30 instances in the 400-task test pool.

| Option | Levels and protocol |
| --- | --- |
| `deployment` | Fixed deployment cost 50, 100, 200. |
| `transport` | Distance cost per route, an equal mixture, or distance cost per drone. For a collective of size y_c, the cost of traversing arc (i, j) is [1 − β + β y_c] c_ij, with β equal to 0, 0.5 or 1. |
| `battery` | 0.025, 0.030 and 0.035 kWh. Each larger capacity inherits the preceding feasible routes for the same instance and seed. |
| `payload` | Demand multipliers 1, 1.5, 2 and 2.5. Search uses the 50-drone setting. The paper evaluates each raw best set of routes with 100 available drones. The output retains both fleet settings. |
| `distance` | Pickup-to-delivery distance multipliers 1, 1.1, 1.2 and 1.3. Each delivery moves along its pickup–delivery line. Its deadline increases by the added direct travel time. |
| `collective` | Maximum collective size through four. Start at one for the 19 instances passing the single-drone payload screen and at two for the other 11. Each level inherits the same instance and seed’s preceding feasible routes. |

The search budget is 1,400 additional iterations per level. For battery and collective size, a feasibility archive keeps the inherited solution and any better feasible candidate. The other studies start each parameter level independently.

## Exact small-instance model

The `exact/` directory and `solve_exact.py` implement the nonconvex MIQCP used in the small-scale comparison. The defaults are 30 instances at each of 5 and 10 requests, a 3,600-second limit per instance, seed 0 and Gurobi’s NonConvex setting of 2. Time propagation uses a Big-M of 7,200. Load and energy propagation use separate arc-specific bounds. The solver reports incumbent, bound, relative MIP gap and runtime. The published models require a Gurobi license that supports their size.

```sh
python -m pip install -r requirements-gurobi.txt
python solve_exact.py --orders 1 --datasets lc101 --time-limit 20 --output runs/exact_check
python solve_exact.py
```

The one-request installation check solves the same formulation to 135.0982. The bounds-only command calculates the arc-bound ranges for all 60 study instances with NumPy.

```sh
python solve_exact.py --bounds-only --output runs/bounds
```

## Software license

The MIT notice accompanying the OPDP-C software is reproduced in `LICENSE`. The Li & Lim attribution above applies to the benchmark instances. Gurobi is supplied separately under its own license. [Software license](LICENSE)
