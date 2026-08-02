# OPDP-C-DRLH

This repository provides the implementation and pretrained policies associated with **A Deep Reinforcement Learning-enhanced Hyperheuristic for the On-Demand Pickup and Delivery Problem with Collective Drones**.

The code solves the route based On-Demand Pickup and Delivery Problem with Collective Drones (OPDP-C). A fixed size collective serves paired pickup and delivery requests along a common route. Route construction accounts for pickup and delivery precedence, time windows, dynamic payload, fleet availability, collective size, and nonlinear aerodynamic energy consumption.

## Included methods

- **DRLH10**: PPO policy trained with 10 request instances.
- **DRLH50**: PPO policy trained with 50 request instances and used as the primary policy for medium and large experiments.
- **ALNS**: conventional adaptive operator selection baseline.
- **RAND-ALNS**: baseline using uniformly randomized destroy and repair operator selection.
- **Gurobi model**: optional small instance model under `GrbModel`. It requires a separate Gurobi installation and license.

The DRLH controller observes seven search status features and jointly selects a destroy operator, repair operator, removal rate, and simulated annealing temperature. Collective size is enumerated during repair and checked together with route feasibility. The separate fleet neighborhood is disabled in the reported implementation.

## Repository layout

```text
OPDP-C-DRLH/
├── ALNS/                 ALNS core, solution classes, and neighborhood operators
├── DR/                   Gymnasium environment and PPO controller interface
├── GrbModel/             optional Gurobi formulation for small instances
├── Ins/                  instance, graph, route parameter, and energy definitions
├── Benchmarks/
│   ├── pdp_100/
│   ├── pdp_200/
│   └── pdp_400/
├── models/
│   ├── DRLH10.zip
│   └── DRLH50.zip
├── docs/
│   ├── ALGORITHM.md
│   └── REPRODUCIBILITY.md
├── experiment.py         experiment implementation
└── run.py                command line entry point
```

## Installation

Python 3.10 is recommended. Create an isolated environment and install the dependencies from the repository root.

```bash
python -m venv .venv
```

Linux or macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The pretrained policies were saved with Stable Baselines3 2.9.0 and Gymnasium 1.3.0. Gurobi is optional and is imported only when `--gurobi` is supplied.

## Quick start

Run DRLH50 on the first 10 requests of `lc101`:

```bash
python run.py --model DRLH50 --orders 10
```

Run DRLH10 on the same instance:

```bash
python run.py --model DRLH10 --orders 10
```

Compare DRLH50, ALNS, and RAND-ALNS:

```bash
python run.py --method all --model DRLH50 --orders 20 --datasets lc101
```

Results are written to `results/` unless another directory is supplied with `--output`.

## Common options

```text
--model DRLH10|DRLH50
--method drlh|alns|rand-alns|all
--orders N [N ...]
--benchmark pdp_100|pdp_200|pdp_400
--datasets INSTANCE [INSTANCE ...]
--paper-datasets
--all-datasets
--collective-limit L
--seeds SEED [SEED ...]
--epochs 7
--iterations 200
--time-limit 3600
--output PATH
--no-records
--quiet
```

`--paper-datasets` selects the 30 instances used in the paper. `--all-datasets` uses every file in the selected benchmark directory. When neither is supplied, the default test is `lc101` from `pdp_100` so that the first run remains manageable.

## Paper experiment examples

Small scale comparison with DRLH10:

```bash
python run.py --method all --model DRLH10 --orders 5 10 --benchmark pdp_100 --paper-datasets
```

Medium scale comparison with DRLH50:

```bash
python run.py --method all --model DRLH50 --orders 20 30 50 --benchmark pdp_100 --paper-datasets
```

Large scale comparison with DRLH50:

```bash
python run.py --method all --model DRLH50 --orders 70 80 100 --benchmark pdp_400 --paper-datasets
```

The reported search budget is seven epochs of 200 iterations. The examples retain this default. Full experiments can take considerable CPU time.

## Training

The bundled policies can be used directly. To train a new 10 request policy:

```bash
python run.py --stage train --train-order 10 --train-benchmark pdp_400 --total-timesteps 600000 --output results/train10
```

To train and immediately evaluate a new 50 request policy:

```bash
python run.py --stage all --train-order 50 --orders 50 --benchmark pdp_100 --paper-datasets --output results/train50
```

Newly trained models are saved under the selected output directory and do not overwrite the bundled policies unless `--output-model` explicitly points to one of them.

## Data and model provenance

See [DATASETS.md](DATASETS.md) for benchmark attribution and [MODEL_CARD.md](MODEL_CARD.md) for model metadata and SHA256 checksums. The implementation follows the PPO based DR-ALNS control architecture and extends it with the OPDP-C route representation, problem specific operators, collective size reconstruction, and integrated feasibility evaluation.

## Reproducibility notes

- Run commands from the repository root.
- The default random seed is 0.
- CPU execution is used when loading pretrained policies to keep runs portable.
- Individual iteration records are stored as Excel workbooks. Use `--no-records` to retain only summary output.
- The default maximum collective size is 4 and the common initial solution uses a collective limit of 2.
- Exact Gurobi results require a compatible `gurobipy` installation and a valid license.

## License

The software is released under the MIT License; see [LICENSE](LICENSE). The benchmark files retain their original attribution, and users should independently confirm any conditions that apply to redistribution or downstream use of those data.

## Citation

The manuscript is currently under submission. Citation metadata is provided in `CITATION.cff` and should be updated with the journal, volume, pages, and DOI after publication.
