# Reproducibility guide

## Reported default configuration

| Setting | Value |
|---|---:|
| Available drones | 50 |
| Maximum collective size | 4 |
| Single drone payload capacity | 2 kg |
| Battery budget | 0.030 kWh |
| Fixed deployment cost | 100 |
| Distance cost coefficient | 1 |
| Initial solution collective limit | 2 |
| Search budget | 7 epochs × 200 iterations |
| PPO state dimension | 7 |
| PPO training steps | 600,000 target steps |
| PPO parallel environments | 12 |
| Random seed | 0 |

The model archive reports 600,000 timesteps for DRLH10 and 602,112 saved timesteps for DRLH50. The latter exceeds the target slightly because vectorized PPO rollout sizes determine the actual stopping boundary.

## Suggested reproduction sequence

1. Verify installation with `python run.py --help`.
2. Run one instance with `python run.py --model DRLH50 --orders 10`.
3. Compare all heuristic methods on one instance.
4. Run the 30 paper instances for the desired request sizes.
5. Enable Gurobi only for the small instance experiment and only after confirming the license.

## Outputs

The experiment directory contains:

- one summary workbook for each request size, selected DRLH policy, and collective limit;
- optional instance level iteration workbooks;
- PPO checkpoints and logs when training is enabled.

Existing workbooks with matching dataset, seed, method, and collective limit may be reused by the experiment script. Use a fresh output directory when an entirely new run is required.

## Integrity checks

Verify the pretrained files before running:

```powershell
Get-FileHash models\DRLH10.zip -Algorithm SHA256
Get-FileHash models\DRLH50.zip -Algorithm SHA256
```

Expected values are listed in `MODEL_CARD.md`.
