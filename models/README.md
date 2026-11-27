# Policy inventory

The study used one training seed (0) and 602,112 environment steps per policy. Each included directory contains six float32 NumPy arrays for the actor and a JSON file documenting the action dimensions, training seed, step count and array checksum. Evaluation reconstructs Stable Baselines3’s categorical policy from these tensors. The critic and optimizer are needed only during training.

| Policy | Requests | Origin of supplied inference tensors |
| --- | ---: | --- |
| DRLH50 | 50 | Seed-0 repeat of the original training protocol used to record episode returns for Figure 2. All 97 recorded mean-return points match the original training curve exactly. |
| DRLH50_operator_only | 50 | Final checkpoint used in the published operator-only evaluation. |
| DRLH50_parameter_only | 50 | Final checkpoint used in the published parameter-only evaluation. |
| DRLH10 | 10 | Final checkpoint used to evaluate the 5- and 10-request instances in the study. |

The actor conversion was verified on 128 observations for each included model. The source and portable actors gave identical logits and identical greedy and stochastic actions under all five search seeds.

For DRLH50, we also reconstructed the seven policy inputs from the recorded search states for 30 instances, five seeds and 1,400 iterations at 50 requests. The supplied actor reproduced all 210,000 recorded four-component actions. An end-to-end search on lc101 with seed 0 additionally reproduced all 1,400 current and best costs, all action and acceptance decisions, the final routes and the final objective of 2728.0912.

## Evaluating the ten-request policy

The following command evaluates the supplied DRLH10 policy on the small instances.

```sh
python evaluate.py --methods DRLH10 --orders 5 10 --output runs/drlh10
```

## Checkpoint identification

These SHA-256 values identify the original evaluation checkpoints and the DRLH50 repeat used in this package.

| Checkpoint | SHA-256 |
| --- | --- |
| Original DRLH50 | `44be11d50c90c98b58117ab688a52f6b7cfca2f854d3ca966d58a69b7f2bd9d5` |
| DRLH50 training repeat | `a51f4fdef036272bb00d437fe32c3852c187bb2bed88e9a3a2e4073f387afef3` |
| Original operator-only | `5d2460630e366b03a55a7c46836ee982ae9259ee20f98014b9c6fd09abccad57` |
| Original parameter-only | `9577798ba8b53006dd56fbae7766fe82324979068a6a40a785bc73659d392092` |
| Original DRLH10 | `091db70af8946c0ce14e0d39c252619c3128ac9e084d7662e7d06a6e18a31319` |
