# Pretrained models

The `models` directory contains the two PPO policies reported in the computational study.

| File | Training request size | Training steps | Observation | Action |
|---|---:|---:|---|---|
| `DRLH10.zip` | 10 | 600,000 | 7 search status features | destroy operator, repair operator, removal rate, SA temperature |
| `DRLH50.zip` | 50 | 602,112 saved timesteps | 7 search status features | destroy operator, repair operator, removal rate, SA temperature |

Both policies use Stable Baselines3 2.9.0, Gymnasium 1.3.0, PPO with `n_steps=512`, `batch_size=512`, `n_epochs=4`, `gamma=0.995`, `gae_lambda=0.97`, and learning rate `2e-4`.

The policies were trained on 60 instances drawn from the benchmark directory `Benchmarks/pdp_400`, which corresponds to the 200 request training pool used in the paper. The directory label follows the source benchmark naming convention based on service nodes.

SHA256 checksums:

```text
DRLH10.zip  5270532F2F8D0B6612FF2C849C74AAB9B8E1E470352B8D04584EA243108404FB
DRLH50.zip  F0992667D6CAF67BD16F4D042D22655A897773744DD81C4B6791FBB7B537FE59
```

The model files should be loaded through `run.py`, which configures the matching seven dimensional observation space and four component action space.
