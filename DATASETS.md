# Benchmark data

The repository includes the pickup and delivery problem with time windows instances used to construct the OPDP-C experiments.

| Directory | Files | Use in this project |
|---|---:|---|
| `Benchmarks/pdp_100` | 56 | Small instance evaluation and truncated request sets |
| `Benchmarks/pdp_200` | 60 | Additional benchmark pool |
| `Benchmarks/pdp_400` | 60 | 200 request source pool used for policy training and larger evaluations |

The experiment loader reads the first requested number of paired pickup and delivery requests from an instance. For example, `--orders 50` extracts 50 paired requests while preserving their pickup and delivery relationship.

The benchmark instances originate from:

> Li, H., and Lim, A. (2003). A Metaheuristic for the Pickup and Delivery Problem with Time Windows. *International Journal on Artificial Intelligence Tools*, 12(2), 173–186. https://doi.org/10.1142/S0218213003001186

The files are included to support research reproducibility. Users should retain the attribution above and confirm any redistribution conditions that apply to the original benchmark collection.
