"""Compare heuristic controllers on the paper's paired-request instances."""
import argparse
from importlib.metadata import version
from pathlib import Path

from protocol import (ROOT, ORDERS, benchmark_files, code_digest, configure_cpu, file_hash,
                      previous_result, run_directory, save_result, search_settings, write_csv)

N50 = ["DRLH50", "DRLH50_operator_only", "DRLH50_parameter_only", "ALNS", "RANDOM"]


def default_methods(n):
    if n == 50:
        return N50
    if n in (5, 10):
        return ["DRLH10", "DRLH50", "ALNS", "RANDOM"]
    return ["DRLH50", "ALNS", "RANDOM"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", nargs="+", type=int, choices=ORDERS, default=[50])
    parser.add_argument("--methods", nargs="+", choices=N50 + ["DRLH10"], help="Default follows the study at each size.")
    parser.add_argument("--datasets", nargs="+", help="Instance stems, e.g. lc101.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--models-dir", type=Path, help="Use policies from a specified training directory.")
    parser.add_argument("--blocks", type=int, default=7)
    parser.add_argument("--iterations-per-block", type=int, default=200)
    parser.add_argument("--allow-short-training", action="store_true", help="Use weights from the short installation check.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "evaluation")
    parser.add_argument("--plan", action="store_true", help="Validate inputs and report the number of searches.")
    args = parser.parse_args()
    if min(args.blocks, args.iterations_per_block) < 1 or any(not 0 <= s < 2**32 for s in args.seeds + [args.training_seed]):
        parser.error("Use positive search dimensions and unsigned 32-bit seeds.")
    configure_cpu()
    from policies import POLICIES, policy_directory
    from search import solve_task
    tasks, model_hashes = [], {}
    for n in dict.fromkeys(args.orders):
        pool = "pdp_100" if n <= 50 else "pdp_400"
        files = benchmark_files(pool, args.datasets)
        for method in dict.fromkeys(args.methods or default_methods(n)):
            model_path = None
            if method in POLICIES:
                directory = args.models_dir
                if directory is None:
                    directory = ROOT / "models"
                    if not (directory / method / f"seed_{args.training_seed}" / "policy.json").is_file():
                        directory = ROOT / "runs" / "training"
                model_path = policy_directory(directory, method, args.training_seed, args.allow_short_training)
                model_hashes[method] = file_hash(model_path / "policy.npz")
            for p in files:
                for seed in dict.fromkeys(args.seeds):
                    tasks.append(dict(orders=n, dataset=p.stem.lower(), dataset_path=str(p),
                                      seed=seed, method=method, model_path=model_path))
    config = dict(search=search_settings(args.blocks, args.iterations_per_block), training_seed=args.training_seed)
    print(f"{len(tasks)} searches, {args.blocks * args.iterations_per_block} iterations each.")
    if args.plan:
        return
    settings = dict(**config, orders=args.orders, methods=args.methods, seeds=args.seeds, datasets=args.datasets,
                    policy_hashes=model_hashes, source_sha256=code_digest(),
                    versions={name: version(name) for name in ("torch", "numpy", "stable-baselines3", "gymnasium")})
    rows = []
    with run_directory(args.output, settings):
        for i, task in enumerate(tasks, 1):
            name, ds, n, seed = (task[k] for k in ("method", "dataset", "orders", "seed"))
            target = args.output / f"n{n}" / name / ds / f"seed_{seed}.json"
            result = previous_result(target)
            if result is None:
                result, trace = solve_task(task, config)
                save_result(target, result, trace)
            rows.append({k: result[k] for k in ("orders", "method", "dataset", "seed", "iterations", "feasible",
                                                "initial_cost", "objective", "drones_used", "route_count", "search_wall_seconds")})
            print(f"[{i}/{len(tasks)}] {name} n={n} {ds} seed={seed}, objective={result['objective']:.4f}, feasible={result['feasible']}", flush=True)
        write_csv(args.output / "summary.csv", rows)
    if any(not row["feasible"] for row in rows):
        raise SystemExit("One or more final routes failed the feasibility audit. See the per-seed JSON files.")


if __name__ == "__main__":
    main()
