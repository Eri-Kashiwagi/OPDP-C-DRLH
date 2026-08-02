"""Command line entry point for the OPDP-C solver experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import experiment


ROOT = Path(__file__).resolve().parent
MODEL_FILES = {
    "DRLH10": ROOT / "models" / "DRLH10.zip",
    "DRLH50": ROOT / "models" / "DRLH50.zip",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run DRLH, ALNS, or RAND-ALNS on the bundled OPDP-C benchmarks."
    )
    parser.add_argument("--stage", choices=("test", "train", "all"), default="test")
    parser.add_argument("--method", choices=("drlh", "alns", "rand-alns", "all"), default="drlh")
    parser.add_argument("--model", choices=tuple(MODEL_FILES), default="DRLH50")
    parser.add_argument("--orders", nargs="+", type=int, default=[10])
    parser.add_argument("--benchmark", choices=("pdp_100", "pdp_200", "pdp_400"), default="pdp_100")
    parser.add_argument("--datasets", nargs="+", help="Instance stems, for example lc101 lr101.")
    parser.add_argument("--paper-datasets", action="store_true", help="Use the 30 instances selected in the paper.")
    parser.add_argument("--all-datasets", action="store_true", help="Use every instance in the selected benchmark directory.")
    parser.add_argument("--collective-limit", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--time-limit", type=int, default=3600)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--no-records", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--gurobi", action="store_true", help="Also solve each instance with Gurobi when available.")
    parser.add_argument("--gurobi-time-limit", type=int, default=3600)

    parser.add_argument("--train-order", type=int, choices=(10, 50), default=50)
    parser.add_argument("--train-benchmark", choices=("pdp_100", "pdp_200", "pdp_400"), default="pdp_400")
    parser.add_argument("--total-timesteps", type=int, default=600_000)
    parser.add_argument("--parallel-envs", type=int, default=12)
    parser.add_argument("--output-model", type=Path)
    return parser


def configure(args: argparse.Namespace) -> None:
    experiment.STAGE = args.stage
    experiment.RUN_MODE = {
        "drlh": "dr",
        "alns": "alns",
        "rand-alns": "random",
        "all": "all",
    }[args.method]
    experiment.DRLH_MODEL_LABEL = args.model
    experiment.ORDER_NUMS = list(args.orders)
    experiment.L_LIST = [args.collective_limit]
    experiment.FIXED_SEEDS = list(args.seeds)
    experiment.N_RANDOM = 0
    experiment.EPOCHS = args.epochs
    experiment.ITER_TIMES = args.iterations
    experiment.MAX_COMPUTE_TIME = args.time_limit
    experiment.WRITE_RECORDS = not args.no_records
    experiment.ALNS_VERBOSE = not args.quiet
    experiment.COMPUTE_GUROBI_ONCE = args.gurobi
    experiment.GUROBI_TIME_LIMIT = args.gurobi_time_limit
    experiment.EXPERIMENT_ROOT = str(args.output.resolve())

    experiment.TEST_BENCHMARK_SET = args.benchmark
    experiment.TEST_BENCH_DIR = str(ROOT / "Benchmarks" / args.benchmark)
    if args.datasets:
        experiment.TEST_DATASETS = list(args.datasets)
        experiment.TEST_PREFIXES = None
        experiment.TEST_SUFFIX_RANGES = None
    elif args.paper_datasets and args.benchmark == "pdp_100":
        experiment.TEST_DATASETS = list(experiment.PDP100_TEST_DATASETS)
        experiment.TEST_PREFIXES = None
        experiment.TEST_SUFFIX_RANGES = None
    elif args.paper_datasets:
        experiment.TEST_DATASETS = None
        experiment.TEST_PREFIXES = ["lc1_", "lc2_", "lr1_", "lr2_", "lrc1_", "lrc2_"]
        experiment.TEST_SUFFIX_RANGES = [(1, 5)]
    elif args.all_datasets:
        experiment.TEST_DATASETS = None
        experiment.TEST_PREFIXES = None
        experiment.TEST_SUFFIX_RANGES = None
    else:
        experiment.TEST_DATASETS = ["lc101"] if args.benchmark == "pdp_100" else None
        experiment.TEST_PREFIXES = None
        experiment.TEST_SUFFIX_RANGES = None

    experiment.TRAIN_ORDER_NUM = args.train_order
    experiment.TRAIN_BENCHMARK_SET = args.train_benchmark
    experiment.TRAIN_BENCH_DIR = str(ROOT / "Benchmarks" / args.train_benchmark)
    experiment.TRAIN_DATASETS = None
    experiment.TRAIN_PREFIXES = ["lc1_4_", "lc2_4_", "lr1_4_", "lr2_4_", "lrc1_4_", "lrc2_4_"]
    experiment.TRAIN_SUFFIX_RANGES = None
    experiment.TOTAL_TIMESTEPS = args.total_timesteps
    experiment.N_ENVS = args.parallel_envs

    if args.stage == "test":
        experiment.SB3_MODEL_PATH = str(MODEL_FILES[args.model])
    else:
        output_model = args.output_model or (args.output / f"trained_DRLH{args.train_order}.zip")
        experiment.SB3_MODEL_PATH = str(output_model.resolve())
        experiment.DRLH_MODEL_LABEL = f"DRLH{args.train_order}"


def main() -> None:
    args = build_parser().parse_args()
    configure(args)
    experiment.main()


if __name__ == "__main__":
    main()
