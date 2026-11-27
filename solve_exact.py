"""Solve the small-scale nonconvex MIQCP benchmark using Gurobi."""
import argparse
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from exact.instance.Instance import Instance
from exact.instance.Parameters import Parameters, DEFAULT_DRONE_PARA
from exact.model.BigM import calculate_arc_big_m, summarize_big_m
from protocol import ROOT, benchmark_files, code_digest, previous_result, run_directory, write_csv, write_json


def instance(path, n):
    random.seed(0)
    np.random.seed(0)
    data = Instance(Parameters())
    drone = dict(DEFAULT_DRONE_PARA, numberEachGroup=4, demandScaleNumberEachGroup=6, initialSolutionL=2)
    data.read_pdp_benchmark(str(path), drone, n)
    data.para.B = .03
    return data


def solve(data, env, seconds):
    from gurobipy import GRB
    from exact.model.GrbModelBuilder import GrbModelBuilder
    builder = GrbModelBuilder(data, env=env)
    model = builder.model
    try:
        builder.build_model()
        model.Params.TimeLimit = float(seconds)
        model.Params.Seed = 0
        t0 = perf_counter()
        model.optimize()
        elapsed = perf_counter() - t0
        bound = model.ObjBound
        bound = float(bound) if math.isfinite(bound) and abs(bound) < GRB.INFINITY else None
        solutions = int(model.SolCount)
        gap = float(model.MIPGap) if solutions and model.MIPGap < GRB.INFINITY else None
        status = {getattr(GRB, name): name for name in
                  ("OPTIMAL", "TIME_LIMIT", "INFEASIBLE", "INF_OR_UNBD", "UNBOUNDED", "INTERRUPTED",
                   "SUBOPTIMAL", "USER_OBJ_LIMIT", "NUMERIC", "MEM_LIMIT") if hasattr(GRB, name)}
        return dict(status=status.get(model.Status, str(model.Status)), solutions=solutions,
                    objective_ub=float(model.ObjVal) if solutions else None, objective_lb=bound,
                    mip_gap=gap, solver_seconds=float(model.Runtime), wall_seconds=elapsed,
                    node_count=float(model.NodeCount), variables=model.NumVars,
                    linear_constraints=model.NumConstrs, quadratic_constraints=model.NumQConstrs,
                    general_constraints=model.NumGenConstrs)
    finally:
        model.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, nargs="+", choices=[1, 5, 10], default=[5, 10],
                        help="The published benchmark uses 5 and 10. One request checks the installation.")
    parser.add_argument("--datasets", nargs="+", help="Instance stems in pdp_100.")
    parser.add_argument("--time-limit", type=float, default=3600, help="Seconds per model.")
    parser.add_argument("--bounds-only", action="store_true", help="Compute all arc Big-M ranges using the problem data.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exact")
    args = parser.parse_args()
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("The time limit must be a finite positive number.")
    files = benchmark_files("pdp_100", args.datasets)
    settings = dict(orders=args.orders, datasets=args.datasets, time_limit=args.time_limit, seed=0,
                    time_big_m=7200, nonconvex=2, bounds_only=args.bounds_only, source_sha256=code_digest())
    env = None
    try:
        if not args.bounds_only:
            try:
                import gurobipy as gp
            except ModuleNotFoundError as exc:
                raise SystemExit("Install the optional Gurobi dependency with pip install -r requirements-gurobi.txt.") from exc
            env = gp.Env(empty=True)
            env.setParam("OutputFlag", int(args.verbose))
            env.start()
            settings["gurobi_version"] = list(gp.gurobi.version())
        with run_directory(args.output, settings):
            rows = []
            for n in dict.fromkeys(args.orders):
                for path in files:
                    destination = args.output / f"n{n}" / f"{path.stem}.json"
                    row = previous_result(destination)
                    if row is None:
                        data = instance(path, n)
                        load, energy = calculate_arc_big_m(data)
                        row = dict(dataset=path.stem, orders=n, seed=0, time_big_m=7200, arc_count=len(load),
                                   **summarize_big_m(load, energy))
                        if env is not None:
                            row.update(solve(data, env, args.time_limit))
                        write_json(destination, row)
                    rows.append(row)
                    print(f"{path.stem} n={n} {row.get('status', 'bounds computed')}", flush=True)
            write_csv(args.output / "summary.csv", rows)
    except Exception as exc:
        if not args.bounds_only and type(exc).__name__ == "GurobiError":
            raise SystemExit(f"Gurobi could not solve this model: {exc}") from exc
        raise
    finally:
        if env is not None:
            env.dispose()


if __name__ == "__main__":
    main()
