"""Run the six one-factor sensitivity studies at 100 requests."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

from protocol import (ROOT, benchmark_files, code_digest, configure_cpu, file_hash, previous_result,
                      run_directory, save_result, search_settings, write_csv)

STUDIES = {"deployment": "C", "transport": "transport", "battery": "B",
           "payload": "weight", "distance": "distance", "collective": "L"}


def parameter_instance(task):
    from Ins.Instance import Instance
    from Ins.Parameters import Parameters, DEFAULT_DRONE_PARA
    from sensitivity_core import make_instance, parameters
    study, value = task["study"], task["value"]
    if study not in ("transport", "L"):
        return make_instance(task), parameters(study, value)
    size = int(value) if study == "L" else 4
    beta = float(value) if study == "transport" else 0.0
    info = dict(c_f=100., B=.03, L=size, weight=1., distance=1., transport_cost_beta=beta)
    ins = Instance(Parameters())
    ins.para.transport_cost_alpha = beta
    ins.read_pdp_benchmark(task["dataset_path"],
                           dict(DEFAULT_DRONE_PARA, numberEachGroup=size, demandScaleNumberEachGroup=6,
                                initialSolutionL=min(2, size), B=.03), task["orders"])
    return ins, info


def parameter_levels(study, task):
    from sensitivity_core import LEVELS
    if study == "transport":
        return [0, .5, 1]
    if study == "L":
        ins, _ = parameter_instance(dict(task, value=1))
        solo = all(req.p.demand <= ins.para.single_Q + 1e-9 for req in ins.graph.orderDict.values())
        return [1, 2, 3, 4] if solo else [2, 3, 4]
    return LEVELS[study]


def evaluate_payload(result, ins):
    """Apply the 100-drone evaluation fleet to the best search route set."""
    from search import audit_solution
    from sensitivity_core import restore_solution, solution_metrics
    result["search_fleet_limit"] = int(ins.droneNum)
    result["search_feasible"] = result["feasible"]
    result["search_archive_objective"] = result["objective"]
    result["evaluation_fleet_limit"] = 100
    if not result.get("raw_best_audit"):
        return
    ins.droneNum = 100
    solution = restore_solution(ins, result["raw_best_audit"]["routes"])
    if abs(solution.totalCost - result["raw_best_objective"]) > 1e-3:
        raise ValueError("Payload candidate cost differs from the reconstructed route costs.")
    result.update(audit_solution(ins, solution), status="complete", objective=solution.totalCost,
                  **solution_metrics(ins, solution))


def run_level(task, levels, config, fingerprint, previous):
    from sensitivity_core import solve
    from transport_costs import cost_metrics
    ins, info = parameter_instance(task)
    if task["study"] in ("L", "B") and previous is not None and not previous["feasible"]:
        raise ValueError("A feasible preceding solution is required for a warm start.")
    result, rows = solve(task, config, fingerprint, previous, instance_factory=lambda _: ins,
                         parameter_values=info, independent=task["study"] not in ("L", "B"), warm_levels=levels)
    if previous is not None:
        inherited = [(r["route_id"], r["fleet_size"], r["nodes"]) for r in result.get("initial_routes", [])]
        predecessor = [(r["route_id"], r["fleet_size"], r["nodes"]) for r in previous["routes"]]
        if inherited != predecessor or abs(result["initial_cost"] - previous["objective"]) > 1e-6:
            raise ValueError("The initial routes and cost must match this seed's preceding feasible solution.")
    if task["study"] == "weight":
        evaluate_payload(result, ins)
    if result["feasible"]:
        result.update(cost_metrics(ins, result["routes"]))
        if abs(result["objective"] - result["recomputed_objective"]) > 1e-3:
            raise ValueError("The route records do not reproduce the objective.")
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", nargs="+", choices=list(STUDIES), default=list(STUDIES))
    parser.add_argument("--datasets", nargs="+", help="Instance stems from the 400-task pool.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=7)
    parser.add_argument("--iterations-per-block", type=int, default=200)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "sensitivity")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if min(args.blocks, args.iterations_per_block) < 1 or any(not 0 <= s < 2**32 for s in args.seeds + [args.training_seed]):
        parser.error("Use positive search dimensions and unsigned 32-bit seeds.")
    configure_cpu()
    from policies import policy_directory
    model = policy_directory(args.models_dir, "DRLH50", args.training_seed)
    files = benchmark_files("pdp_400", args.datasets)
    config = {"search": search_settings(args.blocks, args.iterations_per_block)}
    settings = dict(**config, studies=args.studies, seeds=args.seeds, datasets=[p.stem for p in files],
                    training_seed=args.training_seed, actor_sha256=file_hash(model / "policy.npz"),
                    source_sha256=code_digest(),
                    versions={name: version(name) for name in ("torch", "numpy", "stable-baselines3", "gymnasium")})
    fingerprint = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    groups = []
    for name in dict.fromkeys(args.studies):
        study = STUDIES[name]
        for path in files:
            base = dict(study=study, orders=100, dataset=path.stem.lower(), dataset_path=str(path),
                        method="DRLH50", model_path=model)
            groups.append((name, base, parameter_levels(study, base)))
    count = sum(len(levels) for _, _, levels in groups) * len(set(args.seeds))
    print(f"{count} parameter-level searches, {args.blocks * args.iterations_per_block} iterations each.")
    if args.plan:
        return
    summary = []
    with run_directory(args.output, settings):
        for name, base, levels in groups:
            for seed in dict.fromkeys(args.seeds):
                previous = None
                for value in levels:
                    task = dict(base, value=value, seed=seed)
                    target = args.output / name / base["dataset"] / format(value, ".6g") / f"seed_{seed}.json"
                    result = previous_result(target)
                    if result is None:
                        result, trace = run_level(task, levels, config, fingerprint, previous)
                        save_result(target, result, trace)
                    if task["study"] in ("B", "L"):
                        if previous is not None:
                            from sensitivity_core import lineage
                            if result.get("warm_start", {}).get("source_sha256") != lineage(previous):
                                raise ValueError("The saved warm start differs from its predecessor.")
                        previous = result
                    summary.append({k: result.get(k) for k in
                                    ("study", "dataset", "value", "seed", "status", "feasible", "objective",
                                     "route_count", "drones_used", "collective_route_share", "iterations")})
                    print(f"[{len(summary)}/{count}] {name} {base['dataset']} value={value} seed={seed} {result['status']}", flush=True)
        write_csv(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()
