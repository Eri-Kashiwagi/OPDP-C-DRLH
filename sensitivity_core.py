"""Paper sensitivity transformations and same-seed feasible warm starts.

The shared ALNS implementation is unchanged. An external archive retains the
best fully audited candidate, including accepted/rejected repair candidates.
Only that archive can be passed to the next parameter level.
"""
from __future__ import annotations

import search as engine
import json
import math
import time
from hashlib import sha256

LEVELS = {"C": [50, 100, 200], "B": [0.025, 0.030, 0.035],
          "weight": [1.0, 1.5, 2.0, 2.5], "distance": [1.0, 1.1, 1.2, 1.3],
          "L": [2, 3, 4]}
WARM_STUDIES = {"B", "L"}


def value_key(value):
    return format(value, ".6g")


def object_hash(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def parameters(study, value):
    if study not in LEVELS or value not in LEVELS[study]:
        raise ValueError(f"Outside paper sensitivity scope: {study}={value}")
    p = dict(c_f=100.0, B=0.03, L=4, weight=1.0, distance=1.0)
    p["c_f" if study == "C" else study] = value
    return p


def make_instance(task):
    from Ins.Instance import Instance
    from Ins.Parameters import Parameters, DEFAULT_DRONE_PARA
    p = parameters(task["study"], task["value"])
    ins = Instance(para=Parameters())
    ins.para.c_1 = float(p["c_f"])
    ins.read_pdp_benchmark(task["dataset_path"], dict(DEFAULT_DRONE_PARA,
        numberEachGroup=p["L"], demandScaleNumberEachGroup=6,
        initialSolutionL=2, B=p["B"]), task["orders"])
    if p["weight"] != 1:
        for vertex in ins.graph.vertexDict.values():
            vertex.demand *= p["weight"]
        ins.demandScaleFactor *= p["weight"]
    if p["distance"] != 1:
        # Exact transformation in the original distance sensitivity experiment:
        # fixed pickup/depot, delivery moved away from pickup; only delivery
        # deadline extended by the added PD travel time (distance == time).
        for order in ins.graph.orderDict.values():
            pickup, delivery = order.p, order.d
            dx, dy = delivery.x_coord - pickup.x_coord, delivery.y_coord - pickup.y_coord
            before = round(math.hypot(dx, dy), 4)
            delivery.x_coord = pickup.x_coord + p["distance"] * dx
            delivery.y_coord = pickup.y_coord + p["distance"] * dy
            after = round(math.hypot(delivery.x_coord - pickup.x_coord,
                                     delivery.y_coord - pickup.y_coord), 4)
            delivery.dueTime += after - before
        ins.graph.calc_arcs()
    return ins


def restore_solution(ins, routes):
    from ALNS.BaseFiles.Solution import Solution
    from Ins.common import check_route_feasible1
    sol = Solution()
    for item in routes:
        ok, route, violations = check_route_feasible1(ins, item["nodes"], item["fleet_size"])
        if not ok:
            raise ValueError(f"Inherited route is infeasible: {violations}")
        route.gen_order_list_by_route(ins)
        sol.add_route_into_sol(item["route_id"], route)
    audit = engine.audit_solution(ins, sol)
    if not audit["feasible"]:
        raise ValueError(f"Inherited solution failed audit: {audit['issues']}")
    return sol


def lineage(result):
    """Semantic identity excludes timings; includes all preceding chain links."""
    keys = ("study", "value", "orders", "dataset", "seed", "experiment_sha256",
            "status", "objective", "routes", "warm_start")
    return object_hash({k: result.get(k) for k in keys})


def warm_source(task, previous, *, levels=None):
    levels = LEVELS[task["study"]] if levels is None else levels
    index = levels.index(task["value"])
    if task["study"] not in WARM_STUDIES or index == 0:
        if previous is not None:
            raise ValueError("Unexpected predecessor for a cold-start level")
        return None
    if previous is None or any(previous[k] != task[k] for k in ("orders", "dataset", "seed", "study")):
        raise ValueError("Warm start must use this instance and this seed")
    if previous["value"] != levels[index - 1]:
        raise ValueError("Warm start must use the immediately preceding restrictive level")
    return {"study": previous["study"], "value": previous["value"],
            "dataset": previous["dataset"], "seed": previous["seed"],
            "source_sha256": lineage(previous), "objective": previous.get("objective"),
            "used": bool(previous.get("feasible")),
            "reason": "same_seed_best_feasible" if previous.get("feasible")
                      else "predecessor_has_no_feasible_solution_cold_restart"}


class FeasibleArchive:
    """Observe candidates without modifying ALNS states or consuming randomness."""
    def __init__(self, ins):
        self.ins, self.best, self.audit = ins, None, None
        self.checks = self.rejected = 0
        self.error = None

    def consider(self, sol):
        if self.best is not None and sol.totalCost >= self.best.totalCost - 1e-9:
            return
        self.checks += 1
        audit = engine.audit_solution(self.ins, sol)
        if audit["feasible"]:
            self.best, self.audit = sol.sol_copy(), audit
        else:
            self.rejected += 1

    def append_numeric_result(self, *args, **kwargs):
        from ALNS.BaseFiles.Solution import Solution
        # The solver catches record exceptions; expose any error after each step.
        try:
            if "cur_routes" in kwargs:
                candidate = Solution()
                candidate.routes = kwargs["cur_routes"]
                candidate.totalCost = kwargs["cur_obj"]
                self.consider(candidate)
        except Exception as exc:
            self.error = exc


def cold_initial(ins, seed):
    from ALNS.InitialSol import Saving
    attempts = []
    base = min(2, ins.para.numberEachGroup)
    try:
        for limit in range(base, ins.para.numberEachGroup + 1):
            ins.para.initialSolutionL = limit
            engine.seed_task(seed)
            ins.savings = Saving(ins)
            try:
                initial = ins.savings.run()
                attempts.append({"L": limit, "constructed": True})
                return initial, attempts
            except RuntimeError as exc:
                if "initial solution failed" not in str(exc):
                    raise
                attempts.append({"L": limit, "constructed": False, "reason": str(exc)})
    finally:
        ins.para.initialSolutionL = base
    return None, attempts


def solution_metrics(ins, sol):
    from Ins.common import check_route_feasible1
    distances, energy, total_energy, collective = [], [], 0.0, 0
    for route in sol.routes.values():
        if len(route.routeList) <= 2:
            continue
        ok, checked, _ = check_route_feasible1(ins, route.routeList, route.fleetSize)
        if not ok:
            raise ValueError("Final metric route failed feasibility check")
        distances.append(sum(ins.graph.arcDict[a, b].distance
                             for a, b in zip(route.routeList, route.routeList[1:])))
        energy.append(checked.energyList[-1] / ins.para.B)
        total_energy += checked.energyList[-1] * route.fleetSize
        collective += int(route.fleetSize > 1)
    return {"total_route_distance": sum(distances), "total_drone_energy_kwh": total_energy,
            "mean_route_energy_utilization": sum(energy) / len(energy),
            "max_route_energy_utilization": max(energy), "collective_routes": collective,
            "collective_route_share": collective / len(distances)}


def solve(task, config, fingerprint, previous=None, *,
          instance_factory=None, parameter_values=None, independent=False, warm_levels=None):
    from ALNS.ALNS import ALNS
    from ALNS.InitialSol import Saving
    from DR.DR_ALNS import decode_policy_action, vec_state
    if independent and previous is not None:
        raise ValueError("Independent experiment cannot inherit an incumbent")
    source = None if independent else warm_source(task, previous, levels=warm_levels)
    if previous is not None and previous["experiment_sha256"] != fingerprint:
        raise ValueError("Warm source belongs to a different experiment")
    model = engine.load_policy(task["model_path"], "DRLH50")
    engine.seed_task(task["seed"])
    ins = (instance_factory or make_instance)(task)
    base = {k: task[k] for k in ("study", "value", "orders", "dataset", "seed", "method")}
    base.update(experiment_sha256=fingerprint, parameters=(parameter_values if parameter_values is not None
                else parameters(task["study"], task["value"])),
                warm_start=source, training_seed=model.training_seed, model_training_steps=int(model.num_timesteps))
    oversized = [o.orderID for o in ins.graph.orderDict.values()
                 if o.p.demand > ins.para.single_Q * ins.para.numberEachGroup + 1e-9]
    if oversized:
        return dict(base, status="infeasible_capacity", feasible=False, objective=None,
                    issues=[f"Orders exceed L*Q: {oversized}"], routes=[], iterations=0,
                    ), []
    engine.seed_task(task["seed"])
    if source and source["used"]:
        initial = restore_solution(ins, previous["routes"])
        if abs(initial.totalCost - previous["objective"]) > 1e-3:
            raise ValueError("B/L inheritance unexpectedly changed objective")
        ins.savings = Saving(ins)
        attempts = []
    else:
        initial, attempts = cold_initial(ins, task["seed"])
    base["initialization_attempts"] = attempts
    if initial is None:
        return dict(base, status="construction_failed", feasible=False, objective=None,
                    issues=["Initial construction failed"],
                    routes=[], iterations=0), []
    archive = FeasibleArchive(ins)
    archive.consider(initial)
    alns = ALNS(ins)
    state = alns.reset_search(initial, config["search"], records=archive, reset_weights=True)
    archive.consider(alns.bestSol)
    base.update(initial_cost=float(initial.totalCost),
                search_start_cost=float(alns.bestSol.totalCost),
                initial_routes=engine.audit_solution(ins, initial)["routes"])
    obs = vec_state(state)
    rows = []
    budget = config["search"]["epochs"] * config["search"]["iter_times"]
    t_search = time.perf_counter()
    for step in range(1, budget + 1):
        raw, _ = model.predict(obs, deterministic=False)
        action = decode_policy_action(raw, "full", (6, 6, 10, 10))
        state, done, info = alns.step_once(action)
        if archive.error is not None:
            raise archive.error
        archive.consider(alns.bestSol)
        archive.consider(alns._sw_sol)
        obs = vec_state(state)
        if info["cnt"] != step or done != (step == budget):
            raise RuntimeError("Search budget/count mismatch")
        rows.append(dict(seed=task["seed"], iteration=step,
            best_cost=info["best_cost"], current_cost=info["sol_cost"],
            best_feasible_cost=archive.best.totalCost if archive.best else "",
            destroy_id=info["destroy_id"], repair_id=info["repair_id"],
            removal_rate=info["removal_rate"], sa_temp=info["sa_temp"],
            accepted=info["accepted"], repair_failed=info["repair_failed"],
            policy_action=json.dumps([int(x) for x in raw]),
            elapsed_search_seconds=time.perf_counter() - t_search))
    search_seconds = time.perf_counter() - t_search
    raw_audit = engine.audit_solution(ins, alns.bestSol)
    audit = archive.audit or {"feasible": False, "issues": ["No feasible solution found"],
                             "routes": [], "drones_used": None, "route_count": None}
    result = dict(base, status="complete" if archive.best else "no_feasible_solution",
        iterations=budget, objective=float(archive.best.totalCost) if archive.best else None,
        **audit, raw_best_objective=float(alns.bestSol.totalCost), raw_best_audit=raw_audit,
        archive_candidate_checks=archive.checks, archive_infeasible_candidates=archive.rejected,
        search_wall_seconds=search_seconds)
    if archive.best:
        result.update(solution_metrics(ins, archive.best))
        if source and source["used"] and result["objective"] > source["objective"] + 1e-6:
            raise RuntimeError("Warm-start incumbent was lost")
    return result, rows
