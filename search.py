"""Run one paired-seed search and independently audit its final routes."""
from collections import Counter
import json
import random
import time

from policies import POLICIES, load_policy


def seed_task(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def audit_solution(ins, sol):
    """Report final feasibility; does not modify the search or its acceptance rules."""
    from Ins.common import check_route_feasible1
    issues, routes, visited = [], [], []
    positions = {}
    used = 0
    recomputed_cost = 0.0
    for rid, route in sorted(sol.routes.items()):
        nodes = [int(x) for x in route.routeList]
        if len(nodes) <= 2:
            continue
        fleet = int(route.fleetSize)
        used += fleet
        if nodes[0] != 0 or nodes[-1] != ins.vertexNum - 1:
            issues.append(f"route {rid}: depot endpoints")
        if fleet < 1 or fleet > ins.para.numberEachGroup:
            issues.append(f"route {rid}: collective size")
        visited.extend(nodes[1:-1])
        for index, node in enumerate(nodes[1:-1], 1):
            positions[node] = (rid, index)
        ok, checked, violations = check_route_feasible1(ins, nodes, fleet)
        if not ok:
            issues.append(f"route {rid}: {violations}")
        if ok:
            recomputed_cost += float(checked.routeCost)
            if min(checked.loadList) < -1e-8 or abs(checked.loadList[-1]) > 1e-8:
                issues.append(f"route {rid}: load balance")
            indices = {node: index for index, node in enumerate(nodes)}
            for order in ins.graph.orderDict.values():
                p, d = order.p.vertexID, order.d.vertexID
                if p in indices and d in indices:
                    ride = checked.timeTable[indices[d]] - checked.timeTable[indices[p]]
                    if ride > ins.para.T + 1e-8:
                        issues.append(f"route {rid}: request {order.orderID} ride time")
        routes.append({"route_id": int(rid), "fleet_size": fleet, "nodes": nodes,
                       "cost": float(route.routeCost)})
    if Counter(visited) != Counter(range(1, 2 * ins.orderNum + 1)):
        issues.append("pickup/delivery coverage or duplicates")
    for order in ins.graph.orderDict.values():
        p, d = positions.get(order.p.vertexID), positions.get(order.d.vertexID)
        if p is None or d is None or p[0] != d[0] or p[1] >= d[1]:
            issues.append(f"request {order.orderID}: pairing or precedence")
    if used > ins.droneNum:
        issues.append(f"fleet availability: {used} > {ins.droneNum}")
    if not issues and abs(recomputed_cost - sol.totalCost) > 1e-3:
        issues.append("objective differs from independently recomputed route costs")
    return {"feasible": not issues, "issues": issues, "drones_used": used,
            "route_count": len(routes), "routes": routes}


def solve_task(task, config):
    import numpy as np
    from ALNS.ALNS import ALNS
    from ALNS.InitialSol import Saving
    from DR.DR_ALNS import ABLATION_PROTOCOL, decode_policy_action, vec_state
    from Ins.Instance import Instance
    from Ins.Parameters import Parameters, DEFAULT_DRONE_PARA

    method = task["method"]
    model = load_policy(task["model_path"], method) if method in POLICIES else None
    # Loading a model may consume RNG values: reset AFTER loading, including cache hits.
    seed_task(task["seed"])
    drone = dict(DEFAULT_DRONE_PARA, numberEachGroup=4, demandScaleNumberEachGroup=6,
                 initialSolutionL=2, B=0.03)
    ins = Instance(para=Parameters())
    ins.read_pdp_benchmark(filepath=task["dataset_path"], drone_para=drone, order_num=task["orders"])
    # Initial construction starts at the same RNG state for all matched methods.
    seed_task(task["seed"])
    saving = Saving(ins=ins)
    ins.savings = saving
    initial = saving.run()
    alns = ALNS(ins=ins)
    if method == "RANDOM":
        alns.use_random_ops = True
        alns.update_weight = lambda: None
    state = alns.reset_search(initial, config["search"], records=None, reset_weights=True)
    rows = []
    budget = config["search"]["epochs"] * config["search"]["iter_times"]
    action_dimensions = (len(alns.removalOps), len(alns.repairOps),
                         config["search"]["num_rate_bins"], config["search"]["num_temp_bins"])
    obs = vec_state(state)
    t_search = time.perf_counter()
    for step in range(1, budget + 1):
        action = None
        raw_action = None
        if model is not None:
            raw_action, _ = model.predict(obs, deterministic=False)
            action = decode_policy_action(raw_action, POLICIES[method], action_dimensions)
        elif method == "RANDOM":
            action = tuple(int(np.random.randint(n)) for n in (6, 6, 10, 10))
            raw_action = action
        state, done, info = alns.step_once(action)
        obs = vec_state(state)
        if info.get("cnt") != step or done != (step == budget):
            raise RuntimeError(f"Unexpected search termination/count: step={step}, info={info}")
        rows.append({"iteration": step, "best_cost": info["best_cost"],
                     "current_cost": info["sol_cost"], "destroy_id": info["destroy_id"],
                     "repair_id": info["repair_id"], "removal_rate": info["removal_rate"],
                     "sa_temp": info["sa_temp"], "accepted": info["accepted"],
                     "repair_failed": info["repair_failed"],
                     "policy_action": "" if raw_action is None else json.dumps([int(x) for x in raw_action]),
                     "elapsed_search_seconds": time.perf_counter() - t_search})
    search_seconds = time.perf_counter() - t_search
    audit = audit_solution(ins, alns.bestSol)
    result = {"status": "complete",
              "orders": task["orders"], "method": method, "dataset": task["dataset"],
              "seed": task["seed"], "training_seed": config["training_seed"] if model else None,
              "model_training_steps": int(model.num_timesteps) if model else None,
              "ablation_protocol": ABLATION_PROTOCOL if POLICIES.get(method) in
              ("operator_only", "parameter_only") else None,
              "iterations": budget, "initial_cost": float(initial.totalCost),
              "objective": float(alns.bestSol.totalCost), **audit,
              "search_wall_seconds": search_seconds}
    return result, rows
