"""Enumerate feasible pickup, delivery and collective-size combinations."""
import math
from typing import Dict, Iterable, List, Optional

import numpy as np

from Ins.common import check_route_feasible1
from ALNS.BaseFiles.Route import Route


def _sample_indices(indices: List[int], max_samples: Optional[int]) -> List[int]:

    if max_samples is None or max_samples <= 0 or len(indices) <= max_samples:
        return indices
    return [int(x) for x in np.random.choice(indices, size=max_samples, replace=False)]


def _pickup_load_lower_bound(ins, route: Route, order: int) -> int:

    order_p = ins.graph.orderDict[order].p.vertexID
    load = float(ins.graph.vertexDict[order_p].demand)
    return int(math.ceil(load / float(ins.para.single_Q)))


def route_energy(route: Route) -> float:
    if getattr(route, "energyList", None):
        return float(route.energyList[-1])
    return 0.0


def route_wait_time(ins, route: Route) -> float:

    total = 0.0
    if len(route.routeList) <= 1:
        return total

    cur_service_time = 0.0
    for idx in range(len(route.routeList) - 1):
        cur = route.routeList[idx]
        nxt = route.routeList[idx + 1]
        arc = ins.graph.arcDict.get((cur, nxt), None)
        if arc is None:
            continue
        vertex = ins.graph.vertexDict[nxt]
        arrival = cur_service_time + float(arc.travelTime)
        ready = float(vertex.readyTime)
        if arrival < ready:
            total += ready - arrival
            cur_service_time = ready
        else:
            cur_service_time = arrival
    return total


def _latest_time_table(ins, route: Route) -> List[float]:
    latest = list(route.timeTable)
    if not latest:
        return latest
    cur = len(route.routeList) - 1
    latest[cur] = float(ins.graph.vertexDict[route.routeList[-1]].dueTime)
    pre = cur - 1
    while pre != 0:
        travel = float(ins.graph.arcDict[(route.routeList[pre], route.routeList[cur])].travelTime)
        start_pre = min(latest[cur] - travel, float(ins.graph.vertexDict[route.routeList[pre]].dueTime))
        start_pre = max(start_pre, float(ins.graph.vertexDict[route.routeList[pre]].readyTime))
        latest[pre] = start_pre
        cur -= 1
        pre = cur - 1
    return latest


def route_slack_time(ins, route: Route) -> float:
    if len(route.routeList) <= 1:
        return 0.0
    latest = _latest_time_table(ins, route)
    slack = 0.0
    for idx in range(1, len(route.routeList)):
        slack += float(latest[idx]) - float(route.timeTable[idx])
    return round(slack / max(1, len(route.routeList)), 2)


def build_single_order_route(ins, order: int) -> Optional[Route]:

    order_p = ins.graph.orderDict[order].p.vertexID
    order_d = ins.graph.orderDict[order].d.vertexID
    route_list = [0, order_p, order_d, ins.vertexNum - 1]
    load_lb = int(math.ceil(float(ins.graph.vertexDict[order_p].demand) / float(ins.para.single_Q)))
    start_fleet = max(1, load_lb)
    end_fleet = int(ins.para.numberEachGroup)

    for fleet_size in range(start_fleet, end_fleet + 1):
        feasible, _, _ = check_route_feasible1(ins=ins, route=route_list, fleet_size=fleet_size)
        if feasible:
            route = Route()
            route.input_and_calc_info_by_route(
                ins=ins,
                fleet_size=fleet_size,
                route_list=list(route_list),
                order_list=[order],
            )
            return route
    return None


def add_single_order_route(sol, ins, order: int) -> bool:

    route = build_single_order_route(ins, order)
    if route is None:
        return False
    route_id = max(list(sol.routes.keys())) + 1 if list(sol.routes.keys()) else 0
    route.routeID = route_id
    sol.add_route_into_sol(route_id=route_id, route=route)
    return True


def enumerate_insert_candidates(
    sol,
    ins,
    orders: Iterable[int],
    max_p_samples: Optional[int] = None,
    max_d_samples: Optional[int] = None,
) -> List[Dict[str, object]]:
    candidates: List[Dict[str, object]] = []
    max_fleet = int(ins.para.numberEachGroup)

    for order in list(orders):
        order_p = ins.graph.orderDict[order].p.vertexID
        order_d = ins.graph.orderDict[order].d.vertexID

        for route_id, route in sol.routes.items():
            route_list = list(route.routeList)
            if len(route_list) < 2:
                continue

            old_cost = float(route.routeCost)
            old_energy = route_energy(route)
            old_wait = route_wait_time(ins, route)
            old_slack = route_slack_time(ins, route)

            start_fleet = max(_pickup_load_lower_bound(ins, route, order), 1)
            if start_fleet > max_fleet:
                continue

            idx_p_list = _sample_indices(list(range(1, len(route_list))), max_p_samples)
            for idx_p in idx_p_list:

                base = route_list[:]
                base.insert(int(idx_p), order_p)
                idx_d_list = _sample_indices(list(range(int(idx_p) + 1, len(base))), max_d_samples)

                for idx_d in idx_d_list:
                    trial = base[:]
                    trial.insert(int(idx_d), order_d)

                    for fleet_size in range(start_fleet, max_fleet + 1):
                        feasible, route_state, _ = check_route_feasible1(
                            ins=ins,
                            route=trial,
                            fleet_size=fleet_size,
                        )
                        if not feasible:
                            continue

                        candidates.append(
                            {
                                "order": order,
                                "route_id": route_id,
                                "idx_p": int(idx_p),
                                "idx_d": int(idx_d),
                                "fleet_size": int(fleet_size),
                                "route_state": route_state,
                                "delta_cost": float(route_state.routeCost) - old_cost,
                                "energy_delta": route_energy(route_state) - old_energy,
                                "wait_time": route_wait_time(ins, route_state),
                                "wait_delta": route_wait_time(ins, route_state) - old_wait,
                                "slack_time": route_slack_time(ins, route_state),
                                "slack_delta": route_slack_time(ins, route_state) - old_slack,
                            }
                        )

                        break

    return candidates


def apply_insert_candidate(sol, ins, candidate: Dict[str, object]) -> None:

    order = int(candidate["order"])
    route_id = candidate["route_id"]
    idx_p = int(candidate["idx_p"])
    idx_d = int(candidate["idx_d"])
    fleet_size = int(candidate["fleet_size"])

    route = sol.routes[route_id]

    sol.totalCost -= float(route.routeCost)

    route_list = list(route.routeList)
    order_list = list(route.orderList)
    route_list.insert(idx_p, ins.graph.orderDict[order].p.vertexID)
    route_list.insert(idx_d, ins.graph.orderDict[order].d.vertexID)
    order_list.append(order)

    route.initial_info()
    route.input_and_calc_info_by_route(
        ins=ins,
        fleet_size=fleet_size,
        route_list=route_list,
        order_list=order_list,
    )
    sol.route_cont_orders.add(order, route_id)
    sol.totalCost += float(route.routeCost)
