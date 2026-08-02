# -*- coding: utf-8 -*-
import math
from typing import Dict, Iterable, List, Optional

import numpy as np

from Ins.common import check_route_feasible1
from ALNS.BaseFiles.Route import Route


def _sample_indices(indices: List[int], max_samples: Optional[int]) -> List[int]:
    # 大实例中插入位置组合很多；设置 max_samples 时随机抽样，降低单轮修复复杂度。
    if max_samples is None or max_samples <= 0 or len(indices) <= max_samples:
        return indices
    return [int(x) for x in np.random.choice(indices, size=max_samples, replace=False)]


def _pickup_load_lower_bound(ins, route: Route, order: int) -> int:
    # 载重只给 fleet size 的搜索下界；能耗可行性仍要继续向上枚举验证。
    # 注意：PDP 的容量约束取决于“沿途最大同时载重”，不能用 route 上所有订单需求求和。
    # 当前 route 已经在 route.fleetSize 下可行，因此这里只用新订单自身需求给一个必要下界。
    order_p = ins.graph.orderDict[order].p.vertexID
    load = float(ins.graph.vertexDict[order_p].demand)
    return int(math.ceil(load / float(ins.para.single_Q)))


def route_energy(route: Route) -> float:
    if getattr(route, "energyList", None):
        return float(route.energyList[-1])
    return 0.0


def route_wait_time(ins, route: Route) -> float:
    # 真实等待时间：到达下一节点早于 readyTime 时产生的等待。
    # timeTable[idx] - readyTime 只能表示服务开始相对窗口起点的延后，不是等待。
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
    # 新建单订单路径也不能只按载重确定 fleet size。
    # 长距离/高能耗订单可能需要更多无人机分担能耗，因此从载重下界一路试到编队上限。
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
    # 当订单无法插入任何已有路径时，尝试新开一条单订单路径。
    # 新路径仍然需要枚举 fleet 并通过完整可行性检查。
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
    """枚举所有可行的修复候选：订单、路径、取送货插入位置和 fleet size。

    关键修正：
    - 旧写法只用载重下界算一个 fleet size；
    - 新写法把 fleet size 当作修复决策变量显式枚举；
    - 如果 energy 不可行，会继续尝试更大的 fleet size，而不是停在载重下界。

    输出的每个 candidate 都已经满足 pickup-delivery、时间窗、载重、能耗和 L 上限约束。
    后续 Greedy/Regret/Energy/Slack/Wait repair 只负责在这些可行候选中排序选择。
    """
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
            # 异构车队式处理：fleet size 是插入后 routeList 的“车辆类型选择”，
            # 不能继承旧路线的 fleetSize，否则会把偏大的编队规模继续带到新候选中。
            # 这里从必要载重下界开始，一路试到 L，取第一个可行 fleet，即该 routeList 的最低固定成本类型。
            start_fleet = max(_pickup_load_lower_bound(ins, route, order), 1)
            if start_fleet > max_fleet:
                continue

            idx_p_list = _sample_indices(list(range(1, len(route_list))), max_p_samples)
            for idx_p in idx_p_list:
                # 先插入 pickup，再只在 pickup 之后枚举 delivery，天然保证 P 在 D 之前。
                base = route_list[:]
                base.insert(int(idx_p), order_p)
                idx_d_list = _sample_indices(list(range(int(idx_p) + 1, len(base))), max_d_samples)

                for idx_d in idx_d_list:
                    trial = base[:]
                    trial.insert(int(idx_d), order_d)

                    # 同一个插入位置下，逐个尝试 fleet size。
                    # 这样 load 和 energy 都由 check_route_feasible1 统一验证。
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
                        # 固定插入位置下，距离不变，fleet 越大固定成本越高；
                        # 因此第一个可行 fleet 通常就是该位置的最低成本 fleet。
                        break

    return candidates


def apply_insert_candidate(sol, ins, candidate: Dict[str, object]) -> None:
    # 将枚举阶段选中的候选真正写回解：
    # 同时更新 routeList/orderList/fleetSize/route_cont_orders/totalCost。
    order = int(candidate["order"])
    route_id = candidate["route_id"]
    idx_p = int(candidate["idx_p"])
    idx_d = int(candidate["idx_d"])
    fleet_size = int(candidate["fleet_size"])

    route = sol.routes[route_id]
    # 先扣掉旧路径成本，重建路径后再加回新成本，保持 sol.totalCost 与 routes 一致。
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
