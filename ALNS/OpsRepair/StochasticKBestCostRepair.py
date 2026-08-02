# -*- coding: utf-8 -*-
# @Time     : 2026-01-07
from copy import deepcopy
import math
import numpy as np

from Ins.common import *
from Ins.Instance import Instance
from ALNS.BaseFiles.Solution import Solution
from ALNS.BaseFiles.Route import Route



def _need_fleet_size(ins: Instance, route: Route, order_p_vid: int) -> int:
    """按载荷粗算需要的 fleet size（下限=当前 fleetSize，上限=numberEachGroup）"""
    cur_load = float(sum_demand(route=route, ins=ins))
    cur_load += float(ins.graph.vertexDict[order_p_vid].demand)
    need = int(math.ceil(cur_load / float(ins.para.single_Q)))
    need = max(int(route.fleetSize), need)
    need = min(int(ins.para.numberEachGroup), need)
    return need


def _single_order_route(ins: Instance, order_id) -> Route:
    r = Route()
    p = ins.graph.orderDict[order_id].p.vertexID
    d = ins.graph.orderDict[order_id].d.vertexID
    fleet_size = int(math.ceil(ins.graph.vertexDict[p].demand / float(ins.para.single_Q)))
    fleet_size = max(1, min(fleet_size, int(ins.para.numberEachGroup)))
    r.input_and_calc_info_by_route(
        ins=ins,
        fleet_size=fleet_size,
        route_list=[0, p, d, ins.vertexNum - 1],
        order_list=[order_id]
    )
    return r


def _softmax_choice(costs, tau: float):
    """costs 越小越好；返回 index"""
    arr = np.asarray(costs, dtype=float)
    if len(arr) == 1:
        return 0
    tau = max(1e-9, float(tau))
    m = np.min(arr)
    z = -(arr - m) / tau
    z = np.clip(z, -60.0, 60.0)
    w = np.exp(z)
    s = float(np.sum(w))
    if not np.isfinite(s) or s <= 0:
        return int(np.random.randint(len(arr)))
    p = w / s
    return int(np.random.choice(len(arr), p=p))


class StochasticKBestCostRepair(object):
    """
    K-best 随机贪心插入：
    - 枚举所有可行插入候选，用 “delta_cost = new_route_cost - old_route_cost”
    - 取最小的 K 个候选，在其中抽样（softmax/均匀）
    目的：打破“repair 过于确定”，让 destroy 的差异真正影响落点
    """

    def __repr__(self):
        return "ALNS repair op: StochasticKBestCostRepair"

    @staticmethod
    def do_repair(sol: Solution, ins: Instance, unassign_orders):
        sol_backup = deepcopy(sol)

        # ===== 可调超参 =====
        TOP_K = 8                 # 从最优的 K 个候选里抽
        USE_SOFTMAX = True        # True: softmax 抽样；False: 均匀抽样
        TAU_SCALE = 0.25          # softmax 温度 = max(1e-6, median(delta_cost_topK)*TAU_SCALE)
        # ===================

        while unassign_orders:
            candidates = []  # (delta_cost, route_id, order, idx_p, idx_d, fleet_size)

            # --- 枚举所有插入候选 ---
            for order in list(unassign_orders):
                op = ins.graph.orderDict[order].p.vertexID
                od = ins.graph.orderDict[order].d.vertexID

                for route_id, route in sol.routes.items():
                    rl0 = route.routeList
                    if not isinstance(rl0, list) or len(rl0) < 2:
                        continue

                    for idx_p in range(1, len(rl0)):
                        base = rl0[:]  # 轻拷贝
                        base.insert(idx_p, op)

                        # 先用原 fleetSize 测试插 P
                        feasible_p, rs_p, inf_con = check_route_feasible1(
                            ins=ins, route=base, fleet_size=int(route.fleetSize)
                        )

                        fleet_use = int(route.fleetSize)

                        # 若因为 load/energy 不可行（且不是 TW 直接卡死），尝试增 fleet
                        if (not feasible_p) and (inf_con is not None) and (inf_con.get("time windows", 0) != 1) \
                                and (inf_con.get("load", 0) == 1 or inf_con.get("energy", 0) == 1) \
                                and (int(route.fleetSize) < int(ins.para.numberEachGroup)):
                            fleet_use = _need_fleet_size(ins, route, op)
                            feasible_p, rs_p, _ = check_route_feasible1(
                                ins=ins, route=base, fleet_size=fleet_use
                            )

                        if not feasible_p:
                            continue

                        work = rs_p.routeList[:]  # 用可行态的 routeList
                        L = len(work)
                        for idx_d in range(idx_p + 1, L):
                            work2 = work[:]  # 每次都拷贝，避免回溯复杂
                            work2.insert(idx_d, od)

                            feasible_pd, rs_pd, _ = check_route_feasible1(
                                ins=ins, route=work2, fleet_size=fleet_use
                            )
                            if not feasible_pd:
                                continue

                            # 用 delta cost 做标准（更“干净”）
                            delta = float(rs_pd.routeCost) - float(route.routeCost)
                            candidates.append((delta, route_id, order, idx_p, idx_d, fleet_use))

            # --- 没有任何可插入候选：只能新开 route 或失败回退 ---
            if not candidates:
                if len(sol.routes) >= int(ins.para.droneMaxGroup):
                    return sol_backup, True

                # 这里用“due 更早的订单”更稳一点（比 unassign_orders[0] 更合理）
                def _due_key(o):
                    p = ins.graph.orderDict[o].p.vertexID
                    d = ins.graph.orderDict[o].d.vertexID
                    return min(ins.graph.vertexDict[p].dueTime, ins.graph.vertexDict[d].dueTime)

                o_pick = min(unassign_orders, key=_due_key)
                new_route = _single_order_route(ins, o_pick)

                new_id = (max(list(sol.routes.keys())) + 1) if list(sol.routes.keys()) else 0
                new_route.routeID = new_id
                sol.add_route_into_sol(route_id=new_id, route=new_route)

                unassign_orders.remove(o_pick)
                continue

            # --- 从 topK 抽样一个候选并执行 ---
            candidates.sort(key=lambda x: x[0])  # delta_cost 升序
            top = candidates[: min(TOP_K, len(candidates))]
            deltas = [c[0] for c in top]

            if USE_SOFTMAX:
                med = float(np.median(np.abs(deltas))) if len(deltas) >= 2 else float(abs(deltas[0]))
                tau = max(1e-6, med * TAU_SCALE)
                j = _softmax_choice(deltas, tau=tau)
            else:
                j = int(np.random.randint(len(top)))

            delta, best_route_id, best_order, best_idx_p, best_idx_d, fleet_use = top[j]

            # apply
            route = sol.routes[best_route_id]
            sol.totalCost -= float(route.routeCost)

            new_rl = route.routeList[:]
            new_ol = route.orderList[:]

            new_rl.insert(best_idx_p, ins.graph.orderDict[best_order].p.vertexID)
            new_rl.insert(best_idx_d, ins.graph.orderDict[best_order].d.vertexID)
            new_ol.append(best_order)

            route.initial_info()
            route.fleetSize = int(fleet_use)
            route.input_and_calc_info_by_route(
                ins=ins,
                fleet_size=int(fleet_use),
                route_list=new_rl,
                order_list=new_ol
            )

            # route_cont_orders
            if hasattr(sol, "route_cont_orders"):
                if hasattr(sol.route_cont_orders, "add"):
                    sol.route_cont_orders.add(best_order, best_route_id)
                else:
                    sol.route_cont_orders[best_order] = best_route_id

            sol.totalCost += float(route.routeCost)
            unassign_orders.remove(best_order)

        return sol, False
