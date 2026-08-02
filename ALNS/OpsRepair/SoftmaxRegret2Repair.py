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


def _softmax_from_scores(scores, tau: float):
    """scores 越大越好；返回 index"""
    s = np.asarray(scores, dtype=float)
    if len(s) == 1:
        return 0
    tau = max(1e-9, float(tau))
    m = np.max(s)
    z = (s - m) / tau
    z = np.clip(z, -60.0, 60.0)
    w = np.exp(z)
    denom = float(np.sum(w))
    if not np.isfinite(denom) or denom <= 0:
        return int(np.random.randint(len(s)))
    p = w / denom
    return int(np.random.choice(len(s), p=p))


class SoftmaxRegret2Repair(object):
    """
    随机化 regret-2：
    - 对每个未分配订单，找“最优插入 cost”与“次优插入 cost”
    - regret = second_best - best
    - 选订单不再 argmax(regret)，而是 softmax(regret/tau) 抽样
    目的：避免 repair 的插入顺序完全确定，从而提高算子选择（destroy/repair）的区分度
    """

    def __repr__(self):
        return "ALNS repair op: SoftmaxRegret2Repair"

    @staticmethod
    def do_repair(sol: Solution, ins: Instance, unassign_orders):
        sol_backup = deepcopy(sol)

        # ===== 可调超参 =====
        TAU = 0.5               # regret softmax 温度（越大越随机）
        BIG_M = 1e6             # 若只有一个可行插入，则 second=best+BIG_M => regret 很大（优先插“难单”）
        # ===================

        while unassign_orders:
            best_move = {}   # order -> (best_cost, route_id, idx_p, idx_d, fleet_use)
            second_cost = {} # order -> second_best_cost

            # --- 为每个订单收集 best/second best ---
            for order in list(unassign_orders):
                op = ins.graph.orderDict[order].p.vertexID
                od = ins.graph.orderDict[order].d.vertexID

                best = None
                second = None

                for route_id, route in sol.routes.items():
                    rl0 = route.routeList
                    if not isinstance(rl0, list) or len(rl0) < 2:
                        continue

                    for idx_p in range(1, len(rl0)):
                        base = rl0[:]
                        base.insert(idx_p, op)

                        feasible_p, rs_p, inf_con = check_route_feasible1(
                            ins=ins, route=base, fleet_size=int(route.fleetSize)
                        )
                        fleet_use = int(route.fleetSize)

                        if (not feasible_p) and (inf_con is not None) and (inf_con.get("time windows", 0) != 1) \
                                and (inf_con.get("load", 0) == 1 or inf_con.get("energy", 0) == 1) \
                                and (int(route.fleetSize) < int(ins.para.numberEachGroup)):
                            fleet_use = _need_fleet_size(ins, route, op)
                            feasible_p, rs_p, _ = check_route_feasible1(
                                ins=ins, route=base, fleet_size=fleet_use
                            )

                        if not feasible_p:
                            continue

                        work = rs_p.routeList[:]
                        L = len(work)
                        for idx_d in range(idx_p + 1, L):
                            w2 = work[:]
                            w2.insert(idx_d, od)
                            feasible_pd, rs_pd, _ = check_route_feasible1(
                                ins=ins, route=w2, fleet_size=fleet_use
                            )
                            if not feasible_pd:
                                continue

                            # 这里用 delta_cost（更干净）
                            cost = float(rs_pd.routeCost) - float(route.routeCost)

                            if best is None or cost < best[0]:
                                # best 往下挤成 second
                                if best is not None:
                                    if second is None or best[0] < second:
                                        second = best[0]
                                best = (cost, route_id, idx_p, idx_d, fleet_use)
                            else:
                                if second is None or cost < second:
                                    second = cost

                if best is not None:
                    best_move[order] = best
                    if second is None:
                        second_cost[order] = best[0] + BIG_M
                    else:
                        second_cost[order] = second

            # --- 如果所有订单都插不进任何现有 route：开新 route 或失败回退 ---
            if not best_move:
                if len(sol.routes) >= int(ins.para.droneMaxGroup):
                    return sol_backup, True

                # 优先开 due 更早的订单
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

            # --- 计算 regret，并 softmax 抽样选一个订单 ---
            orders = list(best_move.keys())
            regrets = []
            for o in orders:
                b = best_move[o][0]
                s = second_cost[o]
                regrets.append(float(s - b))

            # tau 可以固定，也可以按尺度自适应；这里先固定（你想自适应我再给版本）
            j = _softmax_from_scores(regrets, tau=float(TAU))
            chosen = orders[j]

            best_cost, rid, idx_p, idx_d, fleet_use = best_move[chosen]

            # apply
            route = sol.routes[rid]
            sol.totalCost -= float(route.routeCost)

            new_rl = route.routeList[:]
            new_ol = route.orderList[:]
            new_rl.insert(idx_p, ins.graph.orderDict[chosen].p.vertexID)
            new_rl.insert(idx_d, ins.graph.orderDict[chosen].d.vertexID)
            new_ol.append(chosen)

            route.initial_info()
            route.fleetSize = int(fleet_use)
            route.input_and_calc_info_by_route(
                ins=ins,
                fleet_size=int(fleet_use),
                route_list=new_rl,
                order_list=new_ol
            )

            if hasattr(sol, "route_cont_orders"):
                if hasattr(sol.route_cont_orders, "add"):
                    sol.route_cont_orders.add(chosen, rid)
                else:
                    sol.route_cont_orders[chosen] = rid

            sol.totalCost += float(route.routeCost)
            unassign_orders.remove(chosen)

        return sol, False
