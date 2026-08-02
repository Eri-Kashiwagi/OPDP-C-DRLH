# -*- coding: utf-8 -*-
# @Time     : 2025-01-23-22:41
import pandas as pd
import numpy as np
from Ins.common import *
from ALNS.BaseFiles.Route import Route

MAX_P_SAMPLES = 8
MAX_D_SAMPLES = 8
# 查找所有未分配订单的插入位置及其代价，返回插入记录
# 记录格式：[order_id, route_id, insert_idx_p, insert_idx_d, cost]
# 计算路径的总能量消耗（取最终累计能量）
def calc_total_energy(route: Route):
    # 能量列表记录了每个顶点到达时的累计能量
    return route.energyList[-1]

# def find_regret_insert_index(sol,
#                              ins,
#                              orders):
#     insert_cost_record = list()  # 记录所有插入方案及其代价
#     insert_cost_best = dict()    # 记录每个订单的最优插入方案

#     for order in orders:
#         order_p = ins.graph.orderDict[order].p.vertexID  # 取货点编号
#         order_d = ins.graph.orderDict[order].d.vertexID  # 送货点编号

#         cur_best_regret = [None, None, None, float('inf')]  # [route_id, idx_p, idx_d, cost]

#         for route_id, route in sol.routes.items():
#             # 遍历所有可插入取货点的位置
#             for idx_p in range(1, len(route.routeList)):
#                 base_list = route.routeList[:]        # list 的浅拷贝（轻量）
#                 base_list.insert(idx_p, order_p)

#                 feasible_p, route_state_p, inf_con = check_route_feasible1(
#                     ins=ins,
#                     route=base_list,                  # 传 list；函数内部会再 list() 一份
#                     fleet_size=route.fleetSize
#                 )
#                 work_list = base_list[:]
#                 if feasible_p:
#                     work_list = route_state_p.routeList[:]   # 工作副本（只改 list）
#                     base_len  = len(work_list)
#                     for idx_d in range(idx_p + 1, base_len):  # 通常只允许插到仓库前
#                         work_list.insert(idx_d, order_d)
#                         feasible_d, route_state_pd, _ = check_route_feasible1(
#                             ins=ins,
#                             route=work_list,
#                             fleet_size=route.fleetSize
#                         )
#                         if feasible_d:
#                             old_energy = calc_total_energy(route)
#                             temp_route_d = route_state_pd
#                             cur_energy = calc_total_energy(route=temp_route_d)  # 计算当前能量消耗
#                             delta_energy = cur_energy - old_energy
#                             # 记录插入方案
#                             insert_cost_record.append([order, route_id, idx_p, idx_d, delta_energy])
#                             # 更新当前订单的最优插入方案
#                             if delta_energy < cur_best_regret[-1]:
#                                 cur_best_regret[0] = route_id
#                                 cur_best_regret[1] = idx_p
#                                 cur_best_regret[2] = idx_d
#                                 cur_best_regret[3] = delta_energy

#         insert_cost_best[order] = cur_best_regret  # 记录每个订单的最优插入方案

#     # 计算每个插入方案的regret值（与最优方案的差值）
#     for record in insert_cost_record:
#         record[-1] -= insert_cost_best[record[0]][-1]

#     # insert_cost_record_sort = sorted(insert_cost_record, key=lambda x: x[-1])

#     # 检查是否存在不能插入的order
#     for order in insert_cost_best:
#         if insert_cost_best[order][0] is None:
#             insert_cost_record.append([order, None, None, None, -float('inf')])

#     return insert_cost_record
def find_regret_insert_index(sol,
                             ins,
                             orders):
    insert_cost_record = list()  # 记录所有插入方案及其代价
    insert_cost_best = dict()    # 记录每个订单的最优插入方案

    for order in orders:
        order_p = ins.graph.orderDict[order].p.vertexID  # 取货点编号
        order_d = ins.graph.orderDict[order].d.vertexID  # 送货点编号

        cur_best_regret = [None, None, None, float('inf')]  # [route_id, idx_p, idx_d, cost]

        for route_id, route in sol.routes.items():
            end_idx = len(route.routeList) - 1  # 末站索引
            # 遍历所有可插入取货点的位置（不先验P可行，直接成对评估）
            idx_p_list = list(range(1, end_idx))
            if len(idx_p_list) > MAX_P_SAMPLES:
                idx_p_list = list(np.random.choice(idx_p_list, size=MAX_P_SAMPLES, replace=False))
            for idx_p in idx_p_list:
                base_list = route.routeList[:]        # list 的浅拷贝（轻量）
                base_list.insert(idx_p, order_p)

                work_list = base_list[:]
                base_len  = len(work_list)
                idx_d_list = list(range(idx_p + 1, base_len))
                if len(idx_d_list) > MAX_D_SAMPLES:
                    idx_d_list = list(np.random.choice(idx_d_list, size=MAX_D_SAMPLES, replace=False))
                for idx_d in idx_d_list:
                    work_list.insert(idx_d, order_d)

                    # 仅用当前 fleet_size 做一次性(P,D)可行性检查（不扩容）
                    feasible_d, route_state_pd, _ = check_route_feasible1(
                        ins=ins,
                        route=work_list,
                        fleet_size=route.fleetSize
                    )
                    if feasible_d:
                        old_energy = calc_total_energy(route)
                        temp_route_d = route_state_pd
                        cur_energy = calc_total_energy(route=temp_route_d)  # 计算当前能量消耗
                        delta_energy = cur_energy - old_energy
                        # 记录插入方案
                        insert_cost_record.append([order, route_id, idx_p, idx_d, delta_energy])
                        # 更新当前订单的最优插入方案
                        if delta_energy < cur_best_regret[-1]:
                            cur_best_regret[0] = route_id
                            cur_best_regret[1] = idx_p
                            cur_best_regret[2] = idx_d
                            cur_best_regret[3] = delta_energy

                    work_list.pop(idx_d)  # 回溯

        insert_cost_best[order] = cur_best_regret  # 记录每个订单的最优插入方案

    # 计算每个插入方案的regret值（与最优方案的差值）
    for record in insert_cost_record:
        record[-1] -= insert_cost_best[record[0]][-1]

    # insert_cost_record_sort = sorted(insert_cost_record, key=lambda x: x[-1])

    # 检查是否存在不能插入的order
    for order in insert_cost_best:
        if insert_cost_best[order][0] is None:
            insert_cost_record.append([order, None, None, None, -float('inf')])

    return insert_cost_record

class EnergyRegretRepair(object):
    # EnergyRegret修复算子类，实现基于regret值的插入策略

    def __repr__(self):
        return 'ALNS repair op: EnergyRegretRepair'

    @staticmethod
    def do_repair(sol,
                  ins,
                  unassign_orders):
        """
        采用regret插入策略修复所有未分配订单：  
        1. 每轮优先插入regret值最大的订单
        2. 若无法插入任何路径，则新建一条只包含该订单的路径
        """
        # 回退用，保存修复前解状态
        sol_backup = deepcopy(sol)
        cnt = 0
        while unassign_orders:
            cnt+=1
            insert_cost_record = find_regret_insert_index(sol=sol,
                                                          ins=ins,
                                                          orders=unassign_orders)

            # insert_cost_record_pd = pd.DataFrame(insert_cost_record,
            #                                      columns=['order', 'route_id', 'idx_p', 'idx_d', 'regret_value'])

            # 降序
            # insert_cost_record_pd = insert_cost_record_pd.sort_values(by=["order", "regret_value"],
            #                                                           ascending=[True, False])

            # Choose order by regret (second-best - best), insert at that order's best position.
            best_by_order = {}
            best_regret = {}
            second_regret = {}
            for rec in insert_cost_record:
                order = rec[0]
                route_id = rec[1]
                if order not in best_regret:
                    best_regret[order] = None
                    second_regret[order] = None
                if route_id is None:
                    if order not in best_by_order:
                        best_by_order[order] = rec
                    continue

                r = float(rec[4])
                prev_best = best_regret[order]
                prev_second = second_regret[order]
                if best_by_order.get(order) is None or prev_best is None or r < prev_best:
                    second_regret[order] = prev_best
                    best_regret[order] = r
                    best_by_order[order] = rec
                elif prev_second is None or r < prev_second:
                    second_regret[order] = r

            if not best_by_order:
                return sol_backup, True

            candidates = []
            for order, rec in best_by_order.items():
                if rec[1] is None:
                    regret_value = -float("inf")
                else:
                    best_r = 0.0 if best_regret[order] is None else float(best_regret[order])
                    second_r = second_regret[order]
                    if second_r is None:
                        regret_value = float("inf")
                    else:
                        regret_value = max(0.0, float(second_r) - best_r)
                candidates.append((regret_value, order, rec))

            candidates.sort(key=lambda x: x[0], reverse=True)
            _, order, best_rec = candidates[0]

            # remove
            unassign_orders.remove(order)
            # 判断是否为 None，若为None则新建路径
            if best_rec[1] is None:
                # 检查集群数是否超限
                if len(sol.routes) == ins.para.droneMaxGroup:
                    # 回退到修复前状态
                    return sol_backup,True
                new_route = Route()
                new_route_list = [0, ins.graph.orderDict[order].p.vertexID, ins.graph.orderDict[order].d.vertexID,
                                  ins.vertexNum - 1]
                fleet_size = math.ceil(
                    ins.graph.vertexDict[ins.graph.orderDict[order].p.vertexID].demand / ins.para.single_Q)
                new_route.input_and_calc_info_by_route(ins=ins,
                                                       fleet_size=fleet_size,
                                                       route_list=new_route_list,
                                                       order_list=[order])
                if list(sol.routes.keys()):
                    new_route_id = max(list(sol.routes.keys())) + 1
                else:
                    new_route_id = 0
                new_route.routeID = new_route_id
                sol.add_route_into_sol(route_id=new_route_id,
                                       route=new_route)
                # sol.route_cont_orders[order] = new_route.routeID
            else:
                # 可插入到已有路径
                best_route_id = best_rec[1]
                sol.totalCost -= sol.routes[best_route_id].routeCost
                insert_route_list = deepcopy(sol.routes[best_route_id].routeList)
                insert_order_list = deepcopy(sol.routes[best_route_id].orderList)
                # 插入取货点和送货点
                insert_route_list.insert(best_rec[2], ins.graph.orderDict[order].p.vertexID)
                insert_route_list.insert(best_rec[3], ins.graph.orderDict[order].d.vertexID)
                insert_order_list.append(order)
                # 更新路径信息
                sol.routes[best_route_id].initial_info()
                sol.routes[best_route_id].input_and_calc_info_by_route(ins=ins,
                                                                       fleet_size=sol.routes[best_route_id].fleetSize,
                                                                       route_list=insert_route_list,
                                                                       order_list=insert_order_list)
                sol.route_cont_orders.add(order, best_route_id)
                # sol.route_cont_orders[order] = best_route_id
                sol.totalCost += sol.routes[best_route_id].routeCost
        return sol,False  # 返回修复后的解


# 新版 fleet-aware 修复实现：
# 先用 fleet-aware 候选保证可行，再按能耗 regret 选择修复顺序。
from copy import deepcopy as _deepcopy
from ALNS.OpsRepair.FleetAwareInsertion import (
    add_single_order_route as _add_single_order_route,
    apply_insert_candidate as _apply_insert_candidate,
    enumerate_insert_candidates as _enumerate_insert_candidates,
)


class EnergyRegretRepair(object):
    """能耗 Regret 修复算子。

    先按订单聚合可行候选，再用能耗增量计算 regret。
    它优先修复“如果现在不插入，后续能耗代价可能明显变差”的订单。
    """
    def __repr__(self):
        return 'ALNS repair op: EnergyRegretRepair'

    @staticmethod
    def do_repair(sol, ins, unassign_orders):
        sol_backup = _deepcopy(sol)
        while unassign_orders:
            candidates = _enumerate_insert_candidates(
                sol=sol,
                ins=ins,
                orders=list(unassign_orders),
                max_p_samples=MAX_P_SAMPLES,
                max_d_samples=MAX_D_SAMPLES,
            )

            if not candidates:
                order = unassign_orders[0]
                if len(sol.routes) >= int(ins.para.droneMaxGroup):
                    return sol_backup, True
                if not _add_single_order_route(sol, ins, order):
                    return sol_backup, True
                unassign_orders.remove(order)
                continue

            by_order = {}
            for cand in candidates:
                by_order.setdefault(cand["order"], []).append(cand)

            scored = []
            for order, rows in by_order.items():
                # 直接按 energy regret 选择订单；成本只作为同能耗候选的打破平局项。
                rows = sorted(rows, key=lambda c: (float(c["energy_delta"]), float(c["delta_cost"])))
                best = rows[0]
                if len(rows) > 1:
                    second = float(rows[1]["energy_delta"])
                else:
                    second = float(best["energy_delta"]) + 1e6
                regret = max(0.0, second - float(best["energy_delta"]))
                scored.append((regret, -float(best["energy_delta"]), -float(best["delta_cost"]), order, best))

            _, _, _, order, best = max(scored, key=lambda x: x[:4])
            _apply_insert_candidate(sol, ins, best)
            unassign_orders.remove(order)

        return sol, False




