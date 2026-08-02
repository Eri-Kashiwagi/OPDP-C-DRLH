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
# def find_regret_insert_index(sol,
#                              ins,
#                              orders):
#     insert_cost_record = list()  # 记录所有插入方案及其代价
#     insert_cost_best = dict()    # 记录每个订单的最优插入方案

#     for order in orders:
#         order_p = ins.graph.orderDict[order].p.vertexID  # 取货点编号
#         order_d = ins.graph.orderDict[order].d.vertexID  # 送货点编号

#         cur_best_regret = [None, None, None, float('inf'), None]  

#         for route_id, route in sol.routes.items():
#             # 遍历所有可插入取货点的位置
#             for idx_p in range(1, len(route.routeList)):
#                 temp_route = route.routeList[:]
#                 temp_route.insert(idx_p, order_p)

#                 # check insert p feasible
#                 feasible_p, _, inf_con = check_route_feasible1(ins=ins,
#                                                               route=temp_route,
#                                                               fleet_size=route.fleetSize)
#                 work_list = temp_route[:]
#                 if feasible_p:
#                     work_list = _.routeList[:]
#                     base_len  = len(work_list)
#                     for idx_d in range(idx_p + 1, base_len):
#                         work_list.insert(idx_d, order_d)
#                         # check insert d feasible
#                         feasible_d, _2, inf_con = check_route_feasible1(ins=ins,
#                                                                        route=work_list,
#                                                                        fleet_size=route.fleetSize)

#                         if feasible_d:
#                             temp_route_d = _2
#                             # 记录插入方案
#                             insert_cost_record.append(
#                                 [order, route_id, idx_p, idx_d, temp_route_d.routeCost, temp_route_d.fleetSize]
#                             )
#                             # 更新当前订单的最优插入方案
#                             if temp_route_d.routeCost < cur_best_regret[3]:
#                                 cur_best_regret[0] = route_id
#                                 cur_best_regret[1] = idx_p
#                                 cur_best_regret[2] = idx_d
#                                 cur_best_regret[3] = temp_route_d.routeCost
#                                 cur_best_regret[4] = temp_route_d.fleetSize
#                         work_list.pop(idx_d)
#                 else:
#                     # 若插入取货点不可行，判断不可行原因
#                     if inf_con['time windows'] != 1:
#                         if inf_con['load'] == 1 or inf_con['energy'] == 1:
#                             if(route.fleetSize ==  ins.para.numberEachGroup):
#                                 continue
#                             cur_total_load = sum_demand(route=route,
#                                                         ins=ins)
#                             cur_total_load += ins.graph.vertexDict[order_p].demand
#                             cur_fleet_size = math.ceil(cur_total_load / ins.para.single_Q)
#                             # check insert p feasible
#                             base_list = route.routeList[:]   # 重新用原始路的拷贝
#                             base_list.insert(idx_p, order_p)
#                             use_fleet_p = max(route.fleetSize, cur_fleet_size)

#                             # check insert p feasible
#                             feasible_p, _, inf_con = check_route_feasible1(ins=ins,
#                                                                           route=base_list,
#                                                                           fleet_size=use_fleet_p)

#                             if feasible_p:
#                                 work_list = _.routeList[:]   # 工作副本（只改 list）
#                                 base_len  = len(work_list)
                        
#                                 for idx_d in range(idx_p + 1, base_len):
#                                     work_list.insert(idx_d, order_d)
#                                     feasible_d, route_state_pd, _1 = check_route_feasible1(
#                                         ins=ins,
#                                         route=work_list,
#                                         fleet_size=route.fleetSize
#                                     )

#                                     if feasible_d:
#                                         # 记录插入方案
#                                         insert_cost_record.append(
#                                             [order, route_id, idx_p, idx_d, route_state_pd.routeCost, route_state_pd.fleetSize]
#                                         )
#                                         # 更新当前订单的最优插入方案
#                                         if route_state_pd.routeCost < cur_best_regret[3]:
#                                             cur_best_regret[0] = route_id
#                                             cur_best_regret[1] = idx_p
#                                             cur_best_regret[2] = idx_d
#                                             cur_best_regret[3] = route_state_pd.routeCost
#                                             cur_best_regret[4] = route_state_pd.fleetSize
#                                     work_list.pop(idx_d)

#         insert_cost_best[order] = cur_best_regret  # 记录每个订单的最优插入方案

#      # 计算 regret：用候选 cost 减去 best_cost，并把差值写回 record[4]
#     for record in insert_cost_record:
#         best_cost = insert_cost_best[record[0]][3]
#         record[4] = record[4] - best_cost  

#     # 不可插入的订单补一行占位
#     for order in insert_cost_best:
#         if insert_cost_best[order][0] is None:
#             insert_cost_record.append([order, None, None, None, -float('inf'), None])

#     return insert_cost_record

def find_regret_insert_index(sol,
                             ins,
                             orders):
    insert_cost_record = list()  # 记录所有插入方案及其代价
    insert_cost_best = dict()    # 记录每个订单的最优插入方案

    for order in orders:
        order_p = ins.graph.orderDict[order].p.vertexID  # 取货点编号
        order_d = ins.graph.orderDict[order].d.vertexID  # 送货点编号

        cur_best_regret = [None, None, None, float('inf'), None]  

        for route_id, route in sol.routes.items():
            # 遍历所有可插入取货点的位置（不先验 P 可行，直接做成对评估）
            idx_p_list = list(range(1, len(route.routeList)))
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

                    # 先用当前 fleet_size 验证一次成对插入
                    feasible_d, route_state_pd, inf_con = check_route_feasible1(
                        ins=ins,
                        route=work_list,
                        fleet_size=route.fleetSize
                    )
                    if feasible_d:
                        temp_route_d = route_state_pd
                        insert_cost_record.append(
                            [order, route_id, idx_p, idx_d, temp_route_d.routeCost, temp_route_d.fleetSize]
                        )
                        if temp_route_d.routeCost < cur_best_regret[3]:
                            cur_best_regret[0] = route_id
                            cur_best_regret[1] = idx_p
                            cur_best_regret[2] = idx_d
                            cur_best_regret[3] = temp_route_d.routeCost
                            cur_best_regret[4] = temp_route_d.fleetSize
                    else:
                        # 若因载重或能量不可行，尝试在同一候选序列上放大 fleet_size 后再验
                        if inf_con.get('time windows', 0) != 1 and \
                           (inf_con.get('load', 0) == 1 or inf_con.get('energy', 0) == 1):
                            if route.fleetSize < ins.para.numberEachGroup:
                                cur_total_load = sum_demand(route=route, ins=ins)
                                cur_total_load += ins.graph.vertexDict[order_p].demand
                                cur_fleet_size = math.ceil(cur_total_load / ins.para.single_Q)
                                use_fleet_p = max(route.fleetSize, cur_fleet_size)
                                if use_fleet_p > ins.para.numberEachGroup:
                                    use_fleet_p = ins.para.numberEachGroup

                                feasible_d2, route_state_pd2, _ = check_route_feasible1(
                                    ins=ins,
                                    route=work_list,
                                    fleet_size=use_fleet_p
                                )
                                if feasible_d2:
                                    temp_route_d2 = route_state_pd2
                                    insert_cost_record.append(
                                        [order, route_id, idx_p, idx_d, temp_route_d2.routeCost, temp_route_d2.fleetSize]
                                    )
                                    if temp_route_d2.routeCost < cur_best_regret[3]:
                                        cur_best_regret[0] = route_id
                                        cur_best_regret[1] = idx_p
                                        cur_best_regret[2] = idx_d
                                        cur_best_regret[3] = temp_route_d2.routeCost
                                        cur_best_regret[4] = temp_route_d2.fleetSize

                    work_list.pop(idx_d)  # 回溯

        insert_cost_best[order] = cur_best_regret  # 记录每个订单的最优插入方案

     # 计算 regret：用候选 cost 减去 best_cost，并把差值写回 record[4]
    for record in insert_cost_record:
        best_cost = insert_cost_best[record[0]][3]
        record[4] = record[4] - best_cost  

    # 不可插入的订单补一行占位
    for order in insert_cost_best:
        if insert_cost_best[order][0] is None:
            insert_cost_record.append([order, None, None, None, -float('inf'), None])

    return insert_cost_record
class RegretRepair(object):
    # Regret修复算子类，实现基于regret值的插入策略

    def __repr__(self):
        return 'ALNS repair op: RegretRepair'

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

            # --------- 按订单聚合候选插入记录，并计算每个订单的 regret 值 ---------

            best_by_order = {}     # order -> 该订单当前“最优”的插入记录 rec（对应最小 cost / 最小 rec[4]）
            best_regret = {}       # order -> 该订单“最小”的 cost 值（best）
            second_regret = {}     # order -> 该订单“第二小”的 cost 值（second best）

            for rec in insert_cost_record:     # 遍历所有候选插入方案记录
                order = rec[0]                 # 订单编号
                route_id = rec[1]              # 路径编号（None 表示该订单没有可插入的路径方案）

                # 初始化：给这个订单准备 best / second best 的占位
                if order not in best_regret:
                    best_regret[order] = None
                    second_regret[order] = None

                # 如果 route_id 为 None，说明“该订单不可插入任何已有路径”
                # 这里只记录一个占位 rec（用于后面判断要不要新建路径），不参与 regret 计算
                if route_id is None:
                    if order not in best_by_order:
                        best_by_order[order] = rec
                    continue

                # r 代表该插入方案对应的“代价值”（你这里 rec[4]）
                # 注意：它在你的实现里到底是 cost 还是 Δcost 或已经处理过的 regret，需要你自己确认
                r = float(rec[4])

                prev_best = best_regret[order]       # 该订单当前最小 cost
                prev_second = second_regret[order]   # 该订单当前第二小 cost

                # 更新 best / second best
                # 条件：如果该订单还没有 best，或者 r 更小，则 r 成为新的 best，原 best 下沉为 second
                if best_by_order.get(order) is None or prev_best is None or r < prev_best:
                    second_regret[order] = prev_best
                    best_regret[order] = r
                    best_by_order[order] = rec

                # 否则，如果 r 介于 best 和 second 之间，则更新 second
                elif prev_second is None or r < prev_second:
                    second_regret[order] = r


            # 如果 best_by_order 为空，说明没有任何订单记录（理论上不该发生，除非 insert_cost_record 为空）
            if not best_by_order:
                return sol_backup, True


            # --------- 计算每个订单的 regret_value，并选 regret 最大的订单插入 ---------
            candidates = []  # 列表元素：(regret_value, order, best_record)

            for order, rec in best_by_order.items():

                # 如果该订单不可插入（rec[1] is None），你把 regret 设为 -inf
                # 这样它在排序时会被放到最后（不会优先处理）
                if rec[1] is None:
                    regret_value = -float("inf")

                else:
                    # best_r：该订单的 best cost（最小 cost）
                    best_r = 0.0 if best_regret[order] is None else float(best_regret[order])

                    # second_r：该订单的 second best cost（第二小 cost）
                    second_r = second_regret[order]

                    # 如果没有 second best（候选方案只有 1 个），你把 regret 设为 +inf
                    # 这会让该订单在排序时被优先选择
                    if second_r is None:
                        regret_value = float("inf")
                    else:
                        # regret = second_best - best_best
                        # 用 max(0, ...) 防止数值误差导致的负数
                        regret_value = max(0.0, float(second_r) - best_r)

                candidates.append((regret_value, order, rec))


            # 按 regret_value 从大到小排序，取最大的
            candidates.sort(key=lambda x: x[0], reverse=True)
            _, order, best_rec = candidates[0]   # order：要插入的订单；best_rec：该订单的“最优插入记录”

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
                                                                       fleet_size=best_rec[5],
                                                                       route_list=insert_route_list,
                                                                       order_list=insert_order_list)
                sol.route_cont_orders.add(order, best_route_id)
                # sol.route_cont_orders[order] = best_route_id
                sol.totalCost += sol.routes[best_route_id].routeCost
        return sol,False  # 返回修复后的解


# 新版 fleet-aware 修复实现：
# Regret 只负责选择“先修哪个订单”，候选本身已由共享工具枚举 fleet size 并验证可行性。
from copy import deepcopy as _deepcopy
from ALNS.OpsRepair.FleetAwareInsertion import (
    add_single_order_route as _add_single_order_route,
    apply_insert_candidate as _apply_insert_candidate,
    enumerate_insert_candidates as _enumerate_insert_candidates,
)


class RegretRepair(object):
    """Regret 修复算子。

    每轮同时考察所有未修复订单。对每个订单计算“第二好插入成本 - 最好插入成本”，
    优先修复 regret 最大的订单，避免后续可选位置迅速变差。
    """
    def __repr__(self):
        return 'ALNS repair op: RegretRepair'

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
                # 同一订单的候选先按成本排序，用前两名计算 regret。
                rows = sorted(rows, key=lambda c: float(c["delta_cost"]))
                best = rows[0]
                second_cost = float(rows[1]["delta_cost"]) if len(rows) > 1 else float(best["delta_cost"]) + 1e6
                regret = max(0.0, second_cost - float(best["delta_cost"]))
                scored.append((regret, order, best))

            # regret 越大，说明该订单越应该优先插入。
            _, order, best = max(scored, key=lambda x: x[0])
            _apply_insert_candidate(sol, ins, best)
            unassign_orders.remove(order)

        return sol, False

