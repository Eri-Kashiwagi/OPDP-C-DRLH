# -*- coding: utf-8 -*-
# @Time     : 2025-04-19-16:23
import numpy as np
from Ins.common import *
from Ins.Instance import Instance
from ALNS.BaseFiles.Solution import Solution
from ALNS.BaseFiles.Route import Route

MAX_P_SAMPLES = 8
MAX_D_SAMPLES = 8


# 计算路径的总等待时间
def calc_wait_time(ins: Instance,
                   route: Route):
    total_wait_time = 0

    for index_ in range(1, len(route.routeList) - 1):
        cur_serve_time = route.timeTable[index_]

        # 当前等待时间 = 当前服务时间 - 顶点的最早准备时间
        cur_wait_time = cur_serve_time - ins.graph.vertexDict[route.routeList[index_]].readyTime
        if cur_wait_time > 0:
            total_wait_time += cur_wait_time

    return total_wait_time

# 找到最小等待时间的插入位置
def find_min_wait_insert(sol: Solution,
                         ins: Instance,
                         orders):
    best_route_id = None  # 最优路径的ID
    best_order = None  # 最优订单
    best_insert_id_p = None  # 最优插入点（取货点）
    best_insert_id_d = None  # 最优插入点（送货点）
    best_insert_wait_time = float('inf')  # 最小等待时间
    best_fleet_size = None  # 最优车队规模

    for order in orders:
        order_p = ins.graph.orderDict[order].p.vertexID  # 订单取货点的顶点ID
        order_d = ins.graph.orderDict[order].d.vertexID  # 订单送货点的顶点ID

        for route_id, route in sol.routes.items():
            idx_p_list = list(range(1, len(route.routeList)))
            if len(idx_p_list) > MAX_P_SAMPLES:
                idx_p_list = list(np.random.choice(idx_p_list, size=MAX_P_SAMPLES, replace=False))
            for idx_p in idx_p_list:
                base_list = route.routeList[:]        # list 的浅拷贝（轻量）
                base_list.insert(idx_p, order_p)

                feasible_p, route_state_p, inf_con = check_route_feasible1(
                    ins=ins,
                    route=base_list,                  # 传 list；函数内部会再 list() 一份
                    fleet_size=route.fleetSize
                )
                work_list = base_list[:]
                if feasible_p:
                    work_list = route_state_p.routeList[:]   # 工作副本（只改 list）
                    base_len  = len(work_list)
                    idx_d_list = list(range(idx_p + 1, base_len))
                    if len(idx_d_list) > MAX_D_SAMPLES:
                        idx_d_list = list(np.random.choice(idx_d_list, size=MAX_D_SAMPLES, replace=False))
                    for idx_d in idx_d_list:
                        work_list.insert(idx_d, order_d)
                        feasible_d, route_state_pd, inf_con_d = check_route_feasible1(
                            ins=ins,
                            route=work_list,
                            fleet_size=route.fleetSize
                        )
                        if feasible_d:
                            temp_route_d = route_state_pd
                            cur_wait_time = calc_wait_time(ins=ins,
                                                           route=temp_route_d)  # 计算当前等待时间

                            if cur_wait_time < best_insert_wait_time:  # 更新最优插入点
                                best_insert_wait_time = cur_wait_time
                                best_order = order
                                best_route_id = route_id
                                best_insert_id_p = idx_p
                                best_insert_id_d = idx_d
                                best_fleet_size = route.fleetSize
                        elif (inf_con_d.get('time windows', 0) != 1) and \
                             (inf_con_d.get('load', 0) == 1 or inf_con_d.get('energy', 0) == 1):
                            if route.fleetSize < ins.para.numberEachGroup:
                                cur_total_load = sum_demand(route=route, ins=ins)
                                cur_total_load += ins.graph.vertexDict[order_p].demand
                                use_fleet_pd = max(route.fleetSize, math.ceil(cur_total_load / ins.para.single_Q))
                                if use_fleet_pd > ins.para.numberEachGroup:
                                    use_fleet_pd = ins.para.numberEachGroup

                                feasible_d2, route_state_pd2, _ = check_route_feasible1(
                                    ins=ins,
                                    route=work_list,
                                    fleet_size=use_fleet_pd
                                )
                                if feasible_d2:
                                    temp_route_d2 = route_state_pd2
                                    cur_wait_time2 = calc_wait_time(ins=ins, route=temp_route_d2)
                                    if cur_wait_time2 < best_insert_wait_time:
                                        best_insert_wait_time = cur_wait_time2
                                        best_order = order
                                        best_route_id = route_id
                                        best_insert_id_p = idx_p
                                        best_insert_id_d = idx_d
                                        best_fleet_size = use_fleet_pd
                        work_list.pop(idx_d)  # 回溯

                 # fleetSize
                else:
                        # 若插入取货点不可行，判断不可行原因
                    if inf_con['time windows'] != 1:
                        if inf_con['load'] == 1 or inf_con['energy'] == 1:
                            if(route.fleetSize ==  ins.para.numberEachGroup):
                                continue
                            # 若因载重或能量不可行，尝试增加车队规模
                            cur_total_load = sum_demand(route=route,
                                                        ins=ins)
                            cur_total_load += ins.graph.vertexDict[order_p].demand
                            cur_fleet_size = math.ceil(cur_total_load / ins.para.single_Q)

                            # check insert p feasible
                            base_list = route.routeList[:]   # 重新用原始路的拷贝
                            base_list.insert(idx_p, order_p)
                            use_fleet_p = max(route.fleetSize, cur_fleet_size)

                            feasible_p2, route_state_p2, _ = check_route_feasible1(
                                ins=ins,
                                route=base_list,
                                fleet_size=use_fleet_p  
                            )

                            if feasible_p2:
                                work_list = route_state_p2.routeList[:]   # 工作副本（只改 list）
                                base_len  = len(work_list)
                                idx_d_list = list(range(idx_p + 1, base_len))
                                if len(idx_d_list) > MAX_D_SAMPLES:
                                    idx_d_list = list(np.random.choice(idx_d_list, size=MAX_D_SAMPLES, replace=False))
                                for idx_d in idx_d_list:
                                    work_list.insert(idx_d, order_d)
                                    feasible_d, route_state_pd, inf_con_d = check_route_feasible1(
                                        ins=ins,
                                        route=work_list,
                                        fleet_size=use_fleet_p
                                    )
                                    if feasible_d:
                                        temp_route_d = route_state_pd
                                        cur_wait_time = calc_wait_time(ins=ins,
                                                                       route=temp_route_d)

                                        if cur_wait_time < best_insert_wait_time:
                                            best_insert_wait_time = cur_wait_time
                                            best_order = order
                                            best_route_id = route_id
                                            best_insert_id_p = idx_p
                                            best_insert_id_d = idx_d
                                            best_fleet_size = use_fleet_p
                                    elif (inf_con_d.get('time windows', 0) != 1) and \
                                         (inf_con_d.get('load', 0) == 1 or inf_con_d.get('energy', 0) == 1):
                                        feasible_d2, route_state_pd2, _ = check_route_feasible1(
                                            ins=ins,
                                            route=work_list,
                                            fleet_size=use_fleet_p
                                        )
                                        if feasible_d2:
                                            temp_route_d2 = route_state_pd2
                                            cur_wait_time2 = calc_wait_time(ins=ins, route=temp_route_d2)
                                            if cur_wait_time2 < best_insert_wait_time:
                                                best_insert_wait_time = cur_wait_time2
                                                best_order = order
                                                best_route_id = route_id
                                                best_insert_id_p = idx_p
                                                best_insert_id_d = idx_d
                                                best_fleet_size = use_fleet_p
                                    work_list.pop(idx_d)  # 回溯

    return best_route_id, best_order, best_insert_id_p, best_insert_id_d, best_fleet_size
# def find_min_wait_insert(sol: Solution,
#                          ins: Instance,
#                          orders):
#     best_route_id = None  # 最优路径的ID
#     best_order = None  # 最优订单
#     best_insert_id_p = None  # 最优插入点（取货点）
#     best_insert_id_d = None  # 最优插入点（送货点）
#     best_insert_wait_time = float('inf')  # 最小等待时间
#     best_fleet_size = None  # 最优车队规模

#     for order in orders:
#         order_p = ins.graph.orderDict[order].p.vertexID  # 订单取货点的顶点ID
#         order_d = ins.graph.orderDict[order].d.vertexID  # 订单送货点的顶点ID

#         for route_id, route in sol.routes.items():
#             end_idx = len(route.routeList) - 1  # 末站索引（送货点只能插到它之前）

#             for idx_p in range(1, end_idx):
#                 base_list = route.routeList[:]        # list 的浅拷贝（轻量）
#                 base_list.insert(idx_p, order_p)

#                 work_list = base_list[:]
#                 base_len  = len(work_list)

#                 # 成对评估：在插入了P的序列上枚举D（不先验P可行）
#                 for idx_d in range(idx_p + 1, base_len):  # 通常只允许插到仓库前
#                     work_list.insert(idx_d, order_d)

#                     # 先用当前fleet_size验证一次成对插入
#                     feasible_d, route_state_pd, inf_con = check_route_feasible1(
#                         ins=ins,
#                         route=work_list,
#                         fleet_size=route.fleetSize
#                     )
#                     if feasible_d:
#                         temp_route_d = route_state_pd
#                         cur_wait_time = calc_wait_time(ins=ins,
#                                                        route=temp_route_d)  # 计算当前等待时间

#                         if cur_wait_time < best_insert_wait_time:  # 更新最优插入点
#                             best_insert_wait_time = cur_wait_time
#                             best_order = order
#                             best_route_id = route_id
#                             best_insert_id_p = idx_p
#                             best_insert_id_d = idx_d
#                             best_fleet_size = route.fleetSize
#                     else:
#                         # 若因载重或能量不可行，尝试在同一候选序列上增加车队规模后再验
#                         if inf_con.get('time windows', 0) != 1 and \
#                            (inf_con.get('load', 0) == 1 or inf_con.get('energy', 0) == 1):

#                             if route.fleetSize < ins.para.numberEachGroup:
#                                 cur_total_load = sum_demand(route=route, ins=ins)
#                                 cur_total_load += ins.graph.vertexDict[order_p].demand
#                                 cur_fleet_size = math.ceil(cur_total_load / ins.para.single_Q)
#                                 if cur_fleet_size < route.fleetSize:
#                                     cur_fleet_size = route.fleetSize
#                                 if cur_fleet_size > ins.para.numberEachGroup:
#                                     cur_fleet_size = ins.para.numberEachGroup

#                                 feasible_d2, route_state_pd2, _ = check_route_feasible1(
#                                     ins=ins,
#                                     route=work_list,
#                                     fleet_size=cur_fleet_size
#                                 )
#                                 if feasible_d2:
#                                     temp_route_d2 = route_state_pd2
#                                     cur_wait_time2 = calc_wait_time(ins=ins,
#                                                                     route=temp_route_d2)
#                                     if cur_wait_time2 < best_insert_wait_time:
#                                         best_insert_wait_time = cur_wait_time2
#                                         best_order = order
#                                         best_route_id = route_id
#                                         best_insert_id_p = idx_p
#                                         best_insert_id_d = idx_d
#                                         best_fleet_size = cur_fleet_size

#                     work_list.pop(idx_d)  # 回溯

#     return best_route_id, best_order, best_insert_id_p, best_insert_id_d, best_fleet_size

# 等待时间修复操作类
class WaitTimeRepair(object):
    def __repr__(self):
        return 'ALNS repair op: WaitTimeRepair'

    @staticmethod
    def do_repair(sol,
                  ins,
                  unassign_orders):
        sol_backup = deepcopy(sol)
        while unassign_orders:
            # 找到最优插入点
            best_route_id, best_order, best_insert_id_p, best_insert_id_d, best_fleet_size = find_min_wait_insert(sol=sol,
                                                                                                 ins=ins,
                                                                                                 orders=unassign_orders)
            if best_route_id is None:
                # 如果没有可行路径，为订单创建新路径
                if len(sol.routes) == ins.para.droneMaxGroup:
                    # 回退到修复前状态
                    return sol_backup,True
                new_route = Route()
                cur_order = unassign_orders[0]
                new_route_list = [0, ins.graph.orderDict[cur_order].p.vertexID,
                                  ins.graph.orderDict[cur_order].d.vertexID,
                                  ins.vertexNum - 1]

                fleet_size = math.ceil(
                    ins.graph.vertexDict[ins.graph.orderDict[cur_order].p.vertexID].demand / ins.para.single_Q)

                new_route.input_and_calc_info_by_route(ins=ins,
                                                       fleet_size=fleet_size,
                                                       route_list=new_route_list,
                                                       order_list=[cur_order])

                if list(sol.routes.keys()):
                    new_route_id = max(list(sol.routes.keys())) + 1
                else:
                    new_route_id = 0
                new_route.routeID = new_route_id

                sol.add_route_into_sol(route_id=new_route_id,
                                       route=new_route)

                unassign_orders.remove(cur_order)

            else:
                if(best_fleet_size!=None):
                    sol.routes[best_route_id].fleetSize = best_fleet_size
                # 插入订单到已有路径
                insert_route_list = deepcopy(sol.routes[best_route_id].routeList)
                insert_order_list = deepcopy(sol.routes[best_route_id].orderList)

                sol.totalCost -= sol.routes[best_route_id].routeCost

                # 插入取货点和送货点
                insert_route_list.insert(best_insert_id_p, ins.graph.orderDict[best_order].p.vertexID)
                insert_route_list.insert(best_insert_id_d, ins.graph.orderDict[best_order].d.vertexID)
                insert_order_list.append(best_order)

                # 更新路径信息
                sol.routes[best_route_id].initial_info()
                sol.routes[best_route_id].input_and_calc_info_by_route(ins=ins,
                                                                       fleet_size=sol.routes[best_route_id].fleetSize,
                                                                       route_list=insert_route_list,
                                                                       order_list=insert_order_list)

                sol.route_cont_orders.add(best_order, best_route_id)
                sol.totalCost += sol.routes[best_route_id].routeCost

                unassign_orders.remove(best_order)

        return sol,False


# 新版 fleet-aware 修复实现：
# Wait 指标只在可行候选之间比较，候选生成阶段会枚举 fleet size 处理 load/energy。
from copy import deepcopy as _deepcopy
from ALNS.OpsRepair.FleetAwareInsertion import (
    add_single_order_route as _add_single_order_route,
    apply_insert_candidate as _apply_insert_candidate,
    enumerate_insert_candidates as _enumerate_insert_candidates,
)


class WaitTimeRepair(object):
    """等待时间优先修复算子。

    在可行候选中选择总等待时间最短的插入方式。
    该算子倾向于减少早到等待，使路线时间表更紧凑。
    """
    def __repr__(self):
        return 'ALNS repair op: WaitTimeRepair'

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

            # 直接按等待时间选择；等待时间越短越好。
            best = min(candidates, key=lambda c: (float(c["wait_time"]), float(c["delta_cost"])))
            _apply_insert_candidate(sol, ins, best)
            unassign_orders.remove(best["order"])

        return sol, False

