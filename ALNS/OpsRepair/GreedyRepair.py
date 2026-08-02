# -*- coding: utf-8 -*-
# @Time     : 2025-01-23-16:29
import math
import numpy as np
from copy import deepcopy
from Ins.common import *
from ALNS.BaseFiles.Route import Route

MAX_P_SAMPLES = 8
MAX_D_SAMPLES = 8


# 贪心插入索引查找函数，寻找将订单插入到现有路径的最优位置
# 返回最优插入的路径编号、取货点插入位置、送货点插入位置
# 若无法插入，返回None

# def find_greedy_insert_index(sol,
#                              ins,
#                              order):
#     best_route_id = None  # 最优插入的路径编号
#     best_insert_id_p = None  # 取货点插入位置
#     best_insert_id_d = None  # 送货点插入位置
#     best_insert_cost = float('inf')  # 当前最优插入后的路径成本
#     best_fleet_size = None  # 当前最优插入后的车队规模

#     order_p = ins.graph.orderDict[order].p.vertexID  # 取货点编号
#     order_d = ins.graph.orderDict[order].d.vertexID  # 送货点编号

#     # 遍历所有已有路径，尝试插入该订单
#     for route_id, route in sol.routes.items():
#         # 取货点可插入的位置（从1开始，0为仓库）
#         for idx_p in range(1, len(route.routeList)):
#             base_list = route.routeList[:]        # list 的浅拷贝（轻量）
#             base_list.insert(idx_p, order_p)

#             feasible_p, route_state_p, inf_con = check_route_feasible1(
#                 ins=ins,
#                 route=base_list,                  # 传 list；函数内部会再 list() 一份
#                 fleet_size=route.fleetSize
#             )
#             work_list = base_list[:]
#             if feasible_p:
#                 work_list = route_state_p.routeList[:]   # 工作副本（只改 list）
#                 base_len  = len(work_list)
#                 for idx_d in range(idx_p + 1, base_len):  # 通常只允许插到仓库前
#                     work_list.insert(idx_d, order_d)
#                     feasible_d, route_state_pd, _ = check_route_feasible1(
#                         ins=ins,
#                         route=work_list,
#                         fleet_size=route.fleetSize
#                     )
#                     if feasible_d:
#                         temp_route_d = route_state_pd
#                         # 若插入后成本更优，则记录
#                         if temp_route_d.routeCost < best_insert_cost:
#                             best_insert_cost = temp_route_d.routeCost
#                             best_route_id = route_id
#                             best_insert_id_p = idx_p
#                             best_insert_id_d = idx_d
#                     work_list.pop(idx_d)
#             else:
#                 # 若插入取货点不可行，判断不可行原因
#                 if inf_con['time windows'] != 1:
#                     if inf_con['load'] == 1 or inf_con['energy'] == 1:
#                         # 若因载重或能量不可行，尝试增加车队规模
#                         if(route.fleetSize ==  ins.para.numberEachGroup):
#                             continue
#                         cur_total_load = sum_demand(route=route,
#                                                     ins=ins)
#                         cur_total_load += ins.graph.vertexDict[order_p].demand
#                         cur_fleet_size = math.ceil(cur_total_load / ins.para.single_Q)

#                         # check insert p feasible
#                         base_list = route.routeList[:]   # 重新用原始路的拷贝
#                         base_list.insert(idx_p, order_p)
#                         use_fleet_p = max(route.fleetSize, cur_fleet_size)

#                         feasible_p2, route_state_p2, _ = check_route_feasible1(
#                             ins=ins,
#                             route=base_list,
#                             fleet_size=use_fleet_p  
#                         )

#                         if feasible_p2:
#                             work_list = route_state_p2.routeList[:]   # 工作副本（只改 list）
#                             base_len  = len(work_list)
#                             for idx_d in range(idx_p + 1, base_len):  # 通常只允许插到仓库前
#                                 work_list.insert(idx_d, order_d)
#                                 feasible_d, route_state_pd, _ = check_route_feasible1(
#                                     ins=ins,
#                                     route=work_list,
#                                     fleet_size=route.fleetSize
#                                 )
#                                 if feasible_d:
#                                     temp_route_d = route_state_pd
#                                     # 若插入后成本更优，则记录
#                                     if temp_route_d.routeCost < best_insert_cost:
#                                         best_insert_cost = temp_route_d.routeCost
#                                         best_route_id = route_id
#                                         best_insert_id_p = idx_p
#                                         best_insert_id_d = idx_d
#                                 work_list.pop(idx_d)

#     return best_route_id, best_insert_id_p, best_insert_id_d, best_fleet_size  # 返回最优插入方案
def find_greedy_insert_index(sol,
                             ins,
                             order):
    best_route_id = None  # 最优插入的路径编号
    best_insert_id_p = None  # 取货点插入位置
    best_insert_id_d = None  # 送货点插入位置
    best_insert_cost = float('inf')  # 这里存“增量成本Δcost”
    best_fleet_size = None  # 当前最优插入后的车队规模

    order_p = ins.graph.orderDict[order].p.vertexID  # 取货点编号
    order_d = ins.graph.orderDict[order].d.vertexID  # 送货点编号

    # 遍历所有已有路径，尝试插入该订单（成对评估，不先验P可行）
    for route_id, route in sol.routes.items():
        old_cost = route.routeCost
        # 取货点可插入的位置（从1开始，0为仓库）
        idx_p_list = list(range(1, len(route.routeList)))
        if len(idx_p_list) > MAX_P_SAMPLES:
            idx_p_list = list(np.random.choice(idx_p_list, size=MAX_P_SAMPLES, replace=False))
        for idx_p in idx_p_list:
            base_list = route.routeList[:]        # list 的浅拷贝（轻量）
            base_list.insert(idx_p, order_p)

            # 直接在插入了P的序列上，枚举D的位置（必须在仓库前）
            work_list = base_list[:]
            base_len = len(work_list)
            idx_d_list = list(range(idx_p + 1, base_len))
            if len(idx_d_list) > MAX_D_SAMPLES:
                idx_d_list = list(np.random.choice(idx_d_list, size=MAX_D_SAMPLES, replace=False))
            for idx_d in idx_d_list:
                work_list.insert(idx_d, order_d)

                # 先用当前fleet_size验证一次成对插入
                feasible_d, route_state_pd, inf_con = check_route_feasible1(
                    ins=ins,
                    route=work_list,
                    fleet_size=route.fleetSize
                )
                if feasible_d:
                    temp_route_d = route_state_pd
                    delta_cost = temp_route_d.routeCost - old_cost
                    if delta_cost < best_insert_cost:
                        best_insert_cost = delta_cost
                        best_route_id = route_id
                        best_insert_id_p = idx_p
                        best_insert_id_d = idx_d
                        best_fleet_size = route.fleetSize
                else:
                    # 若因载重或能量不可行，尝试增加车队规模（同一候选序列上重验）
                    if (inf_con.get('time windows', 0) != 1) and \
                       (inf_con.get('load', 0) == 1 or inf_con.get('energy', 0) == 1):
                        if route.fleetSize < ins.para.numberEachGroup:
                            cur_total_load = sum_demand(route=route, ins=ins)
                            cur_total_load += ins.graph.vertexDict[order_p].demand
                            cur_fleet_size = max(route.fleetSize,
                                                 math.ceil(cur_total_load / ins.para.single_Q))
                            if cur_fleet_size > ins.para.numberEachGroup:
                                cur_fleet_size = ins.para.numberEachGroup

                            feasible_d2, route_state_pd2, _ = check_route_feasible1(
                                ins=ins,
                                route=work_list,
                                fleet_size=cur_fleet_size
                            )
                            if feasible_d2:
                                temp_route_d2 = route_state_pd2
                                delta_cost2 = temp_route_d2.routeCost - old_cost
                                if delta_cost2 < best_insert_cost:
                                    best_insert_cost = delta_cost2
                                    best_route_id = route_id
                                    best_insert_id_p = idx_p
                                    best_insert_id_d = idx_d
                                    best_fleet_size = cur_fleet_size

                work_list.pop(idx_d)  # 回溯

    return best_route_id, best_insert_id_p, best_insert_id_d, best_fleet_size



class GreedyRepair(object):
    # 贪心修复算子类，实现将未分配订单以最优方式插入到解中

    def __repr__(self):
        return 'ALNS repair op: GreedyRepair'

    @staticmethod
    def do_repair(sol,
                  ins,
                  unassign_orders):
        """
        对所有未分配订单，采用贪心插入策略插入到解中：
        1. 优先尝试插入到已有路径的最优位置
        2. 若无法插入任何路径，则新建一条只包含该订单的路径
        3. 若新建路径后集群数超过最大限制，则本次修复无效，回退
        """
        # 记录修复前的解状态，便于回退
        sol_backup = deepcopy(sol)
        for order in unassign_orders:
            # 查找最优插入方案
            best_route_id, best_insert_id_p, best_insert_id_d, best_fleet_size = find_greedy_insert_index(sol=sol,
                                                                                                         ins=ins,
                                                                                                         order=order)
            if best_route_id is None:
                # 检查集群数是否超限
                if len(sol.routes) == ins.para.droneMaxGroup:
                    # 回退到修复前状态
                    return sol_backup,True
                # 无法插入任何已有路径，新建一条路径
                new_route = Route()
                new_route_list = [0, ins.graph.orderDict[order].p.vertexID, ins.graph.orderDict[order].d.vertexID,
                                  ins.vertexNum - 1]  # 路径为 仓库-取货-送货-仓库
                # 计算所需车队规模
                fleet_size = math.ceil(
                    ins.graph.vertexDict[ins.graph.orderDict[order].p.vertexID].demand / ins.para.single_Q)
                # 路径信息初始化与计算
                new_route.input_and_calc_info_by_route(ins=ins,
                                                       fleet_size=fleet_size,
                                                       route_list=new_route_list,
                                                       order_list=[order])
                # 分配路径编号
                if len(sol.routes) == 0:
                    new_route_id = 0
                else:
                    new_route_id = max(list(sol.routes.keys())) + 1
                new_route.routeID = new_route_id
                # 将新路径加入解中
                sol.add_route_into_sol(route_id=new_route_id,
                                       route=new_route)
            else:
                if(best_fleet_size!=None):
                    sol.routes[best_route_id].fleetSize = best_fleet_size
                # 可插入到已有路径
                insert_route_list = deepcopy(sol.routes[best_route_id].routeList)
                insert_order_list = deepcopy(sol.routes[best_route_id].orderList)
                # 先减去原路径成本
                sol.totalCost -= sol.routes[best_route_id].routeCost
                # 插入取货点和送货点
                insert_route_list.insert(best_insert_id_p, ins.graph.orderDict[order].p.vertexID)
                insert_route_list.insert(best_insert_id_d, ins.graph.orderDict[order].d.vertexID)
                insert_order_list.append(order)
                # 更新路径信息
                sol.routes[best_route_id].initial_info()
                sol.routes[best_route_id].input_and_calc_info_by_route(ins=ins,
                                                                       fleet_size=sol.routes[best_route_id].fleetSize,
                                                                       route_list=insert_route_list,
                                                                       order_list=insert_order_list)
                # 记录订单与路径的对应关系
                sol.route_cont_orders.add(order, best_route_id)
                # sol.route_cont_orders[order] = best_route_id
                # 加上新路径成本
                sol.totalCost += sol.routes[best_route_id].routeCost
        return sol,False  # 返回修复后的解


# 新版 fleet-aware 修复实现：
# 保留类名不变以兼容 ALNS.repairOps，但候选插入统一改为显式枚举 fleet size。
from copy import deepcopy as _deepcopy
from ALNS.OpsRepair.FleetAwareInsertion import (
    add_single_order_route as _add_single_order_route,
    apply_insert_candidate as _apply_insert_candidate,
    enumerate_insert_candidates as _enumerate_insert_candidates,
)


class GreedyRepair(object):
    """贪婪修复算子。

    按待修复订单列表逐个处理，每次在该订单的所有可行 fleet-aware 插入候选中
    选择成本增量最小的位置。该算子偏向快速降低当前目标函数。
    """
    def __repr__(self):
        return 'ALNS repair op: GreedyRepair'

    @staticmethod
    def do_repair(sol, ins, unassign_orders):
        sol_backup = _deepcopy(sol)
        for order in list(unassign_orders):
            candidates = _enumerate_insert_candidates(
                sol=sol,
                ins=ins,
                orders=[order],
                max_p_samples=MAX_P_SAMPLES,
                max_d_samples=MAX_D_SAMPLES,
            )
            if candidates:
                # Greedy 的核心：只看当前订单的最低增量成本候选。
                best = min(candidates, key=lambda c: float(c["delta_cost"]))
                _apply_insert_candidate(sol, ins, best)
                if order in unassign_orders:
                    unassign_orders.remove(order)
                continue

            # 如果不能插入已有路径，则尝试新开单订单路径；仍失败则交给主循环按 reject 处理。
            if len(sol.routes) >= int(ins.para.droneMaxGroup):
                return sol_backup, True
            if not _add_single_order_route(sol, ins, order):
                return sol_backup, True
            if order in unassign_orders:
                unassign_orders.remove(order)

        return sol, False

