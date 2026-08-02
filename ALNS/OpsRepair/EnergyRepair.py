from copy import deepcopy
import numpy as np
from Ins.common import *
from Ins.Instance import Instance
from ALNS.BaseFiles.Solution import Solution
from ALNS.BaseFiles.Route import Route

MAX_P_SAMPLES = 8
MAX_D_SAMPLES = 8

# 计算路径的总能量消耗（取最终累计能量）
def calc_total_energy(route: Route):
    # 能量列表记录了每个顶点到达时的累计能量
    return route.energyList[-1]

# # 找到最小能量消耗的插入位置
# def find_min_energy_insert(sol: Solution,
#                            ins: Instance,
#                            orders):
#     best_route_id = None  # 最优路径的ID
#     best_order = None  # 最优订单
#     best_insert_id_p = None  # 最优插入点（取货点）
#     best_insert_id_d = None  # 最优插入点（送货点）
#     best_insert_energy = float('inf')  # 最小能量消耗
#     for order in orders:
#         order_p = ins.graph.orderDict[order].p.vertexID  # 订单取货点的顶点ID
#         order_d = ins.graph.orderDict[order].d.vertexID  # 订单送货点的顶点ID

#         for route_id, route in sol.routes.items():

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
#                             temp_route_d = route_state_pd
#                             old_energy = calc_total_energy(route)
#                             cur_energy = calc_total_energy(route=temp_route_d)  # 计算当前能量消耗
#                             delta_energy = cur_energy - old_energy
#                             if delta_energy < best_insert_energy :  # 更新最优插入点
#                                 best_insert_energy = delta_energy
#                                 best_order = order
#                                 best_route_id = route_id
#                                 best_insert_id_p = idx_p
#                                 best_insert_id_d = idx_d

#     return best_route_id, best_order, best_insert_id_p, best_insert_id_d
# 找到最小能量消耗的插入位置
def find_min_energy_insert(sol: Solution,
                           ins: Instance,
                           orders):
    best_route_id = None  # 最优路径的ID
    best_order = None  # 最优订单
    best_insert_id_p = None  # 最优插入点（取货点）
    best_insert_id_d = None  # 最优插入点（送货点）
    best_insert_energy = float('inf')  # 最小能量消耗
    for order in orders:
        order_p = ins.graph.orderDict[order].p.vertexID  # 订单取货点的顶点ID
        order_d = ins.graph.orderDict[order].d.vertexID  # 订单送货点的顶点ID

        for route_id, route in sol.routes.items():
            end_idx = len(route.routeList) - 1  # 末站索引
            idx_p_list = list(range(1, end_idx))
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
                        old_energy = calc_total_energy(route)
                        cur_energy = calc_total_energy(route=temp_route_d)  # 计算当前能量消耗
                        delta_energy = cur_energy - old_energy
                        if delta_energy < best_insert_energy :  # 更新最优插入点
                            best_insert_energy = delta_energy
                            best_order = order
                            best_route_id = route_id
                            best_insert_id_p = idx_p
                            best_insert_id_d = idx_d
                    work_list.pop(idx_d)  # 回溯

    return best_route_id, best_order, best_insert_id_p, best_insert_id_d
# 能量最小化修复算子
class EnergyRepair(object):
    def __repr__(self):
        return 'ALNS repair op: EnergyRepair'

    @staticmethod
    def do_repair(sol,
                  ins,
                  unassign_orders):
        sol_backup = deepcopy(sol)
        while unassign_orders:
            # 找到最优插入点
            best_route_id, best_order, best_insert_id_p, best_insert_id_d = find_min_energy_insert(sol=sol,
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

        return sol, False


# 新版 fleet-aware 修复实现：
# Energy 指标只用于候选排序，候选生成阶段已经尝试不同 fleet size 来处理能耗约束。
from copy import deepcopy as _deepcopy
from ALNS.OpsRepair.FleetAwareInsertion import (
    add_single_order_route as _add_single_order_route,
    apply_insert_candidate as _apply_insert_candidate,
    enumerate_insert_candidates as _enumerate_insert_candidates,
)


class EnergyRepair(object):
    """能耗优先修复算子。

    在所有可行插入候选中选择能耗增量最小的候选。
    成本只作为同能耗水平下的平局项，用来观察节能导向的路径重组效果。
    """
    def __repr__(self):
        return 'ALNS repair op: EnergyRepair'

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
                # 没有已有路径可插入时，尝试新开单订单路径。
                if len(sol.routes) >= int(ins.para.droneMaxGroup):
                    return sol_backup, True
                if not _add_single_order_route(sol, ins, order):
                    return sol_backup, True
                unassign_orders.remove(order)
                continue

            # 直接按能耗增量选择；成本只作为同能耗候选的打破平局项。
            best = min(candidates, key=lambda c: (float(c["energy_delta"]), float(c["delta_cost"])))
            _apply_insert_candidate(sol, ins, best)
            unassign_orders.remove(best["order"])

        return sol, False




