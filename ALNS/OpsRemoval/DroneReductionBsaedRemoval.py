# -*- coding: utf-8 -*-
# @Time     : 2025-03-03-10:49
from ALNS.OpsRemoval.DoRemoval import *
from ALNS.BaseFiles.Solution import Solution
from Ins.common import *
from Ins.Instance import Instance
from ALNS.BaseFiles.Route import Route
from ALNS.BaseFiles.FleetCompression import compress_route_fleet

def calc_drone_reduction(sol,
                         ins):
    """估计移除每个订单后可减少的 fleet size。

    对每个订单做一次假想移除，并在剩余路线固定顺序下压缩 fleet。
    返回值越大，说明该订单越可能卡住当前路径的编队规模。
    """
    cur_orders = list()
    for route in sol.routes:
        cur_orders += sol.routes[route].orderList
    all_order_drone_reduction = {order: [0, None] for order in cur_orders}  # [fleet num, route]

    for route_id, route in sol.routes.items():

        drone_num_before = route.fleetSize

        for order in route.orderList:
            all_order_drone_reduction[order][1] = route_id

            new_route = Route()

            order_p = ins.graph.orderDict[order].p.vertexID
            order_d = ins.graph.orderDict[order].d.vertexID

            # removal
            cur_route_list = deepcopy(route.routeList)
            cur_order_list = deepcopy(route.orderList)

            cur_order_list.remove(order)
            cur_route_list.remove(order_p)
            cur_route_list.remove(order_d)

            if len(cur_route_list) == 2:
                all_order_drone_reduction[order][0] = int(drone_num_before)
                continue

            # 移除订单后直接重建路线并压缩 fleet，避免用总需求粗判 PDP 的同时载重。
            new_route.routeID = route.routeID
            new_route.input_and_calc_info_by_route(ins=ins,
                                                   fleet_size=route.fleetSize,
                                                   route_list=cur_route_list,
                                                   order_list=cur_order_list)
            new_route, _ = compress_route_fleet(new_route, ins)
            all_order_drone_reduction[order][0] = max(0, int(drone_num_before) - int(new_route.fleetSize))

    return all_order_drone_reduction


def calc_fleet_reduction(sol: Solution,
                         ins: Instance,
                         route_id: int,
                         reduction_fleet: int):
    route = sol.routes.get(route_id)   
    if route is None or reduction_fleet <= 0:
        return sol           
    route = sol.routes[route_id]
    sol.remove_route(route_id=route_id)

    route_list = deepcopy(route.routeList)
    order_list = deepcopy(route.orderList)
    fleet_size = route.fleetSize - reduction_fleet

    route.initial_info()
    route.input_and_calc_info_by_route(ins=ins,
                                       fleet_size=fleet_size,
                                       route_list=route_list,
                                       order_list=order_list)
    route, _ = compress_route_fleet(route, ins)

    sol.add_route_into_sol(route_id=route_id,
                           route=route)

    return sol


class DroneReductionBasedRemoval(object):
    """编队规模下降导向的破坏算子。

    优先移除那些能让路径压缩更多 fleet 的订单。虽然当前独立 fleet neighborhood 已关闭，
    该破坏算子仍可用于释放被编队上限/固定成本绑定的路径结构。
    """

    def __repr__(self):
        return 'ALNS removal op: DroneReductionBasedRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):
        sol_copy = sol.sol_copy()
        # route_fleet_reduction_info = {route_id: 0 for route_id in list(sol_copy.routes.keys())}  # max reduction num

        all_order_drone_reduction = calc_drone_reduction(sol=sol_copy,
                                                         ins=ins)

        # 按可减少的 fleet 数量从大到小排序。
        sorted_order_drone_reduction = sorted(all_order_drone_reduction.items(), key=lambda item: item[1][0],
                                              reverse=True)
        # print(f'check start sorted_order_drone_reduction.... {sorted_order_drone_reduction}')

        if not sorted_order_drone_reduction:
            return sol_copy, []

        # add worst order first time
        removal_orders = [sorted_order_drone_reduction[0][0]]

        # if sorted_order_drone_reduction[1][0] > route_fleet_reduction_info[sorted_order_drone_reduction[1][1]]:
        #     route_fleet_reduction_info[sorted_order_drone_reduction[1][1]] = sorted_order_drone_reduction[1][0]
        # do removal first time
        removal_sol = order_removal(ins=ins,
                                    sol=sol_copy,
                                    removal_orders=[sorted_order_drone_reduction[0][0]])
        while len(removal_orders) < removal_num:
            # 每次移除后重新估计 fleet reduction，因为路径结构和可压缩空间已经变化。
            all_order_drone_reduction = calc_drone_reduction(sol=removal_sol,
                                                             ins=ins)

            sorted_order_drone_reduction = sorted(all_order_drone_reduction.items(), key=lambda item: item[1][0],
                                                  reverse=True)
            # print(f'check sorted_order_drone_reduction.... {sorted_order_drone_reduction}')

            if not sorted_order_drone_reduction:
                break
            removal_orders.append(sorted_order_drone_reduction[0][0])
            removal_sol = order_removal(ins=ins,
                                        sol=removal_sol,
                                        removal_orders=[sorted_order_drone_reduction[0][0]])

        return removal_sol, removal_orders
