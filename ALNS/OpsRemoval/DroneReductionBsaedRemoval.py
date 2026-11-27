"""Paired-request destruction operator."""
from ALNS.OpsRemoval.DoRemoval import *
from ALNS.BaseFiles.Solution import Solution
from Ins.common import *
from Ins.Instance import Instance
from ALNS.BaseFiles.Route import Route
from ALNS.BaseFiles.FleetCompression import compress_route_fleet

def calc_drone_reduction(sol,
                         ins):
    cur_orders = list()
    for route in sol.routes:
        cur_orders += sol.routes[route].orderList
    all_order_drone_reduction = {order: [0, None] for order in cur_orders}

    for route_id, route in sol.routes.items():

        drone_num_before = route.fleetSize

        for order in route.orderList:
            all_order_drone_reduction[order][1] = route_id

            new_route = Route()

            order_p = ins.graph.orderDict[order].p.vertexID
            order_d = ins.graph.orderDict[order].d.vertexID

            cur_route_list = deepcopy(route.routeList)
            cur_order_list = deepcopy(route.orderList)

            cur_order_list.remove(order)
            cur_route_list.remove(order_p)
            cur_route_list.remove(order_d)

            if len(cur_route_list) == 2:
                all_order_drone_reduction[order][0] = int(drone_num_before)
                continue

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

    def __repr__(self):
        return 'ALNS removal op: DroneReductionBasedRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):
        sol_copy = sol.sol_copy()

        all_order_drone_reduction = calc_drone_reduction(sol=sol_copy,
                                                         ins=ins)

        sorted_order_drone_reduction = sorted(all_order_drone_reduction.items(), key=lambda item: item[1][0],
                                              reverse=True)

        if not sorted_order_drone_reduction:
            return sol_copy, []

        removal_orders = [sorted_order_drone_reduction[0][0]]

        removal_sol = order_removal(ins=ins,
                                    sol=sol_copy,
                                    removal_orders=[sorted_order_drone_reduction[0][0]])
        while len(removal_orders) < removal_num:

            all_order_drone_reduction = calc_drone_reduction(sol=removal_sol,
                                                             ins=ins)

            sorted_order_drone_reduction = sorted(all_order_drone_reduction.items(), key=lambda item: item[1][0],
                                                  reverse=True)

            if not sorted_order_drone_reduction:
                break
            removal_orders.append(sorted_order_drone_reduction[0][0])
            removal_sol = order_removal(ins=ins,
                                        sol=removal_sol,
                                        removal_orders=[sorted_order_drone_reduction[0][0]])

        return removal_sol, removal_orders
