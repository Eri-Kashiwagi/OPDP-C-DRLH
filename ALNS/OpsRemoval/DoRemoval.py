"""Remove both endpoints of each selected request and update route feasibility."""
from copy import deepcopy
from ALNS.BaseFiles.FleetCompression import compress_route_fleet


def order_removal(ins,
                  sol,
                  removal_orders):

    removal_route_keys = list()

    removal_sol = deepcopy(sol)

    for order in removal_orders:

        order_in_route = list(removal_sol.route_cont_orders.get_value(order))[0]
        removal_route_keys.append(order_in_route)

        removal_sol.routes[order_in_route].orderList.remove(order)

        removal_sol.routes[order_in_route].routeList.remove(ins.graph.orderDict[order].p.vertexID)
        removal_sol.routes[order_in_route].routeList.remove(ins.graph.orderDict[order].d.vertexID)

        removal_sol.route_cont_orders.remove_key(order)

    for route_key in set(removal_route_keys):

        removal_sol.totalCost -= removal_sol.routes[route_key].routeCost
        cur_route_list = removal_sol.routes[route_key].routeList
        cur_order_list = removal_sol.routes[route_key].orderList

        if len(cur_route_list) == 2:
            removal_sol.routes.pop(route_key)

        else:

            removal_sol.routes[route_key].initial_info()
            removal_sol.routes[route_key].input_and_calc_info_by_route(ins=ins,
                                                                       fleet_size=removal_sol.routes[
                                                                           route_key].fleetSize,
                                                                       route_list=cur_route_list,
                                                                       order_list=cur_order_list)
            removal_sol.routes[route_key], _ = compress_route_fleet(removal_sol.routes[route_key], ins)
            removal_sol.totalCost += removal_sol.routes[route_key].routeCost

    return removal_sol
