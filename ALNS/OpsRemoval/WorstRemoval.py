"""Paired-request destruction operator."""
from ALNS.OpsRemoval.DoRemoval import *
from ALNS.BaseFiles.Route import *
from ALNS.BaseFiles.FleetCompression import compress_route_fleet


def calc_worst(sol,
               ins):
    all_order_cost = dict()

    for route_id, route in sol.routes.items():

        cost_before_removal = route.routeCost

        for order in route.orderList:
            new_route = Route()

            order_p = ins.graph.orderDict[order].p.vertexID
            order_d = ins.graph.orderDict[order].d.vertexID

            cur_route_list = deepcopy(route.routeList)
            cur_order_list = deepcopy(route.orderList)

            cur_order_list.remove(order)
            cur_route_list.remove(order_p)
            cur_route_list.remove(order_d)

            if len(cur_route_list) == 2:
                cost_after_removal = 0.0
            else:

                new_route.routeID = route.routeID
                new_route.input_and_calc_info_by_route(ins=ins,
                                                       fleet_size=route.fleetSize,
                                                       route_list=cur_route_list,
                                                       order_list=cur_order_list
                                                       )
                new_route, _ = compress_route_fleet(new_route, ins)
                cost_after_removal = float(new_route.routeCost)

            all_order_cost[order] = float(cost_before_removal) - cost_after_removal

    return all_order_cost


class WorstRemoval(object):

    def __repr__(self):
        return 'ALNS removal op: WorstRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):
        all_order_cost = calc_worst(sol=sol,
                                    ins=ins)

        sorted_all_order_cost = sorted(all_order_cost.items(), key=lambda item: item[1], reverse=True)

        removal_orders = [sorted_all_order_cost[0][0]]

        removal_sol = order_removal(ins=ins,
                                    sol=sol,
                                    removal_orders=[sorted_all_order_cost[0][0]])

        while len(removal_orders) < removal_num:

            all_order_cost = calc_worst(sol=removal_sol,
                                        ins=ins)
            sorted_all_order_cost = sorted(all_order_cost.items(), key=lambda item: item[1], reverse=True)

            removal_orders.append(sorted_all_order_cost[0][0])
            removal_sol = order_removal(ins=ins,
                                        sol=removal_sol,
                                        removal_orders=[sorted_all_order_cost[0][0]])

        return removal_sol, removal_orders
