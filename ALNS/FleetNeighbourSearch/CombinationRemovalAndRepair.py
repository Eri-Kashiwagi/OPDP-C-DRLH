# -*- coding: utf-8 -*-
# @Time     : 2025-03-19-12:07
from copy import deepcopy

import numpy as np

from ALNS.BaseFiles.Route import Route
from ALNS.OpsRepair.GreedyRepair import GreedyRepair
from Ins.Instance import Instance
from Ins.common import *


def calc_load_capacity_rate(route: Route,
                            ins: Instance):
    total_load = sum_demand(route=route, ins=ins)
    cur_cap = route.fleetSize * ins.para.single_Q
    return total_load / cur_cap


class CombinationRepair(object):

    def __repr__(self):
        return 'ALNS Fleet op: Combination Removal and Regret Insert'

    @staticmethod
    def do_removal_and_insert(sol,
                              ins: Instance,
                              removal_num=None):
        print('****************** Fleet destroy and repair ******************')
        max_fleet_size = int(ins.para.numberEachGroup)
        load_cap_rates = {route_id: 1 for route_id in sol.routes}

        if len(sol.routes) == 1:
            only_route = list(sol.routes.values())[0]
            if int(only_route.fleetSize) >= max_fleet_size:
                return sol, False

            new_route = Route()
            new_route.input_and_calc_info_by_route(
                ins=ins,
                fleet_size=int(only_route.fleetSize) + 1,
                route_list=deepcopy(only_route.routeList),
                order_list=deepcopy(only_route.orderList),
            )

            sol.routes = dict()
            sol.add_route_into_sol(route_id=0, route=new_route)
            return sol, False

        for route_id in sol.routes:
            load_cap_rates[route_id] = calc_load_capacity_rate(
                route=sol.routes[route_id],
                ins=ins,
            )

        load_cap_rates_sorted = sorted(
            load_cap_rates.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        selected_routes = [load_cap_rates_sorted[0][0]]
        greedy_repair = GreedyRepair()

        for route_id in selected_routes:
            removal_route = deepcopy(sol.routes[route_id])
            free_fleet_num = int(removal_route.fleetSize)
            removal_orders = removal_route.orderList

            sol.remove_route(route_id=route_id)

            for _ in range(free_fleet_num):
                candidate_route_ids = [
                    candidate_id
                    for candidate_id, route in sol.routes.items()
                    if int(route.fleetSize) < max_fleet_size
                ]
                if not candidate_route_ids:
                    return sol, True

                select_route_id = int(np.random.choice(candidate_route_ids))
                sol.routes[select_route_id].fleetSize += 1

                sol.totalCost -= sol.routes[select_route_id].routeCost
                cur_route = deepcopy(sol.routes[select_route_id])
                sol.routes[select_route_id].initial_info()
                sol.routes[select_route_id].input_and_calc_info_by_route(
                    ins=ins,
                    fleet_size=cur_route.fleetSize,
                    route_list=cur_route.routeList,
                    order_list=cur_route.orderList,
                )
                sol.totalCost += sol.routes[select_route_id].routeCost

            new_sol, flag = greedy_repair.do_repair(
                sol=sol,
                ins=ins,
                unassign_orders=removal_orders,
            )

        return new_sol, flag
