# -*- coding: utf-8 -*-
# @Time     : 2025-02-07-17:18
from copy import deepcopy

import numpy as np

from ALNS.BaseFiles.Route import Route
from ALNS.OpsRepair.GreedyRepair import GreedyRepair


class ShortestRemovalAndGreedyInsert(object):

    def __repr__(self):
        return 'ALNS Fleet op: Shortest Removal and Greedy Insert'

    @staticmethod
    def do_removal_and_insert(sol,
                              ins,
                              removal_num=None):
        print('****************** Fleet destroy and repair ******************')
        max_fleet_size = int(ins.para.numberEachGroup)
        min_len_route_id = None
        min_len = float('inf')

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

        for route_id, route in sol.routes.items():
            if len(route.routeList) < min_len:
                min_len = len(route.routeList)
                min_len_route_id = route_id
            elif len(route.routeList) == min_len:
                if route.routeCost < sol.routes[min_len_route_id].routeCost:
                    min_len_route_id = route_id

        removal_route = deepcopy(sol.routes[min_len_route_id])
        free_fleet_num = int(removal_route.fleetSize)
        removal_orders = removal_route.orderList

        sol.remove_route(route_id=min_len_route_id)

        greedy_repair = GreedyRepair()
        for _ in range(free_fleet_num):
            candidate_route_ids = [
                route_id
                for route_id, route in sol.routes.items()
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

        repaired_sol, flag = greedy_repair.do_repair(
            sol=sol,
            ins=ins,
            unassign_orders=removal_orders,
        )
        return repaired_sol, flag
