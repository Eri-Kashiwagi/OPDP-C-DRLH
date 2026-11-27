"""Savings construction of a feasible initial set of collective routes."""
import random
from operator import index

from ALNS.BaseFiles.Solution import *
from ALNS.BaseFiles.Route import *
import pandas as pd
import math
from collections import *
from Ins.common import *
from copy import deepcopy


class Saving(object):

    def __init__(self,
                 ins):

        self.ins = ins
        self.unassign = [i for i in range(1, self.ins.orderNum * 2)]
        self.disMatrix = None
        self.savings = None
        self.savings_routes = dict()
        self.ini_fleet_size = 0
        self.calc_ini_fleet_size()

    def calc_ini_fleet_size(self):

        demand_sum = sum([self.ins.graph.orderDict[order].p.demand for order in self.ins.orderList])
        self.ini_fleet_size = math.floor(demand_sum / self.ins.para.single_Q)

    def calc_route_fleet_size(self, order_list):
        demand_sum = sum([self.ins.graph.orderDict[order].p.demand for order in order_list])
        fleet_size = math.ceil(demand_sum / self.ins.para.single_Q) if demand_sum > 0 else 1
        return max(1, min(int(fleet_size), int(self.initial_fleet_limit())))

    def initial_fleet_limit(self):
        return int(getattr(self.ins.para, "initialSolutionL", 2))

    def route_load_lower_bound(self, route_list):
        cur_load = 0.0
        peak_load = 0.0
        for vertex_id in route_list[1:]:
            cur_load += float(self.ins.graph.vertexDict[vertex_id].demand)
            peak_load = max(peak_load, cur_load)
        fleet_size = math.ceil(peak_load / float(self.ins.para.single_Q)) if peak_load > 0 else 1
        return max(1, min(int(fleet_size), int(self.initial_fleet_limit())))

    def build_feasible_route(self, route_list, order_list=None, route_id=None):
        start_fleet = self.route_load_lower_bound(route_list)
        max_fleet = int(self.initial_fleet_limit())
        for fleet_size in range(start_fleet, max_fleet + 1):
            feasible, checked_route, _ = check_route_feasible1(
                ins=self.ins,
                route=route_list,
                fleet_size=fleet_size,
            )
            if feasible:
                if order_list is not None:
                    checked_route.orderList = list(order_list)
                if route_id is not None:
                    checked_route.routeID = route_id
                return checked_route
        return None

    def calc_2order_dis(self,
                        order1,
                        order2):

        earlier_order = order1 if (order1.p.readyTime < order2.p.readyTime) else order2
        later_order = order2 if (earlier_order == order1) else order1

        pickup_i, delivery_i = earlier_order.p, earlier_order.d
        pickup_j, delivery_j = later_order.p, later_order.d

        route = [0, pickup_i.vertexID, pickup_j.vertexID, delivery_i.vertexID, delivery_j.vertexID,
                 self.ins.vertexNum - 1]
        checked_route1 = self.build_feasible_route(route)
        cost1 = checked_route1.routeCost if checked_route1 is not None else float('inf')

        route = [0, pickup_i.vertexID, delivery_i.vertexID, pickup_j.vertexID, delivery_j.vertexID,
                 self.ins.vertexNum - 1]
        checked_route2 = self.build_feasible_route(route)
        cost2 = checked_route2.routeCost if checked_route2 is not None else float('inf')

        route = [0, pickup_i.vertexID, pickup_j.vertexID, delivery_j.vertexID, delivery_i.vertexID,
                 self.ins.vertexNum - 1]
        checked_route3 = self.build_feasible_route(route)
        cost3 = checked_route3.routeCost if checked_route3 is not None else float('inf')

        if min([cost1, cost2, cost3]) == cost1:
            cost = cost1
            route = checked_route1
        elif min([cost1, cost2, cost3]) == cost2:
            cost = cost2
            route = checked_route2
        else:
            cost = cost3
            route = checked_route3

        return cost, route

    def calc_dis_mat(self):
        mat_s = {i: [] for i in range(self.ins.orderNum)}

        for o1 in mat_s.keys():
            for o2 in mat_s.keys():

                if o1 == o2:
                    cur_dis, route = 0, []

                else:
                    cur_dis, route = self.calc_2order_dis(order1=self.ins.graph.orderDict[o1],
                                                          order2=self.ins.graph.orderDict[o2])
                    route = route if route else []

                mat_s[o1].append(cur_dis)
                self.savings_routes[o1, o2] = route

        idx_list = list(mat_s.keys())
        self.disMatrix = pd.DataFrame(mat_s)
        self.disMatrix.index = idx_list

    def calc_savings(self):

        savings = dict()
        for o1 in self.disMatrix.index:
            for o2 in self.disMatrix.columns:

                if int(o1) != int(o2):
                    o1_p, o1_d = self.ins.graph.orderDict[o1].p.vertexID, self.ins.graph.orderDict[o1].d.vertexID
                    o2_p, o2_d = self.ins.graph.orderDict[o2].p.vertexID, self.ins.graph.orderDict[o2].d.vertexID

                    a = max(int(o1), int(o2))
                    b = min(int(o1), int(o2))
                    key = '(' + str(a) + ',' + str(b) + ')'
                    savings[key] = ((self.ins.graph.arcDict[0, o1_p].distance + self.ins.graph.arcDict[
                        o1_p, o1_d].distance + self.ins.graph.arcDict[o1_d, self.ins.vertexNum - 1].distance) + (
                                            self.ins.graph.arcDict[0, o2_p].distance + self.ins.graph.arcDict[
                                        o2_p, o2_d].distance + self.ins.graph.arcDict[
                                                o2_d, self.ins.vertexNum - 1].distance) - self.disMatrix.iloc[
                                        o1, o2]) * self.ins.para.c_2

        self.savings = pd.DataFrame.from_dict(savings, orient='index')
        self.savings.rename(columns={0: 'saving'}, inplace=True)
        self.savings.sort_values(by=['saving'], ascending=False, inplace=True)

    def try_insert_order(self,
                         current_route,
                         new_order):
        new_pickup = self.ins.graph.orderDict[new_order].p.vertexID
        new_delivery = self.ins.graph.orderDict[new_order].d.vertexID
        new_route = deepcopy(current_route)

        for pickup_idx in range(1, len(new_route.routeList)):
            for delivery_idx in range(pickup_idx + 1, len(new_route.routeList) + 1):
                temp_route = new_route.routeList.copy()
                temp_route.insert(pickup_idx, new_pickup)
                temp_route.insert(delivery_idx, new_delivery)

                order_list = list(current_route.orderList) + [new_order]

                checked_route = self.build_feasible_route(
                    route_list=temp_route,
                    order_list=order_list,
                    route_id=getattr(current_route, "routeID", None),
                )
                if checked_route is not None:
                    return True, checked_route

        return False, current_route

    def construct_routes(self):
        saving_sol = Solution()
        arranged_orders = set()
        in_sol_orders = set()
        active_routes = {}

        for key, row in self.savings.iterrows():
            o1, o2 = map(int, key.strip('()').split(','))

            if o1 in arranged_orders and o2 in arranged_orders:
                continue

            cur_route = self.savings_routes[(o1, o2)]
            if not cur_route:
                continue

            if (o1 not in arranged_orders) and (o2 not in arranged_orders):
                new_route = deepcopy(cur_route)
                arranged_orders.update([o1, o2])
                in_sol_orders.update([o1, o2])
                active_routes[o1] = new_route
                active_routes[o2] = new_route

            elif o1 in arranged_orders or o2 in arranged_orders:
                arranged_order = o1 if o1 in arranged_orders else o2
                unarranged_order = o2 if o1 in arranged_orders else o1

                current_route = active_routes[arranged_order]
                feasible, updated_route = self.try_insert_order(current_route=current_route,
                                                                new_order=unarranged_order)

                if feasible:
                    arranged_orders.add(unarranged_order)

                    active_routes[unarranged_order] = updated_route

                else:

                    saving_sol.add_route_into_sol(route_id=1,
                                                  route=current_route)

                    cur_not_in_sol_orders = [i for i in range(self.ins.orderNum) if i not in in_sol_orders]
                    for o in cur_not_in_sol_orders:
                        new_route = self.savings_routes[(unarranged_order, o)]
                        if new_route:
                            arranged_orders.update([unarranged_order, o])
                            active_routes[unarranged_order] = new_route
                            break

                        else:
                            continue

        return saving_sol

    @staticmethod
    def is_in_route(link,
                    routes):

        node_sel = list()
        i_route = [-1, -1]
        count_in = 0

        for route in routes:
            for node in link:
                try:
                    route.index(node)
                    i_route[count_in] = routes.index(route)
                    node_sel.append(node)
                    count_in += 1
                except:
                    pass

        if i_route[0] == i_route[1]:
            overlap = 1
        else:
            overlap = 0

        return node_sel, count_in, i_route, overlap

    def construct_routes_new(self,
                             gen_routes=None,
                             arranged_orders=None):
        routes = gen_routes if gen_routes else list()
        saving_sol = Solution()
        if arranged_orders:
            arranged_orders = arranged_orders
        else:
            arranged_orders = set()
        cur_route_id = len(routes) + random.randint(1, 1000)

        for key, row in self.savings.iterrows():
            o1, o2 = map(int, key.strip('()').split(','))

            if o1 in arranged_orders and o2 in arranged_orders:
                continue

            cur_route = self.savings_routes[(o1, o2)]
            if not cur_route:
                continue

            if (o1 not in arranged_orders) and (o2 not in arranged_orders):
                new_route = deepcopy(cur_route)
                new_route.routeID = cur_route_id
                new_route.orderList += [o1, o2]
                arranged_orders.update([o1, o2])
                routes += [[[o1, o2], new_route]]
                cur_route_id += 1

            elif o1 in arranged_orders or o2 in arranged_orders:
                arranged_order = o1 if o1 in arranged_orders else o2
                unarranged_order = o2 if o1 in arranged_orders else o1
                current_route = []
                current_orders_idx = None

                for r in routes:
                    if arranged_order in r[0]:
                        current_orders_idx = routes.index(r)
                        current_route = r[1]

                feasible, updated_route = self.try_insert_order(current_route=current_route,
                                                                new_order=unarranged_order)

                if feasible:
                    arranged_orders.add(unarranged_order)
                    routes[current_orders_idx][0].append(unarranged_order)
                    routes[current_orders_idx][1] = updated_route

                    cur_order_list = updated_route.orderList.copy()
                    cur_route_list = updated_route.routeList.copy()

                    updated_route.initial_info()
                    updated_route.input_and_calc_info_by_route(ins=self.ins,
                                                               fleet_size=updated_route.fleetSize,
                                                               route_list=cur_route_list,
                                                               order_list=cur_order_list)

        while len(arranged_orders) != self.ins.orderNum:
            for order_id in self.ins.orderList:
                if order_id not in arranged_orders:
                    order = self.ins.graph.orderDict[order_id]
                    route_list = [0, order.p.vertexID, order.d.vertexID, self.ins.vertexNum - 1]
                    new_route = self.build_feasible_route(
                        route_list=route_list,
                        order_list=[order_id],
                        route_id=cur_route_id,
                    )
                    if new_route is None:
                        raise RuntimeError(f"initial solution failed: single order route infeasible, order={order_id}")
                    cur_route_id += 1

                    routes += [[[order_id], new_route]]
                    arranged_orders.add(order_id)

        for route in routes:
            saving_sol.add_route_into_sol(route_id=route[1].routeID,
                                          route=route[1])

        for route in saving_sol.routes.values():

            checked_route = self.build_feasible_route(
                route_list=route.routeList,
                order_list=route.orderList,
                route_id=route.routeID,
            )
            if checked_route is None:
                raise RuntimeError(f"initial solution failed: route infeasible, route_id={route.routeID}")
            saving_sol.routes[route.routeID] = checked_route

        saving_sol.totalCost = sum(route.routeCost for route in saving_sol.routes.values())
        return saving_sol

    def run(self,
            gen_routes=None,
            arranged_orders=None
            ):

        self.calc_dis_mat()
        self.calc_savings()

        return self.construct_routes_new(gen_routes=gen_routes,
                                         arranged_orders=arranged_orders)
