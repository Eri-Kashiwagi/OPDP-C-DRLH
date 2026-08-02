# -*- coding: utf-8 -*-
# @Time     : 2025-01-10-16:38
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
    """
    只考虑两种路径：
    1. 不穿插按照 order 规划路径.
    2. 路径构成为 [P then D]
    """

    def __init__(self,
                 ins):
        # 初始化 Saving 类，接收一个问题实例 ins
        self.ins = ins
        self.unassign = [i for i in range(1, self.ins.orderNum * 2)]  # 未分配的订单
        self.disMatrix = None  # 距离矩阵
        self.savings = None  # 节约值
        self.savings_routes = dict()  # 节约路径
        self.ini_fleet_size = 0  # 初始车队大小
        self.calc_ini_fleet_size()  # 计算初始车队大小

    def calc_ini_fleet_size(self):
        """
        在新的PDP benchmark 中单个的 capacity 可以覆盖每个顾客的 demand
        通过总的 demand / singleQ 来确定初始的 fleet size
        """
        # demand_max = -float('inf')
        # for pickup in range(1, self.ins.orderNum + 1):
        #     if self.ins.graph.vertexDict[pickup].demand > demand_max:
        #         demand_max = self.ins.graph.vertexDict[pickup].demand
        #
        # self.ini_fleet_size = math.ceil(demand_max / self.ins.para.single_Q)

        demand_sum = sum([self.ins.graph.orderDict[order].p.demand for order in self.ins.orderList])
        self.ini_fleet_size = math.floor(demand_sum / self.ins.para.single_Q)  # 计算初始车队大小

    def calc_route_fleet_size(self, order_list):
        demand_sum = sum([self.ins.graph.orderDict[order].p.demand for order in order_list])
        fleet_size = math.ceil(demand_sum / self.ins.para.single_Q) if demand_sum > 0 else 1
        return max(1, min(int(fleet_size), int(self.initial_fleet_limit())))

    def initial_fleet_limit(self):
        """初始解固定使用的 fleet 上限，默认 L=2。"""
        return int(getattr(self.ins.para, "initialSolutionL", 2))

    def route_load_lower_bound(self, route_list):
        """
        根据给定访问序列计算 fleet size 的载重下界。

        PDP 路径的容量约束取决于沿途最大同时载重，不应直接用订单需求总和。
        这里只给枚举起点；最终仍由 check_route_feasible1 同时检查时间窗、载重和能耗。
        """
        cur_load = 0.0
        peak_load = 0.0
        for vertex_id in route_list[1:]:
            cur_load += float(self.ins.graph.vertexDict[vertex_id].demand)
            peak_load = max(peak_load, cur_load)
        fleet_size = math.ceil(peak_load / float(self.ins.para.single_Q)) if peak_load > 0 else 1
        return max(1, min(int(fleet_size), int(self.initial_fleet_limit())))

    def build_feasible_route(self, route_list, order_list=None, route_id=None):
        """
        初始解专用的 fleet-aware 路径构造。

        给定 routeList 后，从载重必要下界一直枚举到固定 initialSolutionL，返回第一个完整可行的 Route。
        这样初始解与修复算子采用同一逻辑：fleet size 不是一次性公式估出来的，
        而是经过时间窗、载重、能耗和初始解参考 L 共同验证。
        """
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
        """
        计算两个订单之间的距离，并返回最优路径和对应的成本
        """

        earlier_order = order1 if (order1.p.readyTime < order2.p.readyTime) else order2
        later_order = order2 if (earlier_order == order1) else order1

        pickup_i, delivery_i = earlier_order.p, earlier_order.d
        pickup_j, delivery_j = later_order.p, later_order.d

        # situation 1
        # P1 P2 D1 D2
        route = [0, pickup_i.vertexID, pickup_j.vertexID, delivery_i.vertexID, delivery_j.vertexID,
                 self.ins.vertexNum - 1]
        checked_route1 = self.build_feasible_route(route)
        cost1 = checked_route1.routeCost if checked_route1 is not None else float('inf')

        # situation 2
        # P1 D1 P2 D2
        route = [0, pickup_i.vertexID, delivery_i.vertexID, pickup_j.vertexID, delivery_j.vertexID,
                 self.ins.vertexNum - 1]
        checked_route2 = self.build_feasible_route(route)
        cost2 = checked_route2.routeCost if checked_route2 is not None else float('inf')

        # situation 3
        # P1 P2 D2 D1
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
        """
        根据订单的取送货来计算距离矩阵
        :return:
        """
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
        """
        s_{o1,o2} = (c_{0,o1_p} + c_{o1_p,o1_d} + c_{o1_d,0}) + (c_{0,o2_p} + c_{o2_p,o2_d} + c_{o2_d,0}) -
                    (c_{0,o1_p} + c_{o1_p,o2_p} + c_{o2_p,o1_d} + c_{o1_d,o2_d}, c_{o2_d,0})
        """
        # calculate savings for each link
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

        # put savings in a pandas dataframe, and sort by descending
        self.savings = pd.DataFrame.from_dict(savings, orient='index')
        self.savings.rename(columns={0: 'saving'}, inplace=True)
        self.savings.sort_values(by=['saving'], ascending=False, inplace=True)

    def try_insert_order(self,
                         current_route,
                         new_order):
        """
        尝试将新订单插入到当前路径中
        """
        new_pickup = self.ins.graph.orderDict[new_order].p.vertexID
        new_delivery = self.ins.graph.orderDict[new_order].d.vertexID
        new_route = deepcopy(current_route)

        # 遍历所有可能的插入点
        for pickup_idx in range(1, len(new_route.routeList)):
            for delivery_idx in range(pickup_idx + 1, len(new_route.routeList) + 1):
                temp_route = new_route.routeList.copy()
                temp_route.insert(pickup_idx, new_pickup)
                temp_route.insert(delivery_idx, new_delivery)

                order_list = list(current_route.orderList) + [new_order]
                # 与修复算子保持一致：同一个插入序列下枚举 fleet，直到完整可行。
                checked_route = self.build_feasible_route(
                    route_list=temp_route,
                    order_list=order_list,
                    route_id=getattr(current_route, "routeID", None),
                )
                if checked_route is not None:
                    return True, checked_route

        return False, current_route

    def construct_routes(self):
        """
        构造路径，值判断两种情况：
        situation 1: PPP DDD
        situation 2: saving routes + new PD
        :return:
        """
        saving_sol = Solution()
        arranged_orders = set()
        in_sol_orders = set()
        active_routes = {}  # 当前活跃路径，key 为订单编号，value 为对应的路径对象

        for key, row in self.savings.iterrows():
            o1, o2 = map(int, key.strip('()').split(','))

            # 跳过已安排的订单对
            if o1 in arranged_orders and o2 in arranged_orders:
                continue

            # 获取当前 savings 对应的路径
            cur_route = self.savings_routes[(o1, o2)]
            if not cur_route:
                continue

            # 如果两个订单均未安排
            if (o1 not in arranged_orders) and (o2 not in arranged_orders):
                new_route = deepcopy(cur_route)
                arranged_orders.update([o1, o2])
                in_sol_orders.update([o1, o2])
                active_routes[o1] = new_route
                active_routes[o2] = new_route

            # 如果只有一个订单已安排
            elif o1 in arranged_orders or o2 in arranged_orders:
                arranged_order = o1 if o1 in arranged_orders else o2
                unarranged_order = o2 if o1 in arranged_orders else o1

                # 尝试将未安排订单插入到已安排订单的路径中
                current_route = active_routes[arranged_order]
                feasible, updated_route = self.try_insert_order(current_route=current_route,
                                                                new_order=unarranged_order)

                if feasible:
                    arranged_orders.add(unarranged_order)
                    # in_sol_orders.add(unarranged_order)
                    active_routes[unarranged_order] = updated_route

                else:
                    # 如果无法插入，则保存当前路径，重置新路径
                    saving_sol.add_route_into_sol(route_id=1,
                                                  route=current_route)

                    # 创建新路径
                    cur_not_in_sol_orders = [i for i in range(self.ins.orderNum) if i not in in_sol_orders]
                    for o in cur_not_in_sol_orders:
                        new_route = self.savings_routes[(unarranged_order, o)]
                        if new_route:
                            arranged_orders.update([unarranged_order, o])
                            active_routes[unarranged_order] = new_route
                            break

                        else:
                            continue
                    # new_route = deepcopy(cur_route)
                    # arranged_orders.add(unarranged_order)
                    # active_routes[unarranged_order] = new_route

        # 将剩余的路径加入最终解
        # for route in set(active_routes.values()):
        #     saving_sol.add_route_into_sol(route)

        return saving_sol

    @staticmethod
    def is_in_route(link,
                    routes):
        """
        检查节点是否在路径中
        """
        # assume nodes are not in any route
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
        """
        构造新的路径，支持生成路径和已安排订单
        """
        routes = gen_routes if gen_routes else list()  # [[[order_ie], [route]]]
        saving_sol = Solution()
        if arranged_orders:
            arranged_orders = arranged_orders
        else:
            arranged_orders = set()
        cur_route_id = len(routes) + random.randint(1, 1000)

        for key, row in self.savings.iterrows():
            o1, o2 = map(int, key.strip('()').split(','))

            # 跳过已安排的订单对
            if o1 in arranged_orders and o2 in arranged_orders:
                continue

            # 获取当前 savings 对应的路径
            cur_route = self.savings_routes[(o1, o2)]
            if not cur_route:
                continue

            # 如果两个订单均未安排
            if (o1 not in arranged_orders) and (o2 not in arranged_orders):
                new_route = deepcopy(cur_route)
                new_route.routeID = cur_route_id
                new_route.orderList += [o1, o2]
                arranged_orders.update([o1, o2])
                routes += [[[o1, o2], new_route]]
                cur_route_id += 1

            # 如果只有一个订单已安排
            elif o1 in arranged_orders or o2 in arranged_orders:
                arranged_order = o1 if o1 in arranged_orders else o2
                unarranged_order = o2 if o1 in arranged_orders else o1
                current_route = []
                current_orders_idx = None

                for r in routes:
                    if arranged_order in r[0]:
                        current_orders_idx = routes.index(r)
                        current_route = r[1]

                # 尝试将未安排订单插入到已安排订单的路径中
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
        # 自动调整每条路径的无人机数量，直到刚好满足约束
        for route in saving_sol.routes.values():
            # 最终再做一次 fleet-aware 重建，保证每条初始路径都是最小可行 fleet。
            checked_route = self.build_feasible_route(
                route_list=route.routeList,
                order_list=route.orderList,
                route_id=route.routeID,
            )
            if checked_route is None:
                raise RuntimeError(f"initial solution failed: route infeasible, route_id={route.routeID}")
            saving_sol.routes[route.routeID] = checked_route

        # 更新总成本
        saving_sol.totalCost = sum(route.routeCost for route in saving_sol.routes.values())
        return saving_sol

    def run(self,
            gen_routes=None,
            arranged_orders=None
            ):
        """
        运行节约算法，生成路径
        """

        self.calc_dis_mat()  # 计算距离矩阵
        self.calc_savings()  # 计算节约值

        return self.construct_routes_new(gen_routes=gen_routes,
                                         arranged_orders=arranged_orders)
