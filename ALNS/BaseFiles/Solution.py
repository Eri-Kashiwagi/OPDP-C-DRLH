# -*- coding: utf-8 -*-
# @Time     : 2025-01-08-22:44
from Ins.common import *
from copy import deepcopy


class Solution(object):

    def __init__(self):

        self.totalCost = 0                 # 解的总成本
        self.routes = dict()                # 路径字典，key为路径ID，value为Route对象
        self.route_cont_orders = BidirectionalDict()  # 路径-订单双向映射

    def __repr__(self):
        # 返回解的字符串表示，包括总成本和所有路径
        return f'Total Cost = {self.totalCost}, \n {self.routes}'

    # 重新计算解的总成本
    def calc_sol_cost(self):
        # init
        self.totalCost = 0

        for route in self.routes.values():
            self.totalCost += route.routeCost

    # 向解中添加一条路径，并更新总成本和订单映射
    def add_route_into_sol(self,
                           route_id,
                           route):

        route.routeID = route_id
        self.routes[route_id] = route
        self.totalCost += route.routeCost
        if route.orderList  == None:
            return
        for order in route.orderList:
            self.route_cont_orders.add(order, route_id)

    # 深拷贝当前解对象
    def sol_copy(self):

        copy_sol = Solution()
        copy_sol.totalCost = deepcopy(self.totalCost)
        copy_sol.routes = deepcopy(self.routes)
        copy_sol.route_cont_orders = deepcopy(self.route_cont_orders)

        return copy_sol

    # 移除指定路径，并更新订单映射和总成本
    def remove_route(self,
                     route_id):

        removal_route = self.routes.pop(route_id)

        for order in removal_route.orderList:
            self.route_cont_orders.remove_key(order)

        self.totalCost -= removal_route.routeCost
        # print()
