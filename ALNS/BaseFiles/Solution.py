"""Collection of routes and their total deployment and transportation cost."""
from Ins.common import *
from copy import deepcopy


class Solution(object):

    def __init__(self):

        self.totalCost = 0
        self.routes = dict()
        self.route_cont_orders = BidirectionalDict()

    def __repr__(self):

        return f'Total Cost = {self.totalCost}, \n {self.routes}'

    def calc_sol_cost(self):

        self.totalCost = 0

        for route in self.routes.values():
            self.totalCost += route.routeCost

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

    def sol_copy(self):

        copy_sol = Solution()
        copy_sol.totalCost = deepcopy(self.totalCost)
        copy_sol.routes = deepcopy(self.routes)
        copy_sol.route_cont_orders = deepcopy(self.route_cont_orders)

        return copy_sol

    def remove_route(self,
                     route_id):

        removal_route = self.routes.pop(route_id)

        for order in removal_route.orderList:
            self.route_cont_orders.remove_key(order)

        self.totalCost -= removal_route.routeCost
