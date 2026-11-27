"""Paired-request destruction operator."""
import random
from ALNS.OpsRemoval.DoRemoval import *
from copy import deepcopy


class RandomRouteRemoval(object):

    def __repr__(self):
        return 'ALNS removal op: RandomRouteRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):

        removal_route_id = random.choice(list(sol.routes.keys()))
        removal_orders = deepcopy(sol.routes[removal_route_id].orderList)

        removal_sol = order_removal(ins=ins,
                                    sol=sol,
                                    removal_orders=removal_orders)

        return removal_sol, removal_orders
