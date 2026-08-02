# -*- coding: utf-8 -*-
# @Time     : 2025-03-03-9:59
import random
from ALNS.OpsRemoval.DoRemoval import *
from copy import deepcopy


class RandomRouteRemoval(object):
    """随机路径破坏算子。

    随机选择一条路径并移除其中所有订单。相比按订单移除，它一次释放整条路线，
    破坏幅度可能大于 removal_num，适合跳出局部结构。
    """

    def __repr__(self):
        return 'ALNS removal op: RandomRouteRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):

        # 注意：该算子按“整条路径”移除，removal_num 只作为 ALNS 主循环的统一接口参数保留。
        removal_route_id = random.choice(list(sol.routes.keys()))
        removal_orders = deepcopy(sol.routes[removal_route_id].orderList)

        removal_sol = order_removal(ins=ins,
                                    sol=sol,
                                    removal_orders=removal_orders)

        return removal_sol, removal_orders
