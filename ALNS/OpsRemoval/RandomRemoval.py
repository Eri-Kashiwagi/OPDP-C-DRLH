# -*- coding: utf-8 -*-
# @Time     : 2025-01-16-14:51
import random
from ALNS.OpsRemoval.DoRemoval import *


class RandomRemoval(object):
    """随机破坏算子。

    从当前已服务订单中随机抽取 removal_num 个订单移除，用来提供搜索扰动。
    该算子不使用成本、时间窗或载重信息，主要负责保持搜索多样性。
    """

    def __repr__(self):
        return 'ALNS removal op: RandomRemoval'

    @ staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):

        # 当前解应为完整解，因此直接从实例订单集合中随机抽取待移除订单。
        removal_orders = random.sample(ins.orderList, removal_num)

        # 统一调用 order_removal 更新 routeList、orderList、订单-路径映射和路径成本。
        removal_sol = order_removal(ins=ins,
                                    sol=sol,
                                    removal_orders=removal_orders)

        return removal_sol, removal_orders
