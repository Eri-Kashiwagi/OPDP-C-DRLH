# -*- coding: utf-8 -*-
# @Time     : 2025-03-03-10:19
from ALNS.OpsRemoval.DoRemoval import *
from ALNS.OpsRemoval.WorstRemoval import  calc_worst


def calc_ratio(sol,
               ins):
    """计算单位需求的移除收益。

    ratio = 移除该订单带来的成本下降 / 该订单需求量。
    它偏向移除“小需求但高成本贡献”的订单，用来释放高代价低载重效率的路径结构。
    """
    all_order_cost = calc_worst(sol=sol,
                                ins=ins)

    all_order_radio = dict()

    for order in all_order_cost:

        cur_ratio = round(all_order_cost[order] / ins.graph.orderDict[order].p.demand,
                          2)

        all_order_radio[order] = cur_ratio

    return all_order_radio


class RatioRemoval(object):
    """成本-需求比破坏算子。

    在 WorstRemoval 的基础上用需求量归一化，避免仅按绝对成本时总是偏向大需求订单。
    每移除一个订单后重新计算 ratio，使后续选择反映最新路径结构。
    """

    def __repr__(self):
        return 'ALNS removal op: RatioRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):

        all_order_radio = calc_ratio(sol=sol,
                                     ins=ins)

        # 按单位需求移除收益从大到小排序。
        sorted_all_order_ratio = sorted(all_order_radio.items(), key=lambda item: item[1], reverse=True)

        # add worst order first time
        removal_orders = [sorted_all_order_ratio[0][0]]
        # do removal first time
        removal_sol = order_removal(ins=ins,
                                    sol=sol,
                                    removal_orders=[sorted_all_order_ratio[0][0]])

        while len(removal_orders) < removal_num:
            all_order_ratio = calc_ratio(sol=removal_sol,
                                         ins=ins)

            sorted_all_order_ratio = sorted(all_order_ratio.items(), key=lambda item: item[1], reverse=True)

            removal_orders.append(sorted_all_order_ratio[0][0])
            removal_sol = order_removal(ins=ins,
                                        sol=removal_sol,
                                        removal_orders=[sorted_all_order_ratio[0][0]])

        return removal_sol, removal_orders
