"""Paired-request destruction operator."""
from ALNS.OpsRemoval.DoRemoval import *
from ALNS.OpsRemoval.WorstRemoval import  calc_worst


def calc_ratio(sol,
               ins):
    all_order_cost = calc_worst(sol=sol,
                                ins=ins)

    all_order_radio = dict()

    for order in all_order_cost:

        cur_ratio = round(all_order_cost[order] / ins.graph.orderDict[order].p.demand,
                          2)

        all_order_radio[order] = cur_ratio

    return all_order_radio


class RatioRemoval(object):

    def __repr__(self):
        return 'ALNS removal op: RatioRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):

        all_order_radio = calc_ratio(sol=sol,
                                     ins=ins)

        sorted_all_order_ratio = sorted(all_order_radio.items(), key=lambda item: item[1], reverse=True)

        removal_orders = [sorted_all_order_ratio[0][0]]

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
