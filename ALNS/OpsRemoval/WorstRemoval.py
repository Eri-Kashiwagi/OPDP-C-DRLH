# -*- coding: utf-8 -*-
# @Time     : 2025-01-23-10:11
from ALNS.OpsRemoval.DoRemoval import *
from ALNS.BaseFiles.Route import *
from ALNS.BaseFiles.FleetCompression import compress_route_fleet


def calc_worst(sol,
               ins):
    """计算每个订单被移除后的成本下降量。

    成本下降越大，说明该订单对当前解的成本贡献越“坏”，优先移除。
    移除后会重新压缩 fleet size，因此收益反映的是距离成本和编队固定成本的综合变化。
    """
    all_order_cost = dict()

    for route_id, route in sol.routes.items():

        cost_before_removal = route.routeCost

        for order in route.orderList:
            new_route = Route()

            order_p = ins.graph.orderDict[order].p.vertexID
            order_d = ins.graph.orderDict[order].d.vertexID

            # removal
            cur_route_list = deepcopy(route.routeList)
            cur_order_list = deepcopy(route.orderList)

            cur_order_list.remove(order)
            cur_route_list.remove(order_p)
            cur_route_list.remove(order_d)

            if len(cur_route_list) == 2:
                cost_after_removal = 0.0
            else:
                # 移除订单后，按当前 routeList 重新压缩 fleet，得到真实移除收益。
                new_route.routeID = route.routeID
                new_route.input_and_calc_info_by_route(ins=ins,
                                                       fleet_size=route.fleetSize,
                                                       route_list=cur_route_list,
                                                       order_list=cur_order_list
                                                       )
                new_route, _ = compress_route_fleet(new_route, ins)
                cost_after_removal = float(new_route.routeCost)

            all_order_cost[order] = float(cost_before_removal) - cost_after_removal

    return all_order_cost


class WorstRemoval(object):
    """最差订单破坏算子。

    每次选择当前解中移除收益最大的订单，移除后重新计算下一轮收益。
    这是典型的 intensification 破坏，用来拆掉当前解中明显高成本的局部结构。
    """

    def __repr__(self):
        return 'ALNS removal op: WorstRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):
        all_order_cost = calc_worst(sol=sol,
                                    ins=ins)
        # 按“移除后成本下降量”从大到小排序。
        sorted_all_order_cost = sorted(all_order_cost.items(), key=lambda item: item[1], reverse=True)

        # add worst order first time
        removal_orders = [sorted_all_order_cost[0][0]]
        # do removal first time
        removal_sol = order_removal(ins=ins,
                                    sol=sol,
                                    removal_orders=[sorted_all_order_cost[0][0]])

        while len(removal_orders) < removal_num:
            # 每移除一个订单后，路径成本和 fleet 压缩结果会变化，因此需要动态重算。
            all_order_cost = calc_worst(sol=removal_sol,
                                        ins=ins)
            sorted_all_order_cost = sorted(all_order_cost.items(), key=lambda item: item[1], reverse=True)

            removal_orders.append(sorted_all_order_cost[0][0])
            removal_sol = order_removal(ins=ins,
                                        sol=removal_sol,
                                        removal_orders=[sorted_all_order_cost[0][0]])

        return removal_sol, removal_orders
