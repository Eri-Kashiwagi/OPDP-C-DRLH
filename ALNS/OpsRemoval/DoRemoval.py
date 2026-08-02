# -*- coding: utf-8 -*-
# @Time     : 2025-01-16-15:41
from copy import deepcopy
from ALNS.BaseFiles.FleetCompression import compress_route_fleet

# 订单移除公共工具：所有破坏算子最终都调用这里完成真实删除和成本重算。
def order_removal(ins,
                  sol,
                  removal_orders):
    # orders = []
    # for route in sol.routes:
    #     orders = orders + sol.routes[route].orderList
    # print('-' * 50)
    # print(f'routes orders: {orders}, removal orders: {removal_orders}')
    # print('-' * 50)

    removal_route_keys = list()  # 记录每个被移除订单所在的路径ID
    # removal_route_keys_duplicates = dict()
    removal_sol = deepcopy(sol)  # 深拷贝当前解，避免直接修改原解

    # print(f'check....removal orders, {removal_orders}')

    for order in removal_orders:
        # print(f'check....\n, {order}')

        order_in_route = list(removal_sol.route_cont_orders.get_value(order))[0]  # 获取订单所在路径ID
        removal_route_keys.append(order_in_route)

        # if order_in_route not in removal_route_keys_duplicates:
        #     removal_route_keys_duplicates[order_in_route] = 1
        # else:
        #     removal_route_keys_duplicates[order_in_route] += 1

        # 执行订单移除
        removal_sol.routes[order_in_route].orderList.remove(order)

        # 移除订单的取货点和送货点
        removal_sol.routes[order_in_route].routeList.remove(ins.graph.orderDict[order].p.vertexID)
        removal_sol.routes[order_in_route].routeList.remove(ins.graph.orderDict[order].d.vertexID)

        # 从路径-订单映射中删除该订单
        removal_sol.route_cont_orders.remove_key(order)

    # 更新解
    # print(removal_route_keys)
    # if len(set(removal_route_keys)) != len(removal_route_keys):
    #     print()
    for route_key in set(removal_route_keys):
        # removal_route_keys_duplicates[route_key] -= 1
        #
        # if removal_route_keys_duplicates[route_key] == 0:
        #     removal_sol.totalCost -= removal_sol.routes[route_key].routeCost

        removal_sol.totalCost -= removal_sol.routes[route_key].routeCost  # 先减去原路径成本
        cur_route_list = removal_sol.routes[route_key].routeList
        cur_order_list = removal_sol.routes[route_key].orderList

        if len(cur_route_list) == 2:  # 如果路径只剩起点和终点，则删除该路径
            removal_sol.routes.pop(route_key)

        else:
            # 更新路径信息和成本，并在不改变访问顺序的前提下压缩 fleet。
            # 这样破坏后的部分解不会保留过大的编队规模。
            removal_sol.routes[route_key].initial_info()
            removal_sol.routes[route_key].input_and_calc_info_by_route(ins=ins,
                                                                       fleet_size=removal_sol.routes[
                                                                           route_key].fleetSize,
                                                                       route_list=cur_route_list,
                                                                       order_list=cur_order_list)
            removal_sol.routes[route_key], _ = compress_route_fleet(removal_sol.routes[route_key], ins)
            removal_sol.totalCost += removal_sol.routes[route_key].routeCost  # 加上新路径成本

    return removal_sol
