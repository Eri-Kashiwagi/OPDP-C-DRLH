# -*- coding: utf-8 -*-
# @Time     : 2025-03-19-12:07
from Ins.common import *
from ALNS.BaseFiles.Route import Route
from Ins.Instance import Instance


# 组合移除与修复操作类
class InitialAgain(object):

    def __repr__(self):
        return 'ALNS Fleet op: Combination Removal and Regret Insert'

    @staticmethod
    def do_removal_and_insert(sol,
                              ins: Instance,
                              removal_num=None):
        print('****************** Fleet destroy and repair ******************')
        # 初始化每条路径的载重利用率为1
        load_cap_rates = {route_id: 1 for route_id in sol.routes}

        # 如果只有一条路径，直接增加车队规模并返回
        if len(sol.routes) == 1:
            if (list(sol.routes.values())[0].fleetSize == ins.para.numberEachGroup):
                return sol, False
            new_route = Route()
            new_route_list = deepcopy(list(sol.routes.values())[0].routeList)
            new_order_list = deepcopy(list(sol.routes.values())[0].orderList)
            new_fleet_size = deepcopy(list(sol.routes.values())[0].fleetSize + 1)
            new_route.input_and_calc_info_by_route(ins=ins,
                                                   fleet_size=new_fleet_size,
                                                   route_list=new_route_list,
                                                   order_list=new_order_list)

            # 初始化解，只保留新路径
            sol.routes = dict()
            sol.add_route_into_sol(route_id=0,
                                   route=new_route)
            return sol,False
        # 修复阶段
        # 生成剩余路径和已分配订单
        gen_routes_id = list(set(sol.routes.keys()))
        gen_routes = list()
        ass_orders = list()
        for route_id in gen_routes_id:
            gen_routes.append([sol.routes[route_id].orderList, sol.routes[route_id]])
            ass_orders += sol.routes[route_id].orderList

        # 使用 savings 算法重新构造路径
        new_sol = ins.savings.construct_routes_new(gen_routes=gen_routes,
                                                   arranged_orders=set(ass_orders))

        return new_sol,False
