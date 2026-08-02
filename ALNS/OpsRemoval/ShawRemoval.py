# -*- coding: utf-8 -*-
# @Time     : 2025-01-17-10:20
import random
from ALNS.OpsRemoval.DoRemoval import *


def calc_relatedness(sol,
                     ins,
                     order_i):
    """计算 Shaw removal 中订单之间的相关性。

        相关性由空间距离、服务时间结构和需求项加权得到；数值越小表示越相似。
        若发现未分配或顶点缺失，抛出包含订单ID和原因的异常，方便定位。
    """
    orders = ins.orderList
    local_sol = deepcopy(sol)
    relatedness_i_with_any = {}

    # 检查 order_i 是否分配
    try:
        order_i_routes = list(local_sol.route_cont_orders.get_value(order_i))
    except Exception:
        order_i_routes = []
    if not order_i_routes:
        raise RuntimeError(f"Order NOT assigned: order_i={order_i}. "
                           f"route_cont_orders.get_value(order_i) returned empty. "
                           f"ins.orderList length={len(orders)}")

    i_p = ins.graph.orderDict[order_i].p.vertexID
    i_d = ins.graph.orderDict[order_i].d.vertexID

    for order_j in orders:
        if order_j == order_i:
            continue

        # 检查 order_j 是否分配
        try:
            order_j_routes = list(local_sol.route_cont_orders.get_value(order_j))
        except Exception:
            order_j_routes = []
        if not order_j_routes:
            # 明确抛出哪个订单未分配
            raise RuntimeError(f"Order NOT assigned: order_j={order_j}. "
                               f"route_cont_orders.get_value(order_j) returned empty. "
                               f"order_i={order_i}, order_j index in ins.orderList={orders.index(order_j)}")

        j_p = ins.graph.orderDict[order_j].p.vertexID
        j_d = ins.graph.orderDict[order_j].d.vertexID

        # distance relatedness
        relatedness_d = ins.graph.arcDict[i_p, j_p].distance + ins.graph.arcDict[i_d, j_d].distance + min(
            ins.graph.arcDict[i_p, j_d].distance, ins.graph.arcDict[i_p, i_d].distance)

        # 检查 pickup/delivery 顶点是否在对应 routeList 中，否则抛出详细信息
        try:
            route_i_id = order_i_routes[0]
            route_j_id = order_j_routes[0]
            route_i_list = local_sol.routes[route_i_id].routeList
            route_j_list = local_sol.routes[route_j_id].routeList

            missing = []
            if i_p not in route_i_list:
                missing.append(f"i_p({i_p}) not in route {route_i_id} list")
            if i_d not in route_i_list:
                missing.append(f"i_d({i_d}) not in route {route_i_id} list")
            if j_p not in route_j_list:
                missing.append(f"j_p({j_p}) not in route {route_j_id} list")
            if j_d not in route_j_list:
                missing.append(f"j_d({j_d}) not in route {route_j_id} list")
            if missing:
                raise RuntimeError(f"Vertex missing for order_j={order_j} (relative to order_i={order_i}). "
                                   f"Details: {'; '.join(missing)}. "
                                   f"route_i_list={route_i_list}; route_j_list={route_j_list}")

            i_p_idx = route_i_list.index(i_p)
            i_d_idx = route_i_list.index(i_d)
            j_p_idx = route_j_list.index(j_p)
            j_d_idx = route_j_list.index(j_d)

            relatedness_t = abs(local_sol.routes[route_i_id].timeTable[i_p_idx] - local_sol.routes[route_i_id].timeTable[i_d_idx]) \
                            + abs(local_sol.routes[route_j_id].timeTable[j_p_idx] - local_sol.routes[route_j_id].timeTable[j_d_idx])
        except KeyError as e:
            raise RuntimeError(f"KeyError when accessing routes: {e}. order_i={order_i}, order_j={order_j}") from e
        except IndexError as e:
            raise RuntimeError(f"IndexError when accessing timeTable/index: {e}. order_i={order_i}, order_j={order_j}") from e

        # load/demand
        relatedness_l = abs(ins.graph.vertexDict[i_p].demand - ins.graph.vertexDict[i_d].demand) + abs(
            ins.graph.vertexDict[j_p].demand - ins.graph.vertexDict[j_d].demand)

        relatedness_i_with_any[order_j] = (ins.para.relatedness_w['distance'] * relatedness_d +
                                           ins.para.relatedness_w['serveTime'] * relatedness_t +
                                           ins.para.relatedness_w['load'] * relatedness_l)

    return relatedness_i_with_any

class ShawRemoval(object):
    """Shaw 相关性破坏算子。

    先随机选一个种子订单，再反复选择与已移除订单相似的订单。
    这种破坏会集中拆开空间/时间上相近的一组订单，便于修复阶段重新组合局部簇。
    """

    def __repr__(self):
        return 'ALNS removal op: ShawRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):
        orders = ins.orderList
        # 随机种子保证不同迭代能从不同局部区域开始破坏。
        r_order = random.choice(orders)

        removal_orders = [r_order]

        while len(removal_orders) < removal_num:
            i_relatedness = random.choice(removal_orders)
            relatedness_i_with_any = calc_relatedness(sol=sol,
                                                           ins=ins,
                                                           order_i=i_relatedness)

            # del order in removal_orders
            for order_d in removal_orders:
                if order_d in list(relatedness_i_with_any.keys()):
                    del relatedness_i_with_any[order_d]

            # 相关性从小到大排序；y ** removal_num 使选择更偏向相似订单，同时保留随机性。
            relatedness_i_with_any_sorted = sorted(relatedness_i_with_any.items(), key=lambda kv: (kv[1], kv[0]))
            y = random.random()
            new_choice = int((y ** removal_num) * len(relatedness_i_with_any_sorted))
            removal_orders.append(relatedness_i_with_any_sorted[new_choice][0])

        # do removal
        removal_sol = order_removal(ins=ins,
                                    sol=sol,
                                    removal_orders=removal_orders)

        return removal_sol, removal_orders
