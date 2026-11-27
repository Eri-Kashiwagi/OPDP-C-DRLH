"""Paired-request destruction operator."""
import random
from ALNS.OpsRemoval.DoRemoval import *


def calc_relatedness(sol,
                     ins,
                     order_i):
    orders = ins.orderList
    local_sol = deepcopy(sol)
    relatedness_i_with_any = {}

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

        try:
            order_j_routes = list(local_sol.route_cont_orders.get_value(order_j))
        except Exception:
            order_j_routes = []
        if not order_j_routes:

            raise RuntimeError(f"Order NOT assigned: order_j={order_j}. "
                               f"route_cont_orders.get_value(order_j) returned empty. "
                               f"order_i={order_i}, order_j index in ins.orderList={orders.index(order_j)}")

        j_p = ins.graph.orderDict[order_j].p.vertexID
        j_d = ins.graph.orderDict[order_j].d.vertexID

        relatedness_d = ins.graph.arcDict[i_p, j_p].distance + ins.graph.arcDict[i_d, j_d].distance + min(
            ins.graph.arcDict[i_p, j_d].distance, ins.graph.arcDict[i_p, i_d].distance)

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

        relatedness_l = abs(ins.graph.vertexDict[i_p].demand - ins.graph.vertexDict[i_d].demand) + abs(
            ins.graph.vertexDict[j_p].demand - ins.graph.vertexDict[j_d].demand)

        relatedness_i_with_any[order_j] = (ins.para.relatedness_w['distance'] * relatedness_d +
                                           ins.para.relatedness_w['serveTime'] * relatedness_t +
                                           ins.para.relatedness_w['load'] * relatedness_l)

    return relatedness_i_with_any

class ShawRemoval(object):

    def __repr__(self):
        return 'ALNS removal op: ShawRemoval'

    @staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):
        orders = ins.orderList

        r_order = random.choice(orders)

        removal_orders = [r_order]

        while len(removal_orders) < removal_num:
            i_relatedness = random.choice(removal_orders)
            relatedness_i_with_any = calc_relatedness(sol=sol,
                                                           ins=ins,
                                                           order_i=i_relatedness)

            for order_d in removal_orders:
                if order_d in list(relatedness_i_with_any.keys()):
                    del relatedness_i_with_any[order_d]

            relatedness_i_with_any_sorted = sorted(relatedness_i_with_any.items(), key=lambda kv: (kv[1], kv[0]))
            y = random.random()
            new_choice = int((y ** removal_num) * len(relatedness_i_with_any_sorted))
            removal_orders.append(relatedness_i_with_any_sorted[new_choice][0])

        removal_sol = order_removal(ins=ins,
                                    sol=sol,
                                    removal_orders=removal_orders)

        return removal_sol, removal_orders
