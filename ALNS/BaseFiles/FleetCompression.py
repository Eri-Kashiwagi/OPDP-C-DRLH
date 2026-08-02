# -*- coding: utf-8 -*-
from Ins.common import check_route_feasible1


def compress_route_fleet(route, ins):
    """Return a copy of route information with the smallest feasible fleet size."""
    cur_fleet = int(getattr(route, "fleetSize", 1) or 1)
    max_fleet = min(cur_fleet, int(ins.para.numberEachGroup))
    if max_fleet <= 1:
        return route, False

    route_list = list(route.routeList)
    order_list = list(route.orderList)

    best_checked = None
    best_fleet = cur_fleet
    for fleet_size in range(1, max_fleet + 1):
        feasible, checked_route, _ = check_route_feasible1(
            ins=ins,
            route=route_list,
            fleet_size=fleet_size,
        )
        if feasible:
            best_checked = checked_route
            best_fleet = fleet_size
            break

    if best_checked is None or best_fleet >= cur_fleet:
        return route, False

    # 只压缩 fleet 并重算 route 信息；订单集合和 route_id 保持不变。
    best_checked.routeID = route.routeID
    best_checked.orderList = order_list
    return best_checked, True


def compress_solution_fleets(sol, ins):
    """Minimize fleetSize route by route without changing any route sequence."""
    changed = False
    for route_id, route in list(sol.routes.items()):
        compressed_route, route_changed = compress_route_fleet(route, ins)
        if route_changed:
            sol.routes[route_id] = compressed_route
            changed = True

    if changed:
        sol.calc_sol_cost()
    return sol, changed
