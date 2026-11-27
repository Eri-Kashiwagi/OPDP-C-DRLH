"""Fixed deployment and collective transportation cost functions."""
def distance_cost_factor(para, fleet_size):
    alpha = float(getattr(para, "transport_cost_alpha", 0.0))
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("transport_cost_alpha must lie in [0, 1]")
    return 1.0 + alpha * (int(fleet_size) - 1)


def route_objective(para, distance, fleet_size):
    return round(distance * para.c_2 * distance_cost_factor(para, fleet_size)
                 + para.c_1 * fleet_size, 4)
