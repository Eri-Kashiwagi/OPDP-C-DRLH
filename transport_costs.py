"""Distance and deployment cost components for each collective route."""
def cost_metrics(ins, routes):
    """Unrounded cost components plus rounded objective, independently from stored costs."""
    route_distance = drone_distance = 0.0
    drones = 0
    rounded = 0.0
    alpha = ins.para.transport_cost_alpha
    for route in routes:
        nodes, fleet = route["nodes"], route["fleet_size"]
        d = sum(ins.graph.arcDict[a, b].distance for a, b in zip(nodes, nodes[1:]))
        route_distance += d
        drone_distance += d * fleet
        drones += fleet
        rounded += round(ins.para.c_1 * fleet + ins.para.c_2 * ((1-alpha) + alpha*fleet) * d, 4)
    fixed = ins.para.c_1 * drones
    common = ins.para.c_2 * (1-alpha) * route_distance
    per_drone = ins.para.c_2 * alpha * drone_distance
    return dict(fixed_deployment_cost=fixed, route_transport_cost=common,
        per_drone_transport_cost=per_drone, transportation_cost=common+per_drone,
        total_drone_distance=drone_distance, recomputed_objective=rounded,
        objective_rounding_residual=rounded-(fixed+common+per_drone))
