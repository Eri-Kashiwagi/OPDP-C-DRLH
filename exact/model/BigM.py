"""Arc-specific bounds for deactivating load and energy propagation constraints."""
import math
from typing import Dict, Tuple


RELATIVE_MARGIN = 1e-9
ABSOLUTE_MARGIN = 1e-12


def add_numerical_margin(value: float) -> float:
    safe_value = (
        max(0.0, float(value)) * (1.0 + RELATIVE_MARGIN)
        + ABSOLUTE_MARGIN
    )
    return math.nextafter(safe_value, math.inf)


def calculate_arc_big_m(ins) -> Tuple[Dict[tuple, float], Dict[tuple, float]]:
    total_q = float(ins.para.total_Q)
    battery_budget = float(ins.para.B)
    effective_weight_upper = (
        float(ins.para.w_drone)
        + float(ins.para.w_battery)
        + total_q
    )
    v_upper = effective_weight_upper ** 1.5
    alpha = math.sqrt(
        ins.para.Para_Gravity ** 3
        / (
            2
            * ins.para.Para_AirFluidDensity
            * ins.para.Para_SpinningBlade
            * ins.para.Para_Rotor
        )
    )

    load_big_m: Dict[tuple, float] = {}
    energy_big_m: Dict[tuple, float] = {}
    for (i, j), arc in ins.graph.arcDict.items():
        if arc.adj != 1:
            continue

        demand_j = float(ins.graph.vertexDict[j].demand)
        load_required = max(0.0, total_q + demand_j)
        load_big_m[i, j] = add_numerical_margin(load_required)

        maximum_arc_energy = (
            alpha * v_upper * float(arc.travelTime) / (3600.0 * 1000.0)
        )
        energy_required = battery_budget + maximum_arc_energy
        energy_big_m[i, j] = add_numerical_margin(energy_required)

    return load_big_m, energy_big_m


def summarize_big_m(
    load_big_m: Dict[tuple, float],
    energy_big_m: Dict[tuple, float],
) -> Dict[str, float]:
    return {
        "load_min": min(load_big_m.values()),
        "load_max": max(load_big_m.values()),
        "energy_min": min(energy_big_m.values()),
        "energy_max": max(energy_big_m.values()),
    }
