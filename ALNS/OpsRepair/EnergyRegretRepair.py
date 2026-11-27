"""Fleet-aware paired-request repair operator."""
from copy import deepcopy as _deepcopy
from ALNS.OpsRepair.FleetAwareInsertion import (
    add_single_order_route as _add_single_order_route,
    apply_insert_candidate as _apply_insert_candidate,
    enumerate_insert_candidates as _enumerate_insert_candidates,
)

MAX_P_SAMPLES = 8
MAX_D_SAMPLES = 8


class EnergyRegretRepair(object):
    def __repr__(self):
        return 'ALNS repair op: EnergyRegretRepair'

    @staticmethod
    def do_repair(sol, ins, unassign_orders):
        sol_backup = _deepcopy(sol)
        while unassign_orders:
            candidates = _enumerate_insert_candidates(
                sol=sol,
                ins=ins,
                orders=list(unassign_orders),
                max_p_samples=MAX_P_SAMPLES,
                max_d_samples=MAX_D_SAMPLES,
            )

            if not candidates:
                order = unassign_orders[0]
                if len(sol.routes) >= int(ins.para.droneMaxGroup):
                    return sol_backup, True
                if not _add_single_order_route(sol, ins, order):
                    return sol_backup, True
                unassign_orders.remove(order)
                continue

            by_order = {}
            for cand in candidates:
                by_order.setdefault(cand["order"], []).append(cand)

            scored = []
            for order, rows in by_order.items():

                rows = sorted(rows, key=lambda c: (float(c["energy_delta"]), float(c["delta_cost"])))
                best = rows[0]
                if len(rows) > 1:
                    second = float(rows[1]["energy_delta"])
                else:
                    second = float(best["energy_delta"]) + 1e6
                regret = max(0.0, second - float(best["energy_delta"]))
                scored.append((regret, -float(best["energy_delta"]), -float(best["delta_cost"]), order, best))

            _, _, _, order, best = max(scored, key=lambda x: x[:4])
            _apply_insert_candidate(sol, ins, best)
            unassign_orders.remove(order)

        return sol, False
