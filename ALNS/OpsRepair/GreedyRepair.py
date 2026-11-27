"""Fleet-aware paired-request repair operator."""
from copy import deepcopy as _deepcopy
from ALNS.OpsRepair.FleetAwareInsertion import (
    add_single_order_route as _add_single_order_route,
    apply_insert_candidate as _apply_insert_candidate,
    enumerate_insert_candidates as _enumerate_insert_candidates,
)

MAX_P_SAMPLES = 8
MAX_D_SAMPLES = 8


class GreedyRepair(object):
    def __repr__(self):
        return 'ALNS repair op: GreedyRepair'

    @staticmethod
    def do_repair(sol, ins, unassign_orders):
        sol_backup = _deepcopy(sol)
        for order in list(unassign_orders):
            candidates = _enumerate_insert_candidates(
                sol=sol,
                ins=ins,
                orders=[order],
                max_p_samples=MAX_P_SAMPLES,
                max_d_samples=MAX_D_SAMPLES,
            )
            if candidates:

                best = min(candidates, key=lambda c: float(c["delta_cost"]))
                _apply_insert_candidate(sol, ins, best)
                if order in unassign_orders:
                    unassign_orders.remove(order)
                continue

            if len(sol.routes) >= int(ins.para.droneMaxGroup):
                return sol_backup, True
            if not _add_single_order_route(sol, ins, order):
                return sol_backup, True
            if order in unassign_orders:
                unassign_orders.remove(order)

        return sol, False
