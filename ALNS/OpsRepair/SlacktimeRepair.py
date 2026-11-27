"""Fleet-aware paired-request repair operator."""
from copy import deepcopy as _deepcopy
from ALNS.OpsRepair.FleetAwareInsertion import (
    add_single_order_route as _add_single_order_route,
    apply_insert_candidate as _apply_insert_candidate,
    enumerate_insert_candidates as _enumerate_insert_candidates,
)

MAX_P_SAMPLES = 8
MAX_D_SAMPLES = 8


class SlackTimeRepair(object):
    def __repr__(self):
        return 'ALNS repair op: SlackTimeRepair'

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

            best = max(candidates, key=lambda c: (float(c["slack_time"]), -float(c["delta_cost"])))
            _apply_insert_candidate(sol, ins, best)
            unassign_orders.remove(best["order"])

        return sol, False
