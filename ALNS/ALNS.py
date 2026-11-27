"""Adaptive large neighborhood search with paired removal, fleet-aware repair and simulated annealing."""
import itertools
import time
from collections import deque
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np


from ALNS.OpsRemoval.RandomRemoval import RandomRemoval
from ALNS.OpsRemoval.ShawRemoval import ShawRemoval
from ALNS.OpsRemoval.WorstRemoval import WorstRemoval
from ALNS.OpsRemoval.RatioRemoval import RatioRemoval
from ALNS.OpsRemoval.RandomRouteRemoval import RandomRouteRemoval
from ALNS.OpsRemoval.DroneReductionBsaedRemoval import DroneReductionBasedRemoval


from ALNS.OpsRepair.GreedyRepair import GreedyRepair
from ALNS.OpsRepair.RegretRepair import RegretRepair
from ALNS.OpsRepair.EnergyRepair import EnergyRepair
from ALNS.OpsRepair.EnergyRegretRepair import EnergyRegretRepair
from ALNS.OpsRepair.SlacktimeRepair import SlackTimeRepair
from ALNS.OpsRepair.WaittimeRepair import WaitTimeRepair


from ALNS.FleetNeighbourSearch.ShortestRemovalAndGreedyInsert import ShortestRemovalAndGreedyInsert
from ALNS.FleetNeighbourSearch.CombinationRemovalAndRepair import CombinationRepair


from Ins.common import *
from ALNS.BaseFiles.FleetCompression import compress_solution_fleets


ActionType = Union[
    None, Tuple[int, int], Tuple[int, int, Any],
    Tuple[Optional[int], Optional[int], Any, Any], np.ndarray, list,
]


class ALNS(object):

    removalOps = [
        RandomRemoval,
        ShawRemoval,
        WorstRemoval,
        RatioRemoval,
        DroneReductionBasedRemoval,
        RandomRouteRemoval,
    ]
    repairOps = [
        GreedyRepair,
        RegretRepair,
        SlackTimeRepair,
        WaitTimeRepair,
        EnergyRepair,
        EnergyRegretRepair,
    ]

    next_iter_time = itertools.count(start=0)

    def __init__(self, ins):
        self.ins = ins
        self.bestSol = None
        self.records = None

        self.removalOps = list(self.removalOps)
        self.repairOps = list(self.repairOps)

        self.fleetOps = [ShortestRemovalAndGreedyInsert, CombinationRepair]

        self.destroy_weight = np.ones(len(self.removalOps)) * 10
        self.destroy_select = np.zeros(len(self.removalOps))
        self.destroy_score = np.zeros(len(self.removalOps))
        self.destroy_history_select = np.zeros(len(self.removalOps))
        self.destroy_history_score = np.zeros(len(self.removalOps))

        self.repair_weight = np.ones(len(self.repairOps)) * 10
        self.repair_select = np.zeros(len(self.repairOps))
        self.repair_score = np.zeros(len(self.repairOps))
        self.repair_history_select = np.zeros(len(self.repairOps))
        self.repair_history_score = np.zeros(len(self.repairOps))

        self.fleet_op_weight = np.ones(len(self.fleetOps)) * 10
        self.fleet_op_select = np.zeros(len(self.fleetOps))
        self.fleet_op_score = np.zeros(len(self.fleetOps))
        self.fleet_op_history_select = np.zeros(len(self.fleetOps))
        self.fleet_op_history_score = np.zeros(len(self.fleetOps))

        self.rho = 0.4
        self.phi = 0.9

        self.removalRateMax = 0.1
        self.removalRateMin = 0.02

        # Score operators by new best, current improvement, acceptance and rejection.
        self.rank_1 = 5.0
        self.rank_2 = 1.0
        self.rank_3 = 0.05
        self.rank_4 = -0.15

        self.iterTimes = 0
        self.total_run_time = 0.0

        self.sa_temp = 1.0

        self.enable_fleet_ops = False
        self._since_fleet_steps = 10**9
        self._fleet_cool_left = 0
        self._fleet_cool_max = 300

        self.destroy_time_total = np.zeros(len(self.removalOps))
        self.repair_time_total = np.zeros(len(self.repairOps))
        self.fleet_time_total = np.zeros(len(self.fleetOps))

        self.use_random_ops = False

        self._pos_delta_hist = deque(maxlen=200)

    def select_destroy(self) -> int:

        if getattr(self, "use_random_ops", False):
            return int(np.random.randint(len(self.removalOps)))
        w = self.destroy_weight
        cdf = (w / max(1e-12, float(np.sum(w)))).cumsum()
        cdf -= np.random.rand()
        return int(list(cdf > 0).index(True))

    def select_repair(self) -> int:

        if getattr(self, "use_random_ops", False):
            return int(np.random.randint(len(self.repairOps)))
        w = self.repair_weight
        cdf = (w / max(1e-12, float(np.sum(w)))).cumsum()
        cdf -= np.random.rand()
        return int(list(cdf > 0).index(True))

    def select_fleet_op(self) -> int:

        return int(np.random.randint(len(self.fleetOps)))

    def reset_score(self):
        self.destroy_select = np.zeros(len(self.removalOps))
        self.destroy_score = np.zeros(len(self.removalOps))
        self.repair_select = np.zeros(len(self.repairOps))
        self.repair_score = np.zeros(len(self.repairOps))
        self.fleet_op_select = np.zeros(len(self.fleetOps))
        self.fleet_op_score = np.zeros(len(self.fleetOps))

    def update_weight(self):

        for i in range(self.destroy_weight.shape[0]):
            if self.destroy_select[i] > 0:
                self.destroy_weight[i] = self.destroy_weight[i] * (1 - self.rho) + \
                    self.rho * self.destroy_score[i] / self.destroy_select[i]
            else:
                self.destroy_weight[i] = self.destroy_weight[i] * (1 - self.rho)

        for i in range(self.repair_weight.shape[0]):
            if self.repair_select[i] > 0:
                self.repair_weight[i] = self.repair_weight[i] * (1 - self.rho) + \
                    self.rho * self.repair_score[i] / self.repair_select[i]
            else:
                self.repair_weight[i] = self.repair_weight[i] * (1 - self.rho)

        for i in range(self.fleet_op_weight.shape[0]):
            if self.fleet_op_select[i] > 0:
                self.fleet_op_weight[i] = self.fleet_op_weight[i] * (1 - self.rho) + \
                    self.rho * self.fleet_op_score[i] / self.fleet_op_select[i]
            else:
                self.fleet_op_weight[i] = self.fleet_op_weight[i] * (1 - self.rho)

        self.destroy_history_select += self.destroy_select
        self.destroy_history_score += self.destroy_score
        self.repair_history_select += self.repair_select
        self.repair_history_score += self.repair_score
        self.fleet_op_history_select += self.fleet_op_select
        self.fleet_op_history_score += self.fleet_op_score

    def _compute_env_state(self, sol) -> Dict[str, float]:
        assert hasattr(sol, "routes") and len(sol.routes) > 0, "sol.routes is empty"
        routes = list(sol.routes.values())
        active = [r for r in routes if len(r.orderList) > 0]
        assert len(active) > 0, "no active route with orders"

        E_sum = 0.0
        for r in active:
            assert hasattr(r, "energyList") and len(r.energyList) > 0, "route missing energyList"
            E_sum += float(r.energyList[-1])
        B = self.ins.para.B
        fleet_Ue = E_sum / (B * len(active))
        fleet_Ue = float(min(1.5, max(0.0, fleet_Ue)))

        Q_single = float(self.ins.para.single_Q)
        assert Q_single > 0.0, "ins.para.single_Q must be > 0"
        peak_Lhat = 0.0
        for r in active:
            y = int(r.fleetSize)
            assert y >= 1, "invalid fleetSize"
            assert hasattr(r, "loadList") and len(r.loadList) > 0, "route missing loadList"
            peak_load = max(float(x) for x in r.loadList)
            ratio = peak_load / (y * Q_single)
            peak_Lhat = max(peak_Lhat, ratio)
        peak_Lhat = float(min(1.0, max(0.0, peak_Lhat)))

        g = self.ins.graph
        assert hasattr(g, "arcDict") and hasattr(g, "vertexDict"), "graph missing arcDict/vertexDict"
        widths = [float(v.dueTime - v.readyTime) for v in g.vertexDict.values()]
        assert len(widths) > 0, "no vertex time windows"
        avgW = float(np.mean(widths))
        assert avgW > 0.0, "average TW width must be > 0"

        def route_min_slack(r) -> float:
            rl = r.routeList
            assert isinstance(rl, list) and len(rl) >= 2, "invalid routeList"
            t = 0.0
            ms = float("inf")
            for i in range(len(rl) - 1):
                h, tnx = rl[i], rl[i + 1]
                arc = g.arcDict[(h, tnx)]
                t += float(arc.travelTime)
                vtx = g.vertexDict[tnx]
                slack = float(vtx.dueTime - t)
                if slack < ms:
                    ms = slack
            return ms

        min_slack = min(route_min_slack(r) for r in active)
        if min_slack < 0.0:
            tw_tight = 1.0
        else:
            tw_tight = 1.0 - (min_slack / max(1e-6, avgW))
            tw_tight = float(min(1.0, max(0.0, tw_tight)))

        return dict(tw_tight=tw_tight, fleet_Ue=fleet_Ue, peak_Lhat=peak_Lhat)

    def get_state(self, sol=None) -> Dict[str, Any]:
        if sol is None:
            sol = getattr(self, "_sw_sol", None)
        if sol is None:
            return {}

        best_cost = float(self.bestSol.totalCost) if self.bestSol is not None else float("inf")
        cur_cost = float(sol.totalCost)

        step = int(getattr(self, "_budget_step", 0))
        max_budget = int(getattr(self, "_max_budget", max(1, step)))
        progress = float(step) / float(max(1, max_budget))
        progress = max(0.0, min(1.0, progress))

        st = {
            "best_improved": float(getattr(self, "_last_best_improved", 0.0)),
            "current_accepted": float(getattr(self, "_last_current_accepted", 0.0)),
            "current_improved": float(getattr(self, "_last_current_improved", 0.0)),
            "is_current_best": float(getattr(self, "_last_is_current_best", 0.0)),
            "cost_diff_best": 0.0 if (not np.isfinite(best_cost) or best_cost <= 0.0) else (cur_cost - best_cost) / best_cost,
            "stagnation_count": int(getattr(self, "no_improvement_attr", 0)),
            "search_budget": float(progress),
            "tw_tight": 0.0,
            "fleet_Ue": 0.0,
            "peak_Lhat": 0.0,
            "fleet_recent": 1.0 if self._since_fleet_steps <= 20 else 0.0,
            "fleet_cooldown": float(self._fleet_cool_left / max(1, self._fleet_cool_max)),

            "cur_cost": cur_cost,
            "best_cost": best_cost,
            "progress": float(progress),
        }

        st.update(self._compute_env_state(sol))
        return st

    @staticmethod
    def _as_float_or_int(x: Any) -> Any:
        if isinstance(x, (np.floating, float)):
            return float(x)
        if isinstance(x, (np.integer, int)):
            return int(x)
        return x

    def rate_from_bin(self, q_bin: int, num_bins: int) -> float:
        num_bins = int(max(2, num_bins))
        q_bin = int(np.clip(q_bin, 0, num_bins - 1))
        t = float(q_bin) / float(num_bins - 1)
        return float(self.removalRateMin + (self.removalRateMax - self.removalRateMin) * t)

    def rate_to_bin(self, removal_rate: float, num_bins: int) -> int:
        num_bins = int(max(1, num_bins))
        if num_bins == 1:
            return 0
        span = float(max(1e-12, self.removalRateMax - self.removalRateMin))
        t = (float(removal_rate) - float(self.removalRateMin)) / span
        t = float(np.clip(t, 0.0, 1.0))
        return int(np.clip(np.floor(t * num_bins), 0, num_bins - 1))

    def temp_from_bin(self, T_bin: int, num_bins: int, temp_low: float, temp_high: float) -> float:
        num_bins = int(max(2, num_bins))
        T_bin = int(np.clip(T_bin, 0, num_bins - 1))
        t = float(T_bin) / float(num_bins - 1)
        return float(temp_low + (temp_high - temp_low) * t)

    def reset_search(self, ini_sol, para_settings: Dict[str, Any], records=None, *, reset_weights: bool = False):
        self.records = records
        self._sw_para = dict(para_settings)
        self._sw_verbose = bool(self._sw_para.get("verbose", False))
        self._sw_debug_order_check = bool(self._sw_para.get("debug_order_check", False))

        if reset_weights:
            self.destroy_weight = np.ones(len(self.removalOps)) * 10
            self.repair_weight = np.ones(len(self.repairOps)) * 10
            self.fleet_op_weight = np.ones(len(self.fleetOps)) * 10
            self.destroy_history_select = np.zeros(len(self.removalOps))
            self.destroy_history_score = np.zeros(len(self.removalOps))
            self.repair_history_select = np.zeros(len(self.repairOps))
            self.repair_history_score = np.zeros(len(self.repairOps))
            self.fleet_op_history_select = np.zeros(len(self.fleetOps))
            self.fleet_op_history_score = np.zeros(len(self.fleetOps))

        if bool(self._sw_para.get("reset_epoch_stats", False)):
            self.reset_score()

        self._sw_sol_record = []
        self._sw_epoch = 0
        self._sw_iter_time = 0
        self._sw_cnt = 0
        self._sw_total_runtime = 0.0
        self._sw_no_improvement_count = 0
        self._sw_in_local_times = 0
        self.no_improvement_attr = 0

        self._max_budget = int(self._sw_para.get("epochs", 1)) * int(self._sw_para.get("iter_times", 1))

        self._since_fleet_steps = 10**9
        self._fleet_cool_left = 0

        self._sw_sol = ini_sol.sol_copy()

        self._sw_sol, _ = compress_solution_fleets(self._sw_sol, self.ins)
        # Start from the smallest feasible collective on each constructed route.
        self.bestSol = self._sw_sol.sol_copy()

        self.sa_temp = float(self._sw_para.get("sa_T0", 2.0))

        self._sw_done = False
        self._budget_step = 0

        self._last_best_improved = 0.0
        self._last_current_accepted = 1.0
        self._last_current_improved = 0.0
        self._last_is_current_best = 1.0
        return self.get_state(self._sw_sol)

    def _debug_check_pd(self, sol, tag: str):
        order_dict = getattr(self.ins.graph, "orderDict", None)
        if not order_dict:
            print(f"[debug_pd] {tag} orderDict missing")
            return

        p_map = {}
        d_map = {}
        for oid, o in order_dict.items():
            try:
                p_map[o.p.vertexID] = oid
                d_map[o.d.vertexID] = oid
            except Exception:
                continue

        for route_id, route in sol.routes.items():
            route_list = list(getattr(route, "routeList", []) or [])
            if not route_list:
                continue

            seen_p = {}
            seen_d = {}
            neg_load_at = None
            cur_load = 0.0

            for idx, v in enumerate(route_list):
                if idx > 0:
                    try:
                        cur_load += float(self.ins.graph.vertexDict[v].demand)
                    except Exception:
                        pass
                    if neg_load_at is None and cur_load < -1e-9:
                        neg_load_at = (idx, v, cur_load)

                if v in p_map:
                    seen_p[p_map[v]] = idx
                if v in d_map:
                    seen_d[d_map[v]] = idx

            issues = []
            for oid, idx_d in seen_d.items():
                idx_p = seen_p.get(oid)
                if idx_p is None:
                    issues.append(("missing_p", oid, None, idx_d))
                elif idx_d < idx_p:
                    issues.append(("d_before_p", oid, idx_p, idx_d))

            for oid, idx_p in seen_p.items():
                if oid not in seen_d:
                    issues.append(("missing_d", oid, idx_p, None))

            if neg_load_at or issues:
                print(f"[debug_pd] {tag} route_id={route_id} len={len(route_list)}")
                if neg_load_at:
                    idx, v, load = neg_load_at
                    print(f"[debug_pd]   neg_load at idx={idx} vertex={v} load={load:.4f}")
                if issues:
                    for it in issues[:5]:
                        print(f"[debug_pd]   issue={it}")
                    if len(issues) > 5:
                        print(f"[debug_pd]   issue_count={len(issues)} (showing 5)")
                print(f"[debug_pd]   route_list={route_list}")

    def step_once(self, action: ActionType = None):
        assert hasattr(self, "_sw_sol"), "call reset_search() before step_once()"
        if getattr(self, "_sw_done", False):
            return self.get_state(self._sw_sol), True, {"reason": "already_done"}

        ps = self._sw_para
        max_time = float(ps.get("max_compute_time", float("inf")))
        if self._sw_total_runtime >= max_time:
            self._sw_done = True
            return self.get_state(self._sw_sol), True, {"reason": "time_limit", "run_time": self._sw_total_runtime}

        epochs = int(ps.get("epochs", 1))
        iter_times = int(ps.get("iter_times", 1))
        max_no_improve = int(ps.get("max_no_improve_iter", 10**9))

        if self._sw_epoch >= epochs:
            self._sw_done = True
            return self.get_state(self._sw_sol), True, {"reason": "epoch_done", "run_time": self._sw_total_runtime}

        self._sw_cnt += 1
        self._budget_step = self._sw_cnt
        self._sw_in_local_times += 1
        self._since_fleet_steps += 1
        if self._fleet_cool_left > 0:
            self._fleet_cool_left -= 1

        sol = self._sw_sol
        prev_best_cost = float(self.bestSol.totalCost)
        prev_cur_cost = float(sol.totalCost)

        t_start = time.time()

        if self._sw_debug_order_check:
            rco = getattr(sol, "route_cont_orders", None)
            if rco is None or not hasattr(rco, "forward"):
                raise RuntimeError("[debug_order_check] route_cont_orders missing")
            for oid, rids in rco.forward.items():
                for rid in list(rids):
                    if rid not in sol.routes:
                        last_d = getattr(self, "_last_destroy_id", None)
                        last_r = getattr(self, "_last_repair_id", None)
                        raise RuntimeError(
                            f"[debug_order_check] route_cont_orders missing route: "
                            f"order={oid} route_id={rid} last_destroy={last_d} last_repair={last_r}"
                        )

        destroy_id = None
        repair_id = None
        third = None
        fourth = None

        if action is None:
            destroy_id = self.select_destroy()
            repair_id = self.select_repair()
        else:
            if isinstance(action, np.ndarray):
                action = action.tolist()
            if not isinstance(action, (list, tuple)):
                raise TypeError(f"unsupported action type: {type(action)}")
            if len(action) < 2:
                raise ValueError(f"action must have at least 2 dims: (destroy_id, repair_id). got={action}")
            destroy_id = self.select_destroy() if action[0] is None else int(action[0])
            repair_id = self.select_repair() if action[1] is None else int(action[1])
            if len(action) >= 3:
                third = self._as_float_or_int(action[2])
            if len(action) >= 4:
                fourth = self._as_float_or_int(action[3])

        self._last_destroy_id = int(destroy_id)
        self._last_repair_id = int(repair_id)
        self.destroy_select[destroy_id] += 1
        self.repair_select[repair_id] += 1

        removal_rate: float
        destroy_bucket = None
        if third is None:
            removal_rate = float(np.random.uniform(self.removalRateMin, self.removalRateMax))
        else:
            if isinstance(third, int):
                destroy_bucket = int(third)
                num_bins = int(ps.get("num_rate_bins", 10))
                removal_rate = float(self.rate_from_bin(third, num_bins))
            else:
                removal_rate = float(third)

        removal_rate = float(np.clip(removal_rate, self.removalRateMin, self.removalRateMax))
        removal_num = max(1, int(round(removal_rate * int(self.ins.orderNum))))

        if destroy_bucket is None:
            num_bins = int(ps.get("num_rate_bins", 10))
            destroy_bucket = int(self.rate_to_bin(removal_rate, num_bins))
        if self.records is not None:
            try:
                self.records.append_destroy_bucket(destroy_bucket)
            except Exception:
                pass

        if fourth is None:
            T0 = float(ps.get("sa_T0", 2.0))
            Tmin = float(ps.get("sa_Tmin", 0.1))
            p = float(self._sw_cnt) / float(max(1, self._max_budget))
            p = 0.0 if p < 0.0 else (1.0 if p > 1.0 else p)
            self.sa_temp = max(Tmin, T0 + (Tmin - T0) * p)
        else:
            if isinstance(fourth, int):
                num_bins = int(ps.get("num_temp_bins", 40))
                temp_low = float(ps.get("temp_low", ps.get("sa_Tmin", 0.1)))
                temp_high = float(ps.get("temp_high", ps.get("sa_T0", 2.0)))
                self.sa_temp = float(self.temp_from_bin(fourth, num_bins, temp_low, temp_high))
            else:
                self.sa_temp = float(fourth)

        self.sa_temp = float(max(1e-9, self.sa_temp))

        destroy_op = self.removalOps[destroy_id]

        def _check_rco(tag, _sol):
            rco = getattr(_sol, "route_cont_orders", None)
            if rco is None or not hasattr(rco, "forward"):
                raise RuntimeError(f"[debug_order_check] {tag} route_cont_orders missing")
            for oid, rids in rco.forward.items():
                for rid in list(rids):
                    if rid not in _sol.routes:
                        last_d = getattr(self, "_last_destroy_id", None)
                        last_r = getattr(self, "_last_repair_id", None)
                        raise RuntimeError(
                            f"[debug_order_check] {tag} route_cont_orders missing route: "
                            f"order={oid} route_id={rid} last_destroy={last_d} last_repair={last_r}"
                        )

        if self._sw_debug_order_check:
            expected_total = int(getattr(self.ins, "orderNum", 0) or 0)
            if expected_total > 0:
                assigned = []
                for _, route in sol.routes.items():
                    assigned.extend(list(route.orderList))
                if len(assigned) != expected_total:
                    raise RuntimeError(f"[debug_order_check] assigned={len(assigned)} expected={expected_total}")
            _check_rco("before_removal", sol)

        t0 = time.perf_counter()
        removal_sol, removal_orders = destroy_op.do_removal(sol=sol.sol_copy(), ins=self.ins, removal_num=removal_num)
        t1 = time.perf_counter()
        self.destroy_time_total[destroy_id] += (t1 - t0)

        repair_op = self.repairOps[repair_id]

        if self._sw_debug_order_check:
            expected_total = int(getattr(self.ins, "orderNum", 0) or 0)
            if expected_total > 0:
                assigned = []
                for _, route in removal_sol.routes.items():
                    assigned.extend(list(route.orderList))

                if len(assigned) != (expected_total - removal_num) and destroy_op != RandomRouteRemoval:
                    raise RuntimeError(
                        f"[debug_order_check] after removal assigned={len(assigned)} expected={expected_total-removal_num}"
                    )
            _check_rco("after_removal", removal_sol)

        t2 = time.perf_counter()
        try:
            repair_sol, flag_repair_fail = repair_op.do_repair(
                sol=removal_sol.sol_copy(),
                ins=self.ins,
                unassign_orders=removal_orders,
            )
        except TypeError as exc:
            print(f"[debug_pd] TypeError in repair: destroy={destroy_id} repair={repair_id} msg={exc}")
            print(f"[debug_pd] removal_orders n={len(removal_orders)} sample={removal_orders[:10]}")
            self._debug_check_pd(sol, tag="before_removal")
            self._debug_check_pd(removal_sol, tag="after_removal")
            raise
        t3 = time.perf_counter()
        self.repair_time_total[repair_id] += (t3 - t2)

        if flag_repair_fail:

            repair_sol = sol.sol_copy()
        else:
            repair_sol, _ = compress_solution_fleets(repair_sol, self.ins)

        if self._sw_debug_order_check:
            _check_rco("after_repair", repair_sol)

        self._sw_sol_record.append(float(sol.totalCost))

        # Scale a worsening move by recent positive cost changes before applying annealing.
        raw_delta = float(repair_sol.totalCost - sol.totalCost)
        eps_rel = 1e-9
        eps_abs = 1e-6
        eps = max(eps_abs, eps_rel * max(1.0, abs(sol.totalCost), abs(repair_sol.totalCost)))

        flag_equal = False
        if flag_repair_fail:
            accept_by_SA = False
        elif abs(raw_delta) <= eps:
            accept_by_SA = True
            flag_equal = True
        else:
            if raw_delta > 0:
                self._pos_delta_hist.append(raw_delta)
            if len(self._pos_delta_hist) > 0:
                scale = float(np.median(self._pos_delta_hist))
            else:
                scale = max(1.0, abs(sol.totalCost) * 0.01)
            delta = raw_delta / max(scale, 1e-9)
            if delta <= 0.0:
                accept_by_SA = True
            else:
                p_acc = float(np.exp(-delta / max(self.sa_temp, 1e-9)))
                if not np.isfinite(p_acc):
                    p_acc = 0.0
                p_acc = float(min(1.0, max(0.0, p_acc)))
                accept_by_SA = (np.random.rand() < p_acc)

        # The incumbent and adaptive segment scores respond to the accepted candidate.
        if accept_by_SA:
            sol = repair_sol.sol_copy()
            if flag_equal:

                self._sw_no_improvement_count += 1
                self.no_improvement_attr = int(getattr(self, "no_improvement_attr", 0)) + 1
            else:
                self._sw_no_improvement_count = 0
                self.no_improvement_attr = 0

                if float(repair_sol.totalCost) < float(self.bestSol.totalCost) - 1e-12:
                    self._sw_in_local_times = 0
                    self.bestSol = repair_sol.sol_copy()
                    self.destroy_score[destroy_id] += self.rank_1
                    self.repair_score[repair_id] += self.rank_1
                else:
                    if float(repair_sol.totalCost) < prev_cur_cost - 1e-12:
                        self.destroy_score[destroy_id] += self.rank_2
                        self.repair_score[repair_id] += self.rank_2
                    else:
                        self.destroy_score[destroy_id] += self.rank_3
                        self.repair_score[repair_id] += self.rank_3

        else:

            sol = sol.sol_copy()
            self._sw_no_improvement_count += 1
            self.no_improvement_attr = int(getattr(self, "no_improvement_attr", 0)) + 1
            self.destroy_score[destroy_id] += self.rank_4
            self.repair_score[repair_id] += self.rank_4

        iter_elapsed = float(time.time() - t_start)
        record_runtime = float(self._sw_total_runtime + iter_elapsed)

        if self.records is not None:
            try:
                self.records.append_numeric_result(
                    iter_time=self._sw_cnt,
                    op_pair=(destroy_id, repair_id),
                    fleet_op='/',
                    cur_obj=float(repair_sol.totalCost),
                    cur_routes=repair_sol.routes,
                    sol_obj=float(sol.totalCost),
                    sol_routes=sol.routes,
                    best_obj=float(self.bestSol.totalCost),
                    best_routes=self.bestSol.routes,
                    removal_op_weights=self.destroy_weight.copy(),
                    removal_op_scores=self.destroy_score.copy(),
                    repair_op_weights=self.repair_weight.copy(),
                    repair_op_scores=self.repair_score.copy(),
                    fleet_op_weights=self.fleet_op_weight.copy(),
                    fleet_op_scores=self.fleet_op_score.copy(),
                    run_time=record_runtime,
                )
            except Exception:
                pass

        self._sw_total_runtime = record_runtime

        self._sw_iter_time += 1

        fleet_triggered = False
        accept_fleet = False
        if self.enable_fleet_ops and self._sw_no_improvement_count >= max_no_improve:
            fleet_triggered = True
            st_f = time.time()
            self._sw_cnt += 1
            self._budget_step = self._sw_cnt

            cur_sol = sol.sol_copy()
            fleet_op_id = self.select_fleet_op()
            self.fleet_op_select[fleet_op_id] += 1
            fleet_op = self.fleetOps[fleet_op_id]

            t4 = time.perf_counter()
            fleet_sol, fleet_fail = fleet_op.do_removal_and_insert(sol=cur_sol, ins=self.ins)
            t5 = time.perf_counter()
            self.fleet_time_total[fleet_op_id] += (t5 - t4)

            if fleet_fail:
                fleet_sol = self.bestSol.sol_copy()
            else:
                fleet_sol, _ = compress_solution_fleets(fleet_sol, self.ins)

            if not fleet_fail:
                delta_f = float(fleet_sol.totalCost - cur_sol.totalCost)
                if delta_f <= 0:
                    accept_fleet = True
                else:
                    p_f = float(np.exp(-delta_f / max(self.sa_temp, 1e-9)))
                    if not np.isfinite(p_f):
                        p_f = 0.0
                    p_f = float(min(1.0, max(0.0, p_f)))
                    accept_fleet = (np.random.rand() < p_f)

                self._since_fleet_steps = 0
                self._fleet_cool_left = self._fleet_cool_max
            else:
                accept_fleet = False

            if accept_fleet:
                sol = fleet_sol.sol_copy()
                self._sw_no_improvement_count = 0
                if float(fleet_sol.totalCost) < float(self.bestSol.totalCost) - 1e-12:
                    self.bestSol = fleet_sol.sol_copy()
                    self.fleet_op_score[fleet_op_id] += self.rank_1
                else:
                    self.fleet_op_score[fleet_op_id] += self.rank_2
            elif fleet_fail:
                sol = self.bestSol.sol_copy()
                self.fleet_op_score[fleet_op_id] += self.rank_4
            else:
                sol = self.bestSol.sol_copy()
                self.fleet_op_score[fleet_op_id] += self.rank_3

            self._sw_sol_record.append(float(fleet_sol.totalCost))

            if self.records is not None:
                try:
                    self.records.append_numeric_result(
                        self._sw_cnt,
                        op_pair='/',
                        fleet_op=fleet_op_id,
                        cur_obj=float(fleet_sol.totalCost),
                        cur_routes=fleet_sol.routes,
                        sol_obj=float(sol.totalCost),
                        sol_routes=sol.routes,
                        best_obj=float(self.bestSol.totalCost),
                        best_routes=self.bestSol.routes,
                        removal_op_weights=self.destroy_weight.copy(),
                        removal_op_scores=self.destroy_score.copy(),
                        repair_op_weights=self.repair_weight.copy(),
                        repair_op_scores=self.repair_score.copy(),
                        fleet_op_weights=self.fleet_op_weight.copy(),
                        fleet_op_scores=self.fleet_op_score.copy(),
                        run_time=float(self._sw_total_runtime),
                    )
                except Exception:
                    pass

            self._sw_total_runtime += float(time.time() - st_f)

        self._sw_sol = sol

        self._last_best_improved = 1.0 if float(self.bestSol.totalCost) < prev_best_cost - 1e-12 else 0.0
        self._last_current_accepted = 1.0 if (accept_by_SA or accept_fleet) else 0.0
        self._last_current_improved = 1.0 if float(sol.totalCost) < prev_cur_cost - 1e-12 else 0.0
        self._last_is_current_best = 1.0 if abs(float(sol.totalCost) - float(self.bestSol.totalCost)) <= 1e-9 else 0.0

        episode_done = False
        if self._sw_iter_time >= iter_times:
            if self._sw_verbose:
                print(f"destroy score: {self.destroy_score} | repair score: {self.repair_score}")
            self.update_weight()
            self._sw_epoch += 1
            self._sw_iter_time = 0
            if bool(ps.get("reset_epoch_stats", False)):
                self.reset_score()
            if self._sw_epoch >= epochs:
                self._sw_done = True
                episode_done = True

        info = {
            "epoch": int(self._sw_epoch),
            "iter_in_epoch": int(self._sw_iter_time),
            "cnt": int(self._sw_cnt),
            "destroy_id": int(destroy_id),
            "repair_id": int(repair_id),
            "fleet_triggered": bool(fleet_triggered),
            "accepted": bool(accept_by_SA),
            "repair_failed": bool(flag_repair_fail),
            "flag_equal": bool(flag_equal),
            "destroy_bucket": (None if destroy_bucket is None else int(destroy_bucket)),
            "removal_rate": float(removal_rate),
            "removal_num": int(removal_num),
            "sa_temp": float(self.sa_temp),
            "sol_cost": float(self._sw_sol.totalCost),
            "best_cost": float(self.bestSol.totalCost),
            "run_time": float(self._sw_total_runtime),
        }

        return self.get_state(self._sw_sol), episode_done, info
