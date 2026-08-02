# -*- coding: utf-8 -*-
# @Time     : 2025-01-24-16:55
#
# ======================================================
# ALNS (Adaptive Large Neighborhood Search)
#
# 目标：
#   - 保留原有 ALNS 模块化：destroy/repair 算子、SA 接受、权重更新
#   - fleet neighborhood 当前关闭；fleet size 已并入修复候选枚举和修复后压缩
#   - 删除旧版 DR-ALNS/PPO 相关逻辑（DRPPO、reward、finish_step、_ppo_cache 等）
#   - 增加 step-wise API：reset_search() + step_once()
#     便于外层用 SB3/Gym 来做预训练（把一次迭代当成 env.step）
#
# 兼容性：
#   - run_alns(ini_sol, para_settings, records) 仍保留，但内部改为调用 step_once()
# ======================================================

import itertools
import os
import time
from collections import deque
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

# ========== ALNS destroy operators ==========
from ALNS.OpsRemoval.RandomRemoval import RandomRemoval
from ALNS.OpsRemoval.ShawRemoval import ShawRemoval
from ALNS.OpsRemoval.WorstRemoval import WorstRemoval
from ALNS.OpsRemoval.RatioRemoval import RatioRemoval
from ALNS.OpsRemoval.RandomRouteRemoval import RandomRouteRemoval
from ALNS.OpsRemoval.DroneReductionBsaedRemoval import DroneReductionBasedRemoval

# ========== ALNS repair operators ==========
from ALNS.OpsRepair.GreedyRepair import GreedyRepair
from ALNS.OpsRepair.RegretRepair import RegretRepair
from ALNS.OpsRepair.EnergyRepair import EnergyRepair
from ALNS.OpsRepair.EnergyRegretRepair import EnergyRegretRepair
from ALNS.OpsRepair.SlacktimeRepair import SlackTimeRepair
from ALNS.OpsRepair.WaittimeRepair import WaitTimeRepair

# ========== Fleet neighborhood search ==========
from ALNS.FleetNeighbourSearch.ShortestRemovalAndGreedyInsert import ShortestRemovalAndGreedyInsert
from ALNS.FleetNeighbourSearch.CombinationRemovalAndRepair import CombinationRepair

# Project helpers
from Ins.common import *
from ALNS.BaseFiles.FleetCompression import compress_solution_fleets


ActionType = Union[None, Tuple[int, int], Tuple[int, int, Any], Tuple[int, int, Any, Any], np.ndarray, list]


class ALNS(object):
    """Adaptive Large Neighborhood Search."""

    # class-level defaults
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

        # operator lists (instance-level)
        # removalOps 和 repairOps 是当前真正参与 ALNS 轮盘选择的算子集合。
        self.removalOps = list(self.removalOps)
        self.repairOps = list(self.repairOps)
        # fleetOps 保留为兼容旧记录格式；enable_fleet_ops=False 时不会被触发。
        self.fleetOps = [ShortestRemovalAndGreedyInsert, CombinationRepair]

        # adaptive weights + statistics
        # 每类算子都有：当前权重、当前 segment 内选择次数、当前 segment 内累计得分、历史统计。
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

        # weight update hyper-params
        # rho 控制新 segment 平均得分进入权重的比例；越大越快响应近期表现。
        self.rho = 0.4
        self.phi = 0.9

        # removal rate range
        # 主循环每轮在该范围内采样破坏比例，再换算成 removal_num。
        self.removalRateMax = 0.1
        self.removalRateMin = 0.02

        # scoring rules
        # 四类标准 ALNS 奖励：
        # rank_1 新全局最优；rank_2 优于当前解；rank_3 被接受但未改善当前；rank_4 被拒绝。
        self.rank_1 = 5.0
        self.rank_2 = 1.0
        self.rank_3 = 0.05
        self.rank_4 = -0.15
        # 标准 ALNS 四类奖励：new best / better current / accepted / rejected。
        # repair fail 和 local-search 额外惩罚已关闭，保留为普通 reject 口径。

        # runtime stats
        self.iterTimes = 0
        self.total_run_time = 0.0

        # SA temperature
        # 当前温度作用在“归一化后的成本差”上，不直接作用于原始 objective delta。
        self.sa_temp = 1.0

        # fleet cooldown
        # fleet neighborhood 已关闭；这些字段仅用于兼容旧 state/record，不参与当前主线搜索。
        self.enable_fleet_ops = False
        self._since_fleet_steps = 10**9
        self._fleet_cool_left = 0
        self._fleet_cool_max = 300

        # profiling
        self.destroy_time_total = np.zeros(len(self.removalOps))
        self.repair_time_total = np.zeros(len(self.repairOps))
        self.fleet_time_total = np.zeros(len(self.fleetOps))

        # random baseline hook
        self.use_random_ops = False

        # internal: SA scaling
        self._pos_delta_hist = deque(maxlen=200)

    # ============================================================
    # Operator selection
    # ============================================================

    def select_destroy(self) -> int:
        # 轮盘赌选择：权重越大，被选中的概率越高。
        if getattr(self, "use_random_ops", False):
            return int(np.random.randint(len(self.removalOps)))
        w = self.destroy_weight
        cdf = (w / max(1e-12, float(np.sum(w)))).cumsum()
        cdf -= np.random.rand()
        return int(list(cdf > 0).index(True))

    def select_repair(self) -> int:
        # repair 算子与 destroy 算子独立选择，权重分别更新。
        if getattr(self, "use_random_ops", False):
            return int(np.random.randint(len(self.repairOps)))
        w = self.repair_weight
        cdf = (w / max(1e-12, float(np.sum(w)))).cumsum()
        cdf -= np.random.rand()
        return int(list(cdf > 0).index(True))

    def select_fleet_op(self) -> int:
        # 原代码里 fleet 触发次数少，直接随机
        return int(np.random.randint(len(self.fleetOps)))

    def reset_score(self):
        self.destroy_select = np.zeros(len(self.removalOps))
        self.destroy_score = np.zeros(len(self.removalOps))
        self.repair_select = np.zeros(len(self.repairOps))
        self.repair_score = np.zeros(len(self.repairOps))
        self.fleet_op_select = np.zeros(len(self.fleetOps))
        self.fleet_op_score = np.zeros(len(self.fleetOps))

    def update_weight(self):
        # segment 末更新权重：
        # 新权重 = (1-rho)*旧权重 + rho*(该 segment 平均得分)。
        # 这比逐轮更新更接近 Segmented Roulette Wheel。
        # destroy
        for i in range(self.destroy_weight.shape[0]):
            if self.destroy_select[i] > 0:
                self.destroy_weight[i] = self.destroy_weight[i] * (1 - self.rho) + \
                    self.rho * self.destroy_score[i] / self.destroy_select[i]
            else:
                self.destroy_weight[i] = self.destroy_weight[i] * (1 - self.rho)

        # repair
        for i in range(self.repair_weight.shape[0]):
            if self.repair_select[i] > 0:
                self.repair_weight[i] = self.repair_weight[i] * (1 - self.rho) + \
                    self.rho * self.repair_score[i] / self.repair_select[i]
            else:
                self.repair_weight[i] = self.repair_weight[i] * (1 - self.rho)

        # fleet
        for i in range(self.fleet_op_weight.shape[0]):
            if self.fleet_op_select[i] > 0:
                self.fleet_op_weight[i] = self.fleet_op_weight[i] * (1 - self.rho) + \
                    self.rho * self.fleet_op_score[i] / self.fleet_op_select[i]
            else:
                self.fleet_op_weight[i] = self.fleet_op_weight[i] * (1 - self.rho)

        # history
        self.destroy_history_select += self.destroy_select
        self.destroy_history_score += self.destroy_score
        self.repair_history_select += self.repair_select
        self.repair_history_score += self.repair_score
        self.fleet_op_history_select += self.fleet_op_select
        self.fleet_op_history_score += self.fleet_op_score

    # ============================================================
    # Optional feature extractor (useful for SB3 obs)
    # ============================================================

    def _compute_env_state(self, sol) -> Dict[str, float]:
        """Compute extra environment features (tw_tight, fleet_Ue, peak_Lhat).

        这是你原来的实现，保留。若实例缺字段会 assert，便于尽早暴露数据问题。
        """
        assert hasattr(sol, "routes") and len(sol.routes) > 0, "sol.routes is empty"
        routes = list(sol.routes.values())
        active = [r for r in routes if len(r.orderList) > 0]
        assert len(active) > 0, "no active route with orders"

        # energy utilization
        E_sum = 0.0
        for r in active:
            assert hasattr(r, "energyList") and len(r.energyList) > 0, "route missing energyList"
            E_sum += float(r.energyList[-1])
        B = self.ins.para.B
        fleet_Ue = E_sum / (B * len(active))
        fleet_Ue = float(min(1.5, max(0.0, fleet_Ue)))

        # load utilization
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

        # time window tightness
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
            # 留着方便你排查，不影响 vec_state
            "cur_cost": cur_cost,
            "best_cost": best_cost,
            "progress": float(progress),
        }

        st.update(self._compute_env_state(sol))
        return st

    # ============================================================
    # Step-wise API
    # ============================================================

    @staticmethod
    def _as_float_or_int(x: Any) -> Any:
        if isinstance(x, (np.floating, float)):
            return float(x)
        if isinstance(x, (np.integer, int)):
            return int(x)
        return x

    def rate_from_bin(self, q_bin: int, num_bins: int) -> float:
        """Map discrete bin -> removal_rate in [removalRateMin, removalRateMax]."""
        num_bins = int(max(2, num_bins))
        q_bin = int(np.clip(q_bin, 0, num_bins - 1))
        t = float(q_bin) / float(num_bins - 1)
        return float(self.removalRateMin + (self.removalRateMax - self.removalRateMin) * t)

    def rate_to_bin(self, removal_rate: float, num_bins: int) -> int:
        """Map removal_rate back to a discrete bucket id in [0, num_bins-1]."""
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
        """Initialize a search trajectory (like env.reset)."""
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

        # epoch-local stats: optional
        if bool(self._sw_para.get("reset_epoch_stats", False)):
            self.reset_score()

        # search states
        self._sw_sol_record = []
        self._sw_epoch = 0
        self._sw_iter_time = 0
        self._sw_cnt = 0
        self._sw_total_runtime = 0.0
        self._sw_no_improvement_count = 0
        self._sw_in_local_times = 0
        self.no_improvement_attr = 0

        self._max_budget = int(self._sw_para.get("epochs", 1)) * int(self._sw_para.get("iter_times", 1))

        # fleet cooldown
        self._since_fleet_steps = 10**9
        self._fleet_cool_left = 0

        # init solution
        self._sw_sol = ini_sol.sol_copy()
        # 初始解也先压缩 fleet，避免 savings 解中遗留过大的编队规模。
        self._sw_sol, _ = compress_solution_fleets(self._sw_sol, self.ins)
        self.bestSol = self._sw_sol.sol_copy()

        # SA temp init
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
        """Run exactly one ALNS iteration (destroy+repair+SA accept), optionally triggering fleet.

        action:
          - None: use roulette selection (destroy_id, repair_id)
          - (destroy_id, repair_id)
          - (destroy_id, repair_id, removal_rate_or_qbin)
          - (destroy_id, repair_id, removal_rate_or_qbin, sa_temp_or_Tbin)

        Returns:
          state_next: dict
          done: bool (episode end = epoch end)
          info: dict
        """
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

        # one iteration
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

        # parse action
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
            destroy_id = int(action[0])
            repair_id = int(action[1])
            if len(action) >= 3:
                third = self._as_float_or_int(action[2])
            if len(action) >= 4:
                fourth = self._as_float_or_int(action[3])

        # stats: selected
        self._last_destroy_id = int(destroy_id)
        self._last_repair_id = int(repair_id)
        self.destroy_select[destroy_id] += 1
        self.repair_select[repair_id] += 1

        # removal_rate
        # action=None 时随机采样破坏比例；如果外部给第三维 action，则可指定比例桶或连续比例。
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

        # Bucket stats for DR/ALNS/RANDOM: accumulate in-memory, dump only at final excel export.
        if destroy_bucket is None:
            num_bins = int(ps.get("num_rate_bins", 10))
            destroy_bucket = int(self.rate_to_bin(removal_rate, num_bins))
        if self.records is not None:
            try:
                self.records.append_destroy_bucket(destroy_bucket)
            except Exception:
                pass

        # SA temp
        # 默认按总预算线性降温；如果外部给第四维 action，则可指定温度桶或连续温度。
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

        # destroy
        # 破坏阶段只负责从完整解中移除订单，形成部分解和待修复订单列表。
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

        # repair
        # 修复阶段把 removal_orders 重新插入。当前所有 repair 都通过 fleet-aware 候选枚举保证可行性。
        repair_op = self.repairOps[repair_id]

        if self._sw_debug_order_check:
            expected_total = int(getattr(self.ins, "orderNum", 0) or 0)
            if expected_total > 0:
                assigned = []
                for _, route in removal_sol.routes.items():
                    assigned.extend(list(route.orderList))
                # allow RandomRouteRemoval special case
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
            # repair fail 不再作为单独奖励类别处理：
            # 候选解退回当前解，后续按普通 reject 记录，避免特殊惩罚影响权重。
            repair_sol = sol.sol_copy()
        else:
            repair_sol, _ = compress_solution_fleets(repair_sol, self.ins)

        if self._sw_debug_order_check:
            _check_rco("after_repair", repair_sol)

        # keep legacy: record pre-destroy cost
        self._sw_sol_record.append(float(sol.totalCost))

        # SA accept (robust scaling)
        # 为避免不同实例/参数下成本尺度变化过大，先用历史正 delta 的中位数归一化。
        # 因此 sa_T0/sa_Tmin 是归一化尺度上的温度，不是原始成本差的温度。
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

        # update current / best / score
        # 按候选结果给本轮 destroy/repair 同时记分，segment 末统一更新权重。
        if accept_by_SA:
            sol = repair_sol.sol_copy()
            if flag_equal:
                # accepted but equal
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
            # reject，包括 repair fail：保留当前解，不再跳回 best。
            sol = sol.sol_copy()  # keep original
            self._sw_no_improvement_count += 1
            self.no_improvement_attr = int(getattr(self, "no_improvement_attr", 0)) + 1
            self.destroy_score[destroy_id] += self.rank_4
            self.repair_score[repair_id] += self.rank_4

        # 当前迭代的运行时间先落表，避免 Excel 中 run_time 滞后一轮。
        iter_elapsed = float(time.time() - t_start)
        record_runtime = float(self._sw_total_runtime + iter_elapsed)

        # record to Records (optional)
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

        # time
        self._sw_total_runtime = record_runtime

        # iter in epoch
        self._sw_iter_time += 1

        # fleet trigger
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

        # commit
        self._sw_sol = sol

        self._last_best_improved = 1.0 if float(self.bestSol.totalCost) < prev_best_cost - 1e-12 else 0.0
        self._last_current_accepted = 1.0 if (accept_by_SA or accept_fleet) else 0.0
        self._last_current_improved = 1.0 if float(sol.totalCost) < prev_cur_cost - 1e-12 else 0.0
        self._last_is_current_best = 1.0 if abs(float(sol.totalCost) - float(self.bestSol.totalCost)) <= 1e-9 else 0.0

        # epoch boundary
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

    # ============================================================
    # Legacy runner (kept)
    # ============================================================

    def run_alns(self, ini_sol, para_settings, records):
        """Compatibility wrapper: run the full ALNS loop."""
        self.reset_search(ini_sol=ini_sol, para_settings=para_settings, records=records, reset_weights=False)

        # In your original implementation, there are MANY print() calls.
        # 这里默认仅在 verbose=True 时输出。
        if bool(para_settings.get("verbose", False)):
            print("*" * 100)

        done = False
        while not done:
            _, done, _info = self.step_once(action=None)

        self.total_run_time = float(getattr(self, "_sw_total_runtime", 0.0))

        if bool(para_settings.get("verbose", False)):
            print("*" * 50, "final solution", "*" * 50)
            print(f"Total Cost = {self.bestSol.totalCost} \n routes: {self.bestSol.routes}")

        return self.bestSol

    # some scripts monkey-patch this; keep a safe default
    def plot_episode_reward(self, *args, **kwargs):
        return None
