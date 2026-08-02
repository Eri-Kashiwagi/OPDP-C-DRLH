# -*- coding: utf-8 -*-
# @Time     : 2025-10-19-18:35
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
from collections import defaultdict
from copy import deepcopy
from math import ceil

from Ins.common import *                   # 需提供：calc_energy 等
from ALNS.BaseFiles.Route import Route
from Ins.Instance import Instance


# ----------------------------- 内部结构 -----------------------------
@dataclass
class _Label:
    """
    单路线 Label-Setting 标签结构体。
    说明：在标签中保存了用于动态规划状态的关键信息。
    字段含义：
      - cost: 累计的距离相关成本（distance * c2），固定成本 c1 * fleetSize 在终态计算
      - time: 当前时间（到达并完成服务后的时刻，含等待）
      - load: 当前载重，用于判断是否需要扩编 fleet
      - energy: 累计能耗，用于检查能耗约束
      - last_v: 当前位于的顶点（全局编号）
      - fsize: 当前编队规模（允许在扩展时单调增大）
      - prev_key / prev_v: 回溯用的父状态指针，用于最终构造最优路径序列
    """
    cost: float        # 已累计的“距离成本”（∑ distance * c2），不含固定成本 c1*fleet
    time: float        # 当前服务完成时刻（已考虑等待）
    load: float        # 当前载重
    energy: float      # 当前累计能耗
    last_v: int        # 当前所在顶点
    fsize: int         # 当前编队规模（仅允许单调增大）
    prev_key: Optional[Tuple[int, int, int, int]]  # 上一状态键
    prev_v: Optional[int]                           # 上一步选择的 next_v


def _vp(local_idx: int, local2global: Dict[int, int]) -> int:
    """
    将局部订单索引映射为全局的 pickup 顶点编号。
    约定：全局顶点编号中，0 为仓库起点，之后为 pickup vertex，delivery 在 pickup 后偏移。
    返回值为全局 pickup 顶点编号。
    """
    oid = local2global[local_idx]
    return oid + 1


def _vd(local_idx: int, local2global: Dict[int, int], n_total_orders: int) -> int:
    """
    将局部订单索引映射为全局的 delivery 顶点编号。
    注意：delivery 全局编号 = pickup 偏移 + n_total_orders
    """
    oid = local2global[local_idx]
    return oid + n_total_orders + 1


def _dominates(a: _Label, b: _Label) -> bool:
    """
    标签支配判定：a 相对 b 在 cost/time/load/energy 四个维度都不劣，且至少一维严格更优。
    在状态桶内做删档（dominance pruning）使用。
    """
    return (a.cost <= b.cost and a.time <= b.time and
            a.load <= b.load and a.energy <= b.energy and
            (a.cost < b.cost or a.time < b.time or
             a.load < b.load or a.energy < b.energy))


# ----------------------------- 算子主体 -----------------------------
class FleetLabelingLS(object):
    """
    单路线 Label-Setting 最优序 + 按需扩编（仅在“载重不可行”时允许增大 fleetSize）。
    目标：min( 距离成本 + c1 * fleetSize )，约束：P→D、时间窗、载重、能量。
    """

    def __repr__(self):
        return 'ALNS Fleet op: Label-Setting with Auto Fleet'

    @staticmethod
    def optimize_single_route(route: Route,
                              ins: Instance,
                              f_lb: int = 1,
                              f_ub: Optional[int] = None,
                              max_labels_per_state: int = 64):
        """
        对【单条路线】在“固定订单集合”的前提下，搜索“访问顺序 + 按需扩编”，求最小总花费。
        - 仅在“载重不可行”时按需增大 fleet（单调）；时间窗与能量不触发扩编。
        - 返回： (best_route, improved_flag)
        """
        # ---------------- 参数与基线 ----------------
        orders: List[int] = route.orderList[:]  # 当前路径的全局订单ID列表（深拷贝以防修改）
        if len(orders) == 0:
            return route, False

        n_loc = len(orders)                  # 局部订单数
        N_tot = ins.orderNum                  # 实例中订单总数（全局）
        # 注意：全局顶点编号范围假定为 [0, ins.vertexNum-1]
        # depot_s 和 depot_e 分别表示起点与终点（仓库）全局顶点编号
        depot_s, depot_e = 0, ins.vertexNum - 1
        c1, c2 = ins.para.c_1, ins.para.c_2
        B, Q = ins.para.B, ins.para.single_Q

        # fleet 下界/上界
        f_lb = max(1, int(f_lb))
        if f_ub is None:
            f_ub = max(f_lb, int(getattr(ins.para, 'droneMaxGroup', route.fleetSize)))
        f0 = max(f_lb, int(route.fleetSize))  # 初始编队规模至少为当前路的 fleetSize

        # 局部索引 <-> 全局订单ID 映射，以及局部索引对应的全局 pickup/delivery 顶点编号
        local2global = {i: orders[i] for i in range(n_loc)}
        Pv = {i: _vp(i, local2global) for i in range(n_loc)}
        Dv = {i: _vd(i, local2global, N_tot) for i in range(n_loc)}

        # 初始标签（起点在 depot_s，时间/负载/能耗/成本均为 0）
        start = _Label(cost=0.0, time=0.0, load=0.0, energy=0.0,
                       last_v=depot_s, fsize=f0, prev_key=None, prev_v=None)

        # 状态桶：(maskP, maskD, last_v, fsize) -> List[_Label]
        labels: Dict[Tuple[int, int, int, int], List[_Label]] = defaultdict(list)
        key0 = (0, 0, depot_s, f0)
        labels[key0] = [start]

        # 父链映射（key -> (prev_key, prev_v)）用于最终回溯
        parents: Dict[Tuple[int, int, int, int], Tuple[Optional[Tuple[int, int, int, int]], Optional[int]]] = {}

        # ---------------- 内部扩展函数 ----------------
        def _extend(L: _Label, next_v: int) -> Optional[_Label]:
            """
            从 L 扩展到 next_v；若仅因“载重”不可行，则按需增大 fsize 后再判可行。
            返回新的标签或 None（不可行）。
            """
            arc = ins.graph.arcDict.get((L.last_v, next_v), None)
            if arc is None or getattr(arc, 'adj', 1) == 0:
                return None

            # 时间推进（含等待）
            vtx = ins.graph.vertexDict[next_v]
            arrive = L.time + arc.travelTime
            if arrive > vtx.dueTime + 1e-9:
                return None
            serve = vtx.readyTime if arrive <= vtx.readyTime else arrive

            # 载重推进 + 按需扩编（仅在载重不满足时考虑扩编）
            demand = vtx.demand
            nxt_load = L.load + demand
            f_try = L.fsize
            if nxt_load > f_try * Q + 1e-9:
                need = ceil(nxt_load / Q)
                if need > f_ub:
                    return None
                f_try = max(f_try, need)
            if nxt_load < -1e-9:
                return None

            # 能量推进（按 f_try 校验，能量超限不允许）
            dE = calc_energy(ins=ins, fleet_size=f_try, cur_load=L.load, tra_time=arc.travelTime)
            nxt_energy = L.energy + dE
            if nxt_energy > B + 1e-9:
                return None

            # 成本推进（此处仅加 distance*c2；固定成本 c1*fsize 在回到终点时计算）
            nxt_cost = L.cost + arc.distance * c2

            # 返回新的标签（prev_key/prev_v 由主循环设置，便于回溯）
            return _Label(cost=nxt_cost, time=serve, load=nxt_load, energy=nxt_energy,
                          last_v=next_v, fsize=f_try, prev_key=None, prev_v=L.last_v)

        # ---------------- 主循环：逐层放置 2n 个顶点 ----------------
        # 状态键 key = (maskP, maskD, last_v, fsize)
        for placed in range(0, 2 * n_loc):
            new_labels: Dict[Tuple[int, int, int, int], List[_Label]] = defaultdict(list)

            for (mP, mD, last_v, fsz), bucket in labels.items():
                # 候选 next：未取的 P；已取未送的 D
                cands: List[Tuple[int, int, int]] = []   # (next_v, li, typ) typ: 0=P, 1=D
                for i in range(n_loc):
                    if not ((mP >> i) & 1):
                        cands.append((Pv[i], i, 0))
                for i in range(n_loc):
                    if ((mP >> i) & 1) and not ((mD >> i) & 1):
                        cands.append((Dv[i], i, 1))
                if not cands:
                    continue

                # 桶内删档（dominance pruning），保持非被支配的标签
                kept: List[_Label] = []
                for L in bucket:
                    dominated = False
                    for K in kept:
                        if _dominates(K, L):
                            dominated = True
                            break
                    if dominated:
                        continue
                    kept = [K for K in kept if not _dominates(L, K)]
                    kept.append(L)
                    if len(kept) > max_labels_per_state:
                        kept.sort(key=lambda x: (x.cost, x.time))
                        kept = kept[:max_labels_per_state]
                bucket = kept

                # 扩展每个标签到每个候选顶点
                for L in bucket:
                    for next_v, li, typ in cands:
                        # 如果是 delivery，必须保证其对应的 pickup 已经被访问（mP 中有位）
                        if typ == 1 and not ((mP >> li) & 1):
                            continue
                        NL = _extend(L, next_v)
                        if NL is None:
                            continue

                        nmP, nmD = mP, mD
                        if typ == 0:
                            nmP |= (1 << li)
                        else:
                            nmD |= (1 << li)

                        # 新状态键和回溯信息
                        new_key = (nmP, nmD, NL.last_v, NL.fsize)
                        NL.prev_key = (mP, mD, L.last_v, L.fsize)
                        NL.prev_v = next_v

                        # 插入并删档：如果已有标签支配新标签则丢弃；否则加入并替换被新标签支配的
                        bucket2 = new_labels[new_key]
                        dominated = False
                        survivors: List[_Label] = []
                        for K in bucket2:
                            if _dominates(K, NL):
                                dominated = True
                                break
                            if not _dominates(NL, K):
                                survivors.append(K)
                        if not dominated:
                            survivors.append(NL)
                            if len(survivors) > max_labels_per_state:
                                survivors.sort(key=lambda x: (x.cost, x.time))
                                survivors = survivors[:max_labels_per_state]
                            new_labels[new_key] = survivors
                            # 维护 parents 映射以便回溯（记录 parent key 与本次选择的顶点）
                            parents[new_key] = (NL.prev_key, NL.prev_v)

            labels = new_labels
            if not labels:
                break

        # ---------------- 收尾：回终点仓库，选择最优 ----------------
        all1 = (1 << n_loc) - 1
        best_key = None
        best_label = None
        best_total_cost = route.routeCost   # 仅严格更优才替换

        for (mP, mD, last_v, fsz), bucket in labels.items():
            # 采集完整覆盖所有 pickup 和 delivery 的状态
            if mP != all1 or mD != all1:
                continue
            arc = ins.graph.arcDict.get((last_v, depot_e), None)
            if arc is None or getattr(arc, 'adj', 1) == 0:
                continue

            v_end = ins.graph.vertexDict[depot_e]
            for L in bucket:
                arrive = L.time + arc.travelTime
                if arrive > v_end.dueTime + 1e-9:
                    continue
                serve = v_end.readyTime if arrive <= v_end.readyTime else arrive

                dE = calc_energy(ins=ins, fleet_size=L.fsize, cur_load=L.load, tra_time=arc.travelTime)
                if L.energy + dE > B + 1e-9:
                    continue

                dist_cost = L.cost + arc.distance * c2
                total_cost = dist_cost + c1 * L.fsize

                # 仅当严格更优时更新最优解（避免等值替换带来的非确定性）
                if total_cost + 1e-12 < best_total_cost:
                    best_total_cost = total_cost
                    best_key = (mP, mD, depot_e, L.fsize)
                    best_label = _Label(cost=dist_cost, time=serve, load=L.load,
                                        energy=L.energy + dE, last_v=depot_e, fsize=L.fsize,
                                        prev_key=(mP, mD, last_v, L.fsize), prev_v=depot_e)
                    # 记录 parents 链的起点信息
                    parents[best_key] = (best_label.prev_key, best_label.prev_v)
                    parents[(mP, mD, last_v, L.fsize)] = (L.prev_key, L.prev_v)

        if best_key is None:
            # 没有比原始 route 更优或不可行，返回原路。
            return route, False

        # ---------------- 回溯构造最优顶点序列 ----------------
        seq: List[int] = [depot_e]
        cur_key = parents[best_key][0]
        cur_v = parents[best_key][1]
        # parents 映射保存了 key -> (prev_key, prev_v)，不断回溯直到 None
        while cur_key is not None:
            seq.append(cur_v)
            cur_key, cur_v = parents.get(cur_key, (None, None))
        seq.append(depot_s)
        seq.reverse()  # 得到 [depot_s, ..., depot_e]

        # ---------------- 生成并返回最优 Route ----------------
        best_r = Route()
        best_r.initial_info()
        best_r.routeID = route.routeID
        best_r.fleetSize = best_key[3]   # 末态的编队规模
        best_r.input_and_calc_info_by_route(ins=ins,
                                            fleet_size=best_r.fleetSize,
                                            route_list=seq,
                                            order_list=orders)
        return best_r, True
# -*- coding: utf-8 -*-
# @Time     : 2025-10-19-18:35
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
from collections import defaultdict
from copy import deepcopy
from math import ceil

from Ins.common import *                   # 需提供：calc_energy 等
from ALNS.BaseFiles.Route import Route
from Ins.Instance import Instance


# ----------------------------- 内部结构 -----------------------------
@dataclass
class _Label:
    """ 单路线 Label-Setting 标签（允许在扩展时按需增大 fleetSize） """
    cost: float        # 已累计的“距离成本”（∑ distance * c2），不含固定成本 c1*fleet
    time: float        # 当前服务完成时刻（已考虑等待）
    load: float        # 当前载重
    energy: float      # 当前累计能耗
    last_v: int        # 当前所在顶点
    fsize: int         # 当前编队规模（仅允许单调增大）
    prev_key: Optional[Tuple[int, int, int, int]]  # 上一状态键
    prev_v: Optional[int]                           # 上一步选择的 next_v


def _vp(local_idx: int, local2global: Dict[int, int]) -> int:
    """ pickup 顶点号（全局） """
    oid = local2global[local_idx]
    return oid + 1


def _vd(local_idx: int, local2global: Dict[int, int], n_total_orders: int) -> int:
    """ delivery 顶点号（全局） """
    oid = local2global[local_idx]
    return oid + n_total_orders + 1


def _dominates(a: _Label, b: _Label) -> bool:
    """ 标签支配：a 相对 b 非劣且至少一处严格更优（同一状态桶内使用） """
    return (a.cost <= b.cost and a.time <= b.time and
            a.load <= b.load and a.energy <= b.energy and
            (a.cost < b.cost or a.time < b.time or
             a.load < b.load or a.energy < b.energy))


# ----------------------------- 算子主体 -----------------------------
class FleetLabelingLS(object):
    """
    单路线 Label-Setting 最优序 + 按需扩编（仅在“载重不可行”时允许增大 fleetSize）。
    目标：min( 距离成本 + c1 * fleetSize )，约束：P→D、时间窗、载重、能量。
    """

    def __repr__(self):
        return 'ALNS Fleet op: Label-Setting with Auto Fleet'

    @staticmethod
    def optimize_single_route(route: Route,
                              ins: Instance,
                              f_lb: int = 1,
                              f_ub: Optional[int] = None,
                              max_labels_per_state: int = 64):
        """
        对【单条路线】在“固定订单集合”的前提下，搜索“访问顺序 + 按需扩编”，求最小总花费。
        - 仅在“载重不可行”时按需增大 fleet（单调）；时间窗与能量不触发扩编。
        - 返回： (best_route, improved_flag)
        """
        # ---------------- 参数与基线 ----------------
        orders: List[int] = route.orderList[:]
        if len(orders) == 0:
            return route, False

        n_loc = len(orders)
        N_tot = ins.orderNum
        depot_s, depot_e = 0, ins.vertexNum
        c1, c2 = ins.para.c_1, ins.para.c_2
        B, Q = ins.para.B, ins.para.single_Q

        f_lb = max(1, int(f_lb))
        if f_ub is None:
            f_ub = max(f_lb, int(getattr(ins.para, 'droneMaxGroup', route.fleetSize)))
        f0 = max(f_lb, int(route.fleetSize))

        # 建立局部索引 <-> 全局订单ID
        local2global = {i: orders[i] for i in range(n_loc)}
        Pv = {i: _vp(i, local2global) for i in range(n_loc)}
        Dv = {i: _vd(i, local2global, N_tot) for i in range(n_loc)}

        # 初始标签
        start = _Label(cost=0.0, time=0.0, load=0.0, energy=0.0,
                       last_v=depot_s, fsize=f0, prev_key=None, prev_v=None)

        # 状态桶：(maskP, maskD, last_v, fsize) -> List[_Label]
        labels: Dict[Tuple[int, int, int, int], List[_Label]] = defaultdict(list)
        key0 = (0, 0, depot_s, f0)
        labels[key0] = [start]

        # ---------------- 内部扩展函数 ----------------
        def _extend(L: _Label, next_v: int) -> Optional[_Label]:
            """ 从 L 扩展到 next_v；若仅因“载重”不可行，则最小化增大 fsize 后再判可行。 """
            arc = ins.graph.arcDict.get((L.last_v, next_v), None)
            if arc is None or getattr(arc, 'adj', 1) == 0:
                return None

            # 时间推进（带等待）
            vtx = ins.graph.vertexDict[next_v]
            arrive = L.time + arc.travelTime
            if arrive > vtx.dueTime + 1e-9:
                return None
            serve = vtx.readyTime if arrive <= vtx.readyTime else arrive

            # 载重推进 + 按需扩编
            demand = vtx.demand
            nxt_load = L.load + demand
            f_try = L.fsize
            if nxt_load > f_try * Q + 1e-9:
                need = ceil(nxt_load / Q)
                if need > f_ub:
                    return None
                f_try = max(f_try, need)   # 仅在此处允许单调增大
            if nxt_load < -1e-9:
                return None

            # 能量推进（不触发扩编；按 f_try 校验）
            dE = calc_energy(ins=ins, fleet_size=f_try, cur_load=L.load, tra_time=arc.travelTime)
            nxt_energy = L.energy + dE
            if nxt_energy > B + 1e-9:
                return None

            # 成本推进（仅距离 * c2，固定成本末尾统一加）
            nxt_cost = L.cost + arc.distance * c2

            return _Label(cost=nxt_cost, time=serve, load=nxt_load, energy=nxt_energy,
                          last_v=next_v, fsize=f_try, prev_key=None, prev_v=L.last_v)

        # ---------------- 主循环：逐层放置 2n 个顶点 ----------------
        for placed in range(0, 2 * n_loc):
            new_labels: Dict[Tuple[int, int, int, int], List[_Label]] = defaultdict(list)

            for (mP, mD, last_v, fsz), bucket in labels.items():
                # 候选 next：未取的 P；已取未送的 D
                cands: List[Tuple[int, int, int]] = []   # (next_v, li, typ) typ: 0=P, 1=D
                for i in range(n_loc):
                    if not ((mP >> i) & 1):
                        cands.append((Pv[i], i, 0))
                for i in range(n_loc):
                    if ((mP >> i) & 1) and not ((mD >> i) & 1):
                        cands.append((Dv[i], i, 1))
                if not cands:
                    continue

                # 桶内先做一次删档
                kept: List[_Label] = []
                for L in bucket:
                    dominated = False
                    for K in kept:
                        if _dominates(K, L):
                            dominated = True
                            break
                    if dominated:
                        continue
                    kept = [K for K in kept if not _dominates(L, K)]
                    kept.append(L)
                    if len(kept) > max_labels_per_state:
                        kept.sort(key=lambda x: (x.cost, x.time))
                        kept = kept[:max_labels_per_state]
                bucket = kept

                # 扩展
                for L in bucket:
                    for next_v, li, typ in cands:
                        if typ == 1 and not ((mP >> li) & 1):
                            continue
                        NL = _extend(L, next_v)
                        if NL is None:
                            continue

                        nmP, nmD = mP, mD
                        if typ == 0:
                            nmP |= (1 << li)
                        else:
                            nmD |= (1 << li)

                        new_key = (nmP, nmD, NL.last_v, NL.fsize)
                        NL.prev_key = (mP, mD, L.last_v, L.fsize)
                        NL.prev_v = next_v

                        # 插入并删档
                        bucket2 = new_labels[new_key]
                        dominated = False
                        survivors: List[_Label] = []
                        for K in bucket2:
                            if _dominates(K, NL):
                                dominated = True
                                break
                            if not _dominates(NL, K):
                                survivors.append(K)
                        if not dominated:
                            survivors.append(NL)
                            if len(survivors) > max_labels_per_state:
                                survivors.sort(key=lambda x: (x.cost, x.time))
                                survivors = survivors[:max_labels_per_state]
                            new_labels[new_key] = survivors

            labels = new_labels
            if not labels:
                break

        # ---------------- 收尾：回终点仓库，选择最优 ----------------
        all1 = (1 << n_loc) - 1
        best_key = None
        best_label = None
        best_total_cost = route.routeCost   # 仅严格更优才替换
        parents: Dict[Tuple[int, int, int, int], Tuple[Optional[Tuple[int, int, int, int]], Optional[int]]] = {}

        for (mP, mD, last_v, fsz), bucket in labels.items():
            if mP != all1 or mD != all1:
                continue
            arc = ins.graph.arcDict.get((last_v, depot_e), None)
            if arc is None or getattr(arc, 'adj', 1) == 0:
                continue

            v_end = ins.graph.vertexDict[depot_e]
            for L in bucket:
                arrive = L.time + arc.travelTime
                if arrive > v_end.dueTime + 1e-9:
                    continue
                serve = v_end.readyTime if arrive <= v_end.readyTime else arrive

                dE = calc_energy(ins=ins, fleet_size=L.fsize, cur_load=L.load, tra_time=arc.travelTime)
                if L.energy + dE > B + 1e-9:
                    continue

                dist_cost = L.cost + arc.distance * c2
                total_cost = dist_cost + c1 * L.fsize

                if total_cost + 1e-12 < best_total_cost:
                    best_total_cost = total_cost
                    best_key = (mP, mD, depot_e, L.fsize)
                    best_label = _Label(cost=dist_cost, time=serve, load=L.load,
                                        energy=L.energy + dE, last_v=depot_e, fsize=L.fsize,
                                        prev_key=(mP, mD, last_v, L.fsize), prev_v=depot_e)
                    parents[best_key] = (best_label.prev_key, best_label.prev_v)
                    parents[(mP, mD, last_v, L.fsize)] = (L.prev_key, L.prev_v)

        if best_key is None:
            return route, False

        # ---------------- 回溯构造最优顶点序列 ----------------
        seq: List[int] = [depot_e]
        cur_key = parents[best_key][0]
        cur_v = parents[best_key][1]
        while cur_key is not None:
            seq.append(cur_v)
            cur_key, cur_v = parents.get(cur_key, (None, None))
        seq.append(depot_s)
        seq.reverse()  # [0, ..., depot_e]

        # ---------------- 生成并返回最优 Route ----------------
        best_r = Route()
        best_r.initial_info()
        best_r.routeID = route.routeID
        best_r.fleetSize = best_key[3]   # 末态的编队规模
        best_r.input_and_calc_info_by_route(ins=ins,
                                            fleet_size=best_r.fleetSize,
                                            route_list=seq,
                                            order_list=orders)
        return best_r, True
