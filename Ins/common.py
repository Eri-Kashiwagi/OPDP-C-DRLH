# -*- coding: utf-8 -*-
# @Time     : 2025-01-08-23:08
import math
import numpy as np
import pandas as pd
import time
from copy import deepcopy
from ALNS.BaseFiles.Route import *
# from pyomo.contrib.gdpopt.util import is_feasible
from collections import defaultdict

# 双向字典类，可实现key-value的双向映射
class BidirectionalDict:
    def __init__(self):
        # 正向映射：key -> set of value
        self.forward = defaultdict(set)
        # 反向映射：value -> set of key
        self.backward = defaultdict(set)

    # 添加一对key-value映射
    def add(self, key, value):
        # 强制保持 key->value 单映射（覆盖旧值）
        if key in self.forward:
            self.remove_key(key)
        self.forward[key].add(value)
        self.backward[value].add(key)

    # 根据key获取所有value集合
    def get_value(self, key):
        return self.forward[key] if key in self.forward else None

    # 根据value获取所有key集合
    def get_key(self, value):
        return self.backward[value] if value in self.backward else None

    # 移除某个key及其所有映射
    def remove_key(self, key):
        if key in self.forward:
            for value in list(self.forward[key]):  # 避免迭代修改问题
                self.backward[value].remove(key)
                if not self.backward[value]:  # 若 value 对应的 key 集合为空，则删除
                    del self.backward[value]
            del self.forward[key]

    # 移除某个value及其所有映射
    def remove_value(self, value):
        if value in self.backward:
            for key in list(self.backward[value]):
                self.forward[key].remove(value)
                if not self.forward[key]:  # 若 key 对应的 value 集合为空，则删除
                    del self.forward[key]
            del self.backward[value]

# 计算两点间欧氏距离
def calc_dis(x1, y1,
             x2, y2):
    return round(math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2), 4)

# 计算路径上所有订单的总需求
def sum_demand(route,
               ins):
    demand_sum = 0

    for order in route.orderList:
        demand_sum += ins.graph.orderDict[order].p.demand

    return demand_sum

# 计算能耗
def calc_energy(ins,
                fleet_size,
                cur_load,
                tra_time):
    """
    v[i, c] = model.addVar(lb=math.sqrt(data.w_drone + data.w_battery) ** 3,
                                   ub=math.sqrt(data.w_drone + data.w_battery + data.total_Q) ** 3,
                                   vtype=GRB.CONTINUOUS, name=name_v)
    alf = math.sqrt(data.drone_g ** 3 * 1.0 / (2 * data.drone_ρ * data.drone_ς * data.drone_h))
    """
    # 能耗计算公式，单位kWh
    e = ins.alpha * ((ins.para.w_drone + ins.para.w_battery + cur_load / fleet_size) ** (3 / 2)) * tra_time / (
            3600 * 1000)
    return e

# 拷贝路径信息到指定索引前
def copy_route_info(idx,
                    info_list):
    if idx < 0 or idx > len(info_list):
        raise IndexError("Index out of range.")

    copied_list = info_list[:idx]
    return copied_list

# 计算路径的总旅行距离
def calc_route_travel_cost(ins,
                           route_list):
    cost = 0
    for idx in range(len(route_list) - 1):
        # print(route_list[idx], route_list[idx + 1])
        cost += ins.graph.arcDict[route_list[idx], route_list[idx + 1]].distance

    return cost

# 检查插入节点后路径的可行性（时间窗、载重、能耗）
def check_insert_feasible(ins,
                          route,
                          insert_vertex,
                          insert_index):
    feasible = True
    infeasible_cond = {
        'time windows': 0,  # 时间窗约束
        'load': 0,          # 载重约束
        'energy': 0         # 能耗约束
    }

    new_route = route.routeList.copy()
    new_route.insert(insert_index, insert_vertex.vertexID)

    # ##
    new_distance_list = route.distanceList.copy()
    new_time_table = route.timeTable.copy()
    new_load_list = route.loadList.copy()
    new_energy_list = route.energyList.copy()

    cur_dis = route.distanceList[insert_index - 1]
    cur_ser_time = route.timeTable[insert_index - 1]
    cur_load = route.loadList[insert_index - 1]
    cur_energy = route.energyList[insert_index - 1]

    for idx in range(insert_index - 1, len(new_route) - 1):
        cur_vertex = new_route[idx]
        next_vertex = ins.graph.vertexDict[new_route[idx + 1]]

        cur_tra_time = ins.graph.arcDict[cur_vertex, next_vertex.vertexID].travelTime

        # 检查时间窗约束
        # con_time = (cur_ser_time + cur_tra_time <= next_vertex.dueTime)
        if cur_ser_time + cur_tra_time > next_vertex.dueTime:
            feasible = False
            infeasible_cond['time windows'] = 1
            break

        # 检查载重约束
        # con_load = (cur_load + next_vertex.demand <= route.fleetSize * ins.para.single_Q)
        if cur_load + next_vertex.demand > route.fleetSize * ins.para.single_Q:
            feasible = False
            infeasible_cond['load'] = 1
            break

        # 检查能耗约束
        tra_energy = calc_energy(ins=ins,
                                 fleet_size=route.fleetSize,
                                 cur_load=cur_load,
                                 tra_time=cur_tra_time)
        # con_energy = (cur_energy + tra_energy <= ins.para.B)
        if cur_energy + tra_energy > ins.para.B:
            feasible = False
            infeasible_cond['energy'] = 1
            break

        # 更新服务时间
        if cur_ser_time + cur_tra_time <= next_vertex.readyTime:
            cur_ser_time = next_vertex.readyTime
        elif next_vertex.readyTime < cur_ser_time + cur_tra_time <= next_vertex.dueTime:
            cur_ser_time += cur_tra_time

        cur_load += next_vertex.demand
        cur_energy += tra_energy

        new_distance_list.append(cur_dis + ins.graph.arcDict[cur_vertex, next_vertex.vertexID].distance)
        new_time_table.append(cur_ser_time)
        new_load_list.append(cur_load)
        new_energy_list.append(cur_energy)

        if not feasible:
            return False, None, None, None, None, infeasible_cond

    return feasible, new_time_table, new_load_list, new_energy_list, new_distance_list, infeasible_cond


# 检查整条路径的可行性
def check_route_feasible(ins,
                         route,
                         fleet_size):
    # 新建一个空的Route对象用于逐步插入节点并检查可行性
    check_route = Route()
    # check_route.routeList.append(ins.vertexNum - 1)  # depot
    check_route.fleetSize = fleet_size  # 设置无人机编队数
    feasible = True  # 标记当前路径是否可行
    inf_con = None   # 记录不可行的约束类型

    if check_route.fleetSize > ins.para.numberEachGroup:
        return False, None, {'num': 1}

    # 从第2个节点开始，逐步插入并检查每一步的约束
    for check_idx in range(1, len(route)):
        # 检查插入当前节点后，时间窗、载重、能耗是否可行
        feasible, new_time_table, new_load_list, new_energy_list, new_dis_list, inf_con = check_insert_feasible(
            ins=ins,
            route=check_route,
            insert_vertex=ins.graph.vertexDict[route[check_idx]],
            insert_index=check_idx)
        if feasible:
            # 如果可行，则将该节点插入到路径中
            check_route.routeList.insert(check_idx, route[check_idx])
            # 计算当前路径的旅行成本
            tra_cost = calc_route_travel_cost(ins=ins,
                                              route_list=check_route.routeList) * ins.para.c_2
            # 路径总成本 = 距离成本 + 编队成本
            route_cost = round(tra_cost + ins.para.c_1 * check_route.fleetSize, 4)
            # 更新路径对象的各类信息（距离、时间、载重、能耗等）
            check_route.update_info(fleet_size=check_route.fleetSize,
                                    route_cost=route_cost,
                                    route_list=check_route.routeList,
                                    distance_liat=new_dis_list,
                                    time_table=new_time_table,
                                    load_list=new_load_list,
                                    energy_list=new_energy_list)
        else:
            # 一旦发现不可行，立即终止循环
            break

    # 返回结果：可行则返回完整路径对象，不可行则返回None
    if feasible:
        return True, check_route, inf_con
    else:
        return False, None, inf_con


# 检查整条路径的可行性
def check_route_feasible1(ins,
                         route,
                         fleet_size):
    # 新建一个空的Route对象用于逐步插入节点并检查可行性
    check_route = Route()
    # check_route.routeList.append(ins.vertexNum - 1)  # depot
    check_route.fleetSize = fleet_size  # 设置无人机编队数

    route_list      = list(route)   # 直接拷贝 ID 序列；最终回写到 Route
    distance_list   = [0.0]         # 到当前顶点的累计“路程长度”
    time_table      = [0.0]         # 在当前顶点的“服务开始时刻”
    load_list       = [0.0]         # 到当前顶点后机上载重
    energy_list     = [0.0]         # 到当前顶点的累计能耗

    cur_dis        = 0.0            # 累计距离
    cur_ser_time   = 0.0            # 当前服务开始时刻（下一段从此时刻出发）
    cur_load       = 0.0            # 当前机上载重
    cur_energy     = 0.0            # 累计能耗

    infeasible_cond = {'time windows': 0, 'load': 0, 'energy': 0}
    if(check_route.fleetSize > ins.para.numberEachGroup):
        infeasible_cond['num'] = 1
        return False, None, infeasible_cond

    # 从第2个节点开始，逐步插入并检查每一步的约束
    for k in range(len(route_list) - 1):
        u = route_list[k]
        v = route_list[k + 1]
        arc = ins.graph.arcDict.get((u, v), None)
        if arc is None or getattr(arc, 'adj', 1) == 0: #检查节点是否可通行约束
            infeasible_cond['time windows'] = 1
            return False, None, infeasible_cond
        tra_d = arc.distance     # 本段行驶距离
        vtx_v = ins.graph.vertexDict[v]  # 下一个节点对象
        cur_tra_time = arc.travelTime 
        # 检查时间窗约束
        # con_time = (cur_ser_time + cur_tra_time <= next_vertex.dueTime)
        if cur_ser_time + cur_tra_time > vtx_v.dueTime:
            infeasible_cond['time windows'] = 1
            return False, None, infeasible_cond
        # 检查载重约束
        # con_load = (cur_load + next_vertex.demand <= route.fleetSize * ins.para.single_Q)
        if cur_load + vtx_v.demand > fleet_size * ins.para.single_Q:
            infeasible_cond['load'] = 1
            return False, None, infeasible_cond

        # 检查能耗约束
        tra_energy = calc_energy(ins=ins,
                                 fleet_size=check_route.fleetSize,
                                 cur_load=cur_load,
                                 tra_time=cur_tra_time)
        if cur_energy + tra_energy > ins.para.B:
            infeasible_cond['energy'] = 1
            return False, None, infeasible_cond
        
        # 1.5 累计并落表（到达 v 之后的状态）
        cur_dis    += tra_d
        cur_load   += vtx_v.demand
        cur_energy += tra_energy
        if cur_ser_time + cur_tra_time <= vtx_v.readyTime:
            cur_ser_time = vtx_v.readyTime
        elif vtx_v.readyTime < cur_ser_time + cur_tra_time <= vtx_v.dueTime:
            cur_ser_time += cur_tra_time
        distance_list.append(cur_dis)
        time_table.append(cur_ser_time)
        load_list.append(cur_load)
        energy_list.append(cur_energy)

    # 2. 回写到 Route 对象
    check_route.routeList = route_list
    check_route.distanceList = distance_list
    check_route.timeTable = time_table
    check_route.loadList = load_list
    check_route.energyList = energy_list
    check_route.routeCost = round(cur_dis * ins.para.c_2 + ins.para.c_1 * check_route.fleetSize, 4)
    # 返回结果
    return True, check_route, infeasible_cond

# 打印结果信息
def print_result(sol,
                 epoch,
                 iteration):
    print('********** epoch: No.%5s - %5s iteration time **********' % (epoch, iteration))
    print(f'Total Cost = {sol.totalCost} \n routes: {sol.routes}')
