"""Route timing, payload, energy and insertion feasibility calculations."""
import math
import numpy as np
import pandas as pd
import time
from copy import deepcopy
from ALNS.BaseFiles.Route import *
from Ins.costs import route_objective

from collections import defaultdict


class BidirectionalDict:
    def __init__(self):

        self.forward = defaultdict(set)

        self.backward = defaultdict(set)

    def add(self, key, value):

        if key in self.forward:
            self.remove_key(key)
        self.forward[key].add(value)
        self.backward[value].add(key)

    def get_value(self, key):
        return self.forward[key] if key in self.forward else None

    def get_key(self, value):
        return self.backward[value] if value in self.backward else None

    def remove_key(self, key):
        if key in self.forward:
            for value in list(self.forward[key]):
                self.backward[value].remove(key)
                if not self.backward[value]:
                    del self.backward[value]
            del self.forward[key]

    def remove_value(self, value):
        if value in self.backward:
            for key in list(self.backward[value]):
                self.forward[key].remove(value)
                if not self.forward[key]:
                    del self.forward[key]
            del self.backward[value]


def calc_dis(x1, y1,
             x2, y2):
    return round(math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2), 4)


def sum_demand(route,
               ins):
    demand_sum = 0

    for order in route.orderList:
        demand_sum += ins.graph.orderDict[order].p.demand

    return demand_sum


def calc_energy(ins,
                fleet_size,
                cur_load,
                tra_time):

    e = ins.alpha * ((ins.para.w_drone + ins.para.w_battery + cur_load / fleet_size) ** (3 / 2)) * tra_time / (
            3600 * 1000)
    return e


def copy_route_info(idx,
                    info_list):
    if idx < 0 or idx > len(info_list):
        raise IndexError("Index out of range.")

    copied_list = info_list[:idx]
    return copied_list


def calc_route_travel_cost(ins,
                           route_list):
    cost = 0
    for idx in range(len(route_list) - 1):

        cost += ins.graph.arcDict[route_list[idx], route_list[idx + 1]].distance

    return cost


def check_insert_feasible(ins,
                          route,
                          insert_vertex,
                          insert_index):
    feasible = True
    infeasible_cond = {
        'time windows': 0,
        'load': 0,
        'energy': 0
    }

    new_route = route.routeList.copy()
    new_route.insert(insert_index, insert_vertex.vertexID)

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

        if cur_ser_time + cur_tra_time > next_vertex.dueTime:
            feasible = False
            infeasible_cond['time windows'] = 1
            break

        if cur_load + next_vertex.demand > route.fleetSize * ins.para.single_Q:
            feasible = False
            infeasible_cond['load'] = 1
            break

        tra_energy = calc_energy(ins=ins,
                                 fleet_size=route.fleetSize,
                                 cur_load=cur_load,
                                 tra_time=cur_tra_time)

        if cur_energy + tra_energy > ins.para.B:
            feasible = False
            infeasible_cond['energy'] = 1
            break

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


def check_route_feasible(ins,
                         route,
                         fleet_size):

    check_route = Route()

    check_route.fleetSize = fleet_size
    feasible = True
    inf_con = None

    if check_route.fleetSize > ins.para.numberEachGroup:
        return False, None, {'num': 1}

    for check_idx in range(1, len(route)):

        feasible, new_time_table, new_load_list, new_energy_list, new_dis_list, inf_con = check_insert_feasible(
            ins=ins,
            route=check_route,
            insert_vertex=ins.graph.vertexDict[route[check_idx]],
            insert_index=check_idx)
        if feasible:

            check_route.routeList.insert(check_idx, route[check_idx])

            tra_distance = calc_route_travel_cost(ins=ins,
                                                  route_list=check_route.routeList)

            route_cost = route_objective(ins.para, tra_distance, check_route.fleetSize)

            check_route.update_info(fleet_size=check_route.fleetSize,
                                    route_cost=route_cost,
                                    route_list=check_route.routeList,
                                    distance_liat=new_dis_list,
                                    time_table=new_time_table,
                                    load_list=new_load_list,
                                    energy_list=new_energy_list)
        else:

            break

    if feasible:
        return True, check_route, inf_con
    else:
        return False, None, inf_con


def check_route_feasible1(ins,
                         route,
                         fleet_size):

    check_route = Route()

    check_route.fleetSize = fleet_size

    route_list      = list(route)
    distance_list   = [0.0]
    time_table      = [0.0]
    load_list       = [0.0]
    energy_list     = [0.0]

    cur_dis        = 0.0
    cur_ser_time   = 0.0
    cur_load       = 0.0
    cur_energy     = 0.0

    infeasible_cond = {'time windows': 0, 'load': 0, 'energy': 0}
    if(check_route.fleetSize > ins.para.numberEachGroup):
        infeasible_cond['num'] = 1
        return False, None, infeasible_cond

    for k in range(len(route_list) - 1):
        u = route_list[k]
        v = route_list[k + 1]
        arc = ins.graph.arcDict.get((u, v), None)
        if arc is None or getattr(arc, 'adj', 1) == 0:
            infeasible_cond['time windows'] = 1
            return False, None, infeasible_cond
        tra_d = arc.distance
        vtx_v = ins.graph.vertexDict[v]
        cur_tra_time = arc.travelTime

        if cur_ser_time + cur_tra_time > vtx_v.dueTime:
            infeasible_cond['time windows'] = 1
            return False, None, infeasible_cond

        if cur_load + vtx_v.demand > fleet_size * ins.para.single_Q:
            infeasible_cond['load'] = 1
            return False, None, infeasible_cond

        tra_energy = calc_energy(ins=ins,
                                 fleet_size=check_route.fleetSize,
                                 cur_load=cur_load,
                                 tra_time=cur_tra_time)
        if cur_energy + tra_energy > ins.para.B:
            infeasible_cond['energy'] = 1
            return False, None, infeasible_cond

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

    check_route.routeList = route_list
    check_route.distanceList = distance_list
    check_route.timeTable = time_table
    check_route.loadList = load_list
    check_route.energyList = energy_list
    check_route.routeCost = route_objective(ins.para, cur_dis, check_route.fleetSize)

    return True, check_route, infeasible_cond
