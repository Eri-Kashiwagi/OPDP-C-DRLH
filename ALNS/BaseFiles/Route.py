"""Route nodes, collective size, schedules, loads, energy and cost."""
import math
from Ins.costs import distance_cost_factor, route_objective


class Route(object):

    def __repr__(self):
        return f'ID.{self.routeID}-droneNum:{self.fleetSize}-{self.routeList}|Cost={self.routeCost}'

    def __init__(self):
        self.routeID = 0
        self.fleetSize = 1
        self.routeCost = 0
        self.routeList = [0]
        self.orderList = []
        self.distanceList = [0]
        self.loadList = [0]
        self.timeTable = [0]
        self.energyList = [0]

    def route_copy(self):
        copy_route = Route()
        copy_route.routeID = self.routeID
        copy_route.fleetSize = self.fleetSize
        copy_route.routeCost = self.routeCost
        copy_route.routeList = self.routeList
        copy_route.orderList = self.orderList
        copy_route.distanceList = self.distanceList
        copy_route.loadList = self.loadList
        copy_route.timeTable = self.timeTable
        copy_route.energyList = self.energyList

        return copy_route

    def initial_info(self):
        self.routeCost = 0
        self.routeList = [0]
        self.orderList = []
        self.distanceList = [0]
        self.loadList = [0]
        self.timeTable = [0]
        self.energyList = [0]

    def update_info(self,
                    fleet_size,
                    route_cost,
                    route_list,
                    distance_liat,
                    time_table,
                    load_list,
                    energy_list):

        self.fleetSize = fleet_size
        self.routeCost = route_cost
        self.routeList = route_list
        self.distanceList = distance_liat
        self.timeTable = time_table
        self.loadList = load_list
        self.energyList = energy_list

    @staticmethod
    def calc_energy(ins,
                    fleet_size,
                    cur_load,
                    tra_time):

        e = ins.alpha * ((ins.para.w_drone + ins.para.w_battery + cur_load / fleet_size) ** (3 / 2)) * tra_time / (
                3600 * 1000)
        return e

    def gen_order_list_by_route(self,
                                ins):

        self.orderList = list()
        for ver in self.routeList[1: -1]:
            if ins.graph.vertexDict[ver].P_or_D == 'p':
                self.orderList.append(ins.graph.vertex_belong_order[ver])

    def input_and_calc_info_by_route(self,
                                     ins,
                                     fleet_size,
                                     route_list,
                                     order_list):

        self.fleetSize = fleet_size
        self.routeList = route_list
        self.orderList = order_list
        self.routeCost = 0

        cur_dis = self.distanceList[0]
        cur_ser_time = self.timeTable[0]
        cur_load = self.loadList[0]
        cur_energy = self.energyList[0]

        for idx in range(len(route_list) - 1):
            cur_ver = route_list[idx]
            nex_ver = route_list[idx + 1]

            cur_tra_time = ins.graph.arcDict[cur_ver, nex_ver].travelTime

            if cur_ser_time + cur_tra_time <= ins.graph.vertexDict[nex_ver].readyTime:
                cur_ser_time = ins.graph.vertexDict[nex_ver].readyTime
            elif ins.graph.vertexDict[nex_ver].readyTime < cur_ser_time + cur_tra_time <= ins.graph.vertexDict[nex_ver].dueTime:
                cur_ser_time += cur_tra_time
            self.timeTable.append(cur_ser_time)

            cur_dis += ins.graph.arcDict[cur_ver, nex_ver].distance
            self.distanceList.append(cur_dis)

            tra_energy = self.calc_energy(ins=ins,
                                          fleet_size=fleet_size,
                                          cur_load=cur_load,
                                          tra_time=cur_tra_time)
            cur_energy += tra_energy
            self.energyList.append(cur_energy)

            cur_load += ins.graph.vertexDict[nex_ver].demand
            self.loadList.append(cur_load)

            self.routeCost += round(ins.graph.arcDict[cur_ver, nex_ver].distance * ins.para.c_2
                                    * distance_cost_factor(ins.para, self.fleetSize), 4)

        self.routeCost += round(ins.para.c_1 * self.fleetSize, 4)
        if getattr(ins.para, "transport_cost_alpha", 0.0) != 0:

            self.routeCost = route_objective(ins.para, cur_dis, self.fleetSize)
