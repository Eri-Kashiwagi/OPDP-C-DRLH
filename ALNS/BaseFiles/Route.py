# -*- coding: utf-8 -*-
# @Time     : 2025-01-08-22:45
import math



class Route(object):

    def __repr__(self):
        return f'ID.{self.routeID}-droneNum:{self.fleetSize}-{self.routeList}|Cost={self.routeCost}'

    def __init__(self):
        self.routeID = 0
        self.fleetSize = 1  # |y|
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

    # 更新路径的各类信息
    def update_info(self,
                    fleet_size,
                    route_cost,
                    route_list,
                    distance_liat,
                    time_table,
                    load_list,
                    energy_list):
        # self.routeID = route_id
        self.fleetSize = fleet_size         # 路径所用无人机数
        self.routeCost = route_cost         # 路径总成本
        self.routeList = route_list         # 路径顶点序列
        self.distanceList = distance_liat   # 路径累计距离列表
        self.timeTable = time_table         # 路径累计时间表
        self.loadList = load_list           # 路径累计载重列表
        self.energyList = energy_list       # 路径累计能耗列表

    # 静态方法：计算能耗
    @staticmethod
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

    # 根据路径顶点序列生成订单列表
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
        # 设置无人机编队数、路径顶点序列、订单列表，初始化成本
        self.fleetSize = fleet_size  # 路径分配的无人机数量
        self.routeList = route_list  # 路径顶点序列
        self.orderList = order_list  # 路径上的订单编号
        self.routeCost = 0           # 路径总成本初始化

        # 初始化累计距离、服务时间、载重、能耗
        cur_dis = self.distanceList[0]
        cur_ser_time = self.timeTable[0]
        cur_load = self.loadList[0]
        cur_energy = self.energyList[0]
        # 遍历路径顶点序列，逐步计算各项信息
        for idx in range(len(route_list) - 1):
            cur_ver = route_list[idx]
            nex_ver = route_list[idx + 1]

            # 计算到下一个顶点的飞行时间
            cur_tra_time = ins.graph.arcDict[cur_ver, nex_ver].travelTime
            # 时间表更新：考虑readyTime和dueTime
            if cur_ser_time + cur_tra_time <= ins.graph.vertexDict[nex_ver].readyTime:
                cur_ser_time = ins.graph.vertexDict[nex_ver].readyTime  # 等待至可服务时间
            elif ins.graph.vertexDict[nex_ver].readyTime < cur_ser_time + cur_tra_time <= ins.graph.vertexDict[nex_ver].dueTime:
                cur_ser_time += cur_tra_time  # 正常服务
            self.timeTable.append(cur_ser_time)

            # 距离累计
            cur_dis += ins.graph.arcDict[cur_ver, nex_ver].distance
            self.distanceList.append(cur_dis)

            # 能耗累计，调用能耗计算公式
            tra_energy = self.calc_energy(ins=ins,
                                          fleet_size=fleet_size,
                                          cur_load=cur_load,
                                          tra_time=cur_tra_time)
            cur_energy += tra_energy
            self.energyList.append(cur_energy)

            # 载重累计
            cur_load += ins.graph.vertexDict[nex_ver].demand
            self.loadList.append(cur_load)

            # 路径成本累计（距离成本）
            self.routeCost += round(ins.graph.arcDict[cur_ver, nex_ver].distance * ins.para.c_2, 4)

        # 路径成本加上无人机编队成本
        self.routeCost += round(ins.para.c_1 * self.fleetSize, 4)
