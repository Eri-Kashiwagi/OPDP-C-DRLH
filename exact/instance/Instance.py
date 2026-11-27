"""Construct a drone instance from paired requests in a Li & Lim benchmark."""
import math
from copy import deepcopy

from exact.instance.Vertex import *
from exact.instance.Order import *
from exact.instance.Arc import *
from exact.instance.Graph import Graph


class Instance(object):

    def __init__(self,
                 para):

        self.para = para

        self.orderNum = 0
        self.vertexNum = 0
        self.orderList = list()
        self.graph = Graph(ins=self)

        self.droneNum = 0
        self.droneSpeed = 0

        self.alpha = 0
        self.demandScaleFactor = 1.0
        self.benchmarkCapacity = None
        self.rawMaxDemand = 0.0

        self.savings = None

    def _resolve_total_drone_num(self,
                                 file_value):

        override = getattr(self.para, 'totalDroneNumOverride', None)
        if override is None:
            return int(file_value)
        return int(override)

    def _resolve_demand_scale_factor(self, benchmark_capacity):
        benchmark_capacity = float(benchmark_capacity)
        if benchmark_capacity <= 0:
            return 1.0

        # Keep the reference group size fixed when varying the allowed collective size.
        scale_group = int(getattr(self.para, "demandScaleNumberEachGroup", self.para.numberEachGroup))
        scale_total_q = float(self.para.single_Q) * float(scale_group)
        return scale_total_q / benchmark_capacity


    def calc_alpha(self):

        self.alpha = math.sqrt(
            self.para.Para_Gravity ** 3 / (
                    2 * self.para.Para_AirFluidDensity * self.para.Para_SpinningBlade * self.para.Para_Rotor)
        )

    def read_pdp_benchmark(self,
                           filepath,
                           drone_para,
                           order_num):
        self.orderNum = order_num
        max_load = -float('inf')

        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

            if not 1 <= order_num <= (len(lines) - 2) // 2:
                raise ValueError("Requested pair count is outside this benchmark's task count.")

            data_info = dict()
            order_info = dict()

            general_data = lines[0].split()
            self.droneNum = self._resolve_total_drone_num(general_data[0])
            benchmark_capacity = float(general_data[1])
            self.benchmarkCapacity = benchmark_capacity

            self.droneSpeed = float(general_data[2])

            if hasattr(self.para, "read_parameter"):
                self.para.read_parameter(drone_para)
            self.droneSpeed = drone_para.get('droneSpeed', self.droneSpeed)

            self.vertexNum = 2 * self.orderNum + 2

            for line in lines[1:]:
                line = line.split()
                task_id = int(line[0])
                data_info[task_id] = [int(line[1]), int(line[2]), int(line[3]), int(line[4]), int(line[5]),
                                      int(line[6]), int(line[7]), int(line[8])]

                if task_id == 0:
                    cur_vertex = Vertex(vertex_id=task_id,
                                        x_coord=int(line[1]),
                                        y_coord=int(line[2]),
                                        ready_time=int(line[4]),
                                        due_time=int(line[5])
                                        )
                    self.graph.vertexDict[task_id] = cur_vertex

                    depot_2 = deepcopy(cur_vertex)
                    depot_2.vertexID = order_num * 2 + 1
                    self.graph.vertexDict[depot_2.vertexID] = depot_2

        for task in data_info:
            if data_info[task][6] == 0:
                order_info[task] = None

        for task in data_info:
            if data_info[task][7] == 0:
                pickup_task = data_info[task][6]
                if pickup_task in order_info:
                    order_info[pickup_task] = task

        pickup_ids = list(order_info.keys())[1:order_num + 1]
        for pickup_id in pickup_ids:
            max_load = max(max_load, float(data_info[pickup_id][2]))

        self.rawMaxDemand = max_load if max_load != -float('inf') else 0.0
        self.para.total_Q = self.para.single_Q * self.para.numberEachGroup
        self.demandScaleFactor = self._resolve_demand_scale_factor(benchmark_capacity)

        for id_ in range(order_num):
            order_id = id_

            cur_pickup_id = pickup_ids[id_]
            pickup_demand = float(data_info[cur_pickup_id][2]) * self.demandScaleFactor
            cur_pickup = Vertex(vertex_id=int(order_id + 1),
                                p_or_d='p',
                                x_coord=int(data_info[cur_pickup_id][0]),
                                y_coord=int(data_info[cur_pickup_id][1]),
                                demand=pickup_demand,
                                ready_time=int(data_info[cur_pickup_id][3]),
                                due_time=int(data_info[cur_pickup_id][4])
                                )
            self.graph.vertexDict[cur_pickup.vertexID] = cur_pickup

            cur_delivery_id = order_info[cur_pickup_id]
            delivery_demand = float(data_info[cur_delivery_id][2]) * self.demandScaleFactor
            cur_delivery = Vertex(vertex_id=int(order_id + self.orderNum + 1),
                                  p_or_d='d',
                                  x_coord=int(data_info[cur_delivery_id][0]),
                                  y_coord=int(data_info[cur_delivery_id][1]),
                                  demand=delivery_demand,
                                  ready_time=int(data_info[cur_delivery_id][3]),
                                  due_time=int(data_info[cur_delivery_id][4])
                                  )
            self.graph.vertexDict[cur_delivery.vertexID] = cur_delivery

            cur_order = Order(order_id=order_id,
                              vertex_p=self.graph.vertexDict[cur_pickup.vertexID],
                              vertex_d=self.graph.vertexDict[cur_delivery.vertexID])

            self.graph.orderDict[order_id] = cur_order
            self.orderList.append(order_id)
            self.graph.vertex_belong_order[cur_pickup.vertexID] = order_id
            self.graph.vertex_belong_order[cur_delivery.vertexID] = order_id

        self.calc_alpha()
        self.graph.calc_arcs()

        self.para.total_Q = self.para.single_Q * self.para.numberEachGroup
        self.para.droneMaxGroup = min(self.droneNum, self.orderNum)
