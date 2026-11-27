"""Paired requests and travel arcs of a drone routing instance."""
from exact.instance.common import *
from exact.instance.Order import *
from exact.instance.Arc import *


class Graph(object):

    def __init__(self,
                 ins):

        self.ins = ins

        self.vertexDict = dict()

        self.orderDict = dict()

        self.arcDict = dict()

        self.vertex_belong_order = dict()

    def gen_pickup_delivery_order(self):

        for order_id in range(self.ins.orderNum):

            cur_order = Order(order_id=order_id,
                              vertex_p=self.vertexDict[order_id + 1],
                              vertex_d=self.vertexDict[order_id + self.ins.orderNum + 1])
            self.orderDict[order_id] = cur_order
            self.ins.orderList.append(order_id)

            self.vertex_belong_order[order_id + 1] = order_id
            self.vertex_belong_order[order_id + self.ins.orderNum + 1] = order_id

    def calc_arcs(self):

        for head_v in self.vertexDict:
            for tail_v in self.vertexDict:
                if head_v != tail_v:

                    cur_dis = calc_dis(x1=self.vertexDict[head_v].x_coord,
                                       y1=self.vertexDict[head_v].y_coord,
                                       x2=self.vertexDict[tail_v].x_coord,
                                       y2=self.vertexDict[tail_v].y_coord,
                                       )

                    cur_tra_time = round(cur_dis * 3600 / self.ins.droneSpeed, 4)

                    if self.vertexDict[head_v].P_or_D == 'p':
                        con1 = (self.vertexDict[head_v].readyTime + cur_dis > self.vertexDict[tail_v].dueTime)
                    else:
                        con1 = False

                    con2 = (head_v - self.ins.orderNum == tail_v)

                    con3 = (head_v == 0 and tail_v == self.ins.vertexNum)

                    con4 = (head_v == self.ins.vertexNum)

                    con5 = (tail_v == 0)

                    if con1 or con2 or con3 or con4 or con5:
                        cur_adj = 0
                    else:
                        cur_adj = 1

                    self.arcDict[head_v, tail_v] = Arc(head_vertex=self.vertexDict[head_v],
                                                       tail_vertex=self.vertexDict[tail_v],
                                                       distance=cur_dis,
                                                       travel_time=cur_tra_time,
                                                       adj=cur_adj
                                                       )

    def update_travel_time(self):

        arc_list = list(self.arcDict.keys())

        for arc in arc_list:
            cur_value = self.arcDict[arc].travelTime
            self.arcDict[arc].travelTime = round(cur_value * 3600.0, 4)
