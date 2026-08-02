
# -*- coding: utf-8 -*-
# @Time     : 2025-01-07-15:02
from Ins.common import *
from Ins.Order import *
from Ins.Arc import *

# 图结构类，包含顶点、订单、弧等信息
class Graph(object):

    def __init__(self,
                 ins):
        # 问题实例对象
        self.ins = ins
        # 顶点字典，key为顶点编号，value为顶点对象
        self.vertexDict = dict()
        # 订单字典，key为订单编号，value为订单对象
        self.orderDict = dict()
        # 弧字典，key为(head, tail)元组，value为弧对象
        self.arcDict = dict()
        # 顶点归属订单字典，key为顶点编号，value为订单编号
        self.vertex_belong_order = dict()

    # 生成取件-送件订单对象，并建立顶点与订单的映射
    def gen_pickup_delivery_order(self):

        for order_id in range(self.ins.orderNum):
            # 创建订单对象，指定取件和送件顶点
            cur_order = Order(order_id=order_id,
                              vertex_p=self.vertexDict[order_id + 1],
                              vertex_d=self.vertexDict[order_id + self.ins.orderNum + 1])
            self.orderDict[order_id] = cur_order
            self.ins.orderList.append(order_id)

            # 记录顶点归属的订单编号
            self.vertex_belong_order[order_id + 1] = order_id
            self.vertex_belong_order[order_id + self.ins.orderNum + 1] = order_id


    # 计算所有顶点对之间的弧，并判断可行性
    def calc_arcs(self):

        for head_v in self.vertexDict:
            for tail_v in self.vertexDict:
                if head_v != tail_v:

                    # 计算距离。PDP benchmark 的旅行时间口径是 distance == travel time。
                    cur_dis = calc_dis(x1=self.vertexDict[head_v].x_coord,
                                       y1=self.vertexDict[head_v].y_coord,
                                       x2=self.vertexDict[tail_v].x_coord,
                                       y2=self.vertexDict[tail_v].y_coord,
                                       )
                    # 计算旅行时间（秒）
                    cur_tra_time = round(cur_dis * 3600 / self.ins.droneSpeed, 4)

                    # 可行性约束条件
                    # con1: 起点为取件点且到达时间超过终点时间窗
                    if self.vertexDict[head_v].P_or_D == 'p':
                        con1 = (self.vertexDict[head_v].readyTime + cur_dis > self.vertexDict[tail_v].dueTime)
                    else:
                        con1 = False
                    # con2: 送件点不能直接到取件点
                    con2 = (head_v - self.ins.orderNum == tail_v)
                    # con3: 仓库到仓库
                    con3 = (head_v == 0 and tail_v == self.ins.vertexNum)
                    # con4: 从终点仓库出发
                    con4 = (head_v == self.ins.vertexNum)
                    # con5: 到达起点仓库
                    con5 = (tail_v == 0)
                    # if head_v == 6 and tail_v == 2:
                    #     print()

                    # 若满足任一不可行条件，则该弧不可行
                    if con1 or con2 or con3 or con4 or con5:
                        cur_adj = 0
                    else:
                        cur_adj = 1

                    # 创建弧对象并存入字典
                    self.arcDict[head_v, tail_v] = Arc(head_vertex=self.vertexDict[head_v],
                                                       tail_vertex=self.vertexDict[tail_v],
                                                       distance=cur_dis,
                                                       travel_time=cur_tra_time,
                                                       adj=cur_adj
                                                       )

    # 更新所有弧的旅行时间（单位转换）
    def update_travel_time(self):

        arc_list = list(self.arcDict.keys())

        for arc in arc_list:
            cur_value = self.arcDict[arc].travelTime
            self.arcDict[arc].travelTime = round(cur_value * 3600.0, 4)
