# -*- coding: utf-8 -*-
# @Time     : 2025-01-07-11:15

# 弧（Arc）类，表示图中的一条有向边
class Arc(object):

    def __init__(self,
                 head_vertex, tail_vertex,
                 distance,
                 travel_time,
                 adj=1
                 ):
        # 弧的起点
        self.head_vertex = head_vertex
        # 弧的终点
        self.tail_vertex = tail_vertex
        # 弧的起点和终点组成的元组，唯一标识一条弧
        self.arc = (self.head_vertex, self.tail_vertex)
        # 弧的距离
        self.distance = distance
        # 弧的旅行时间
        self.travelTime = travel_time
        # 弧是否可行（1为可行，0为不可行）
        self.adj = adj  # whether the arc is feasible

    def __repr__(self):
        # 返回弧的字符串表示，包含弧的端点、距离和可行性
        return f'arc-{self.arc}={self.distance}|adj={self.adj}'