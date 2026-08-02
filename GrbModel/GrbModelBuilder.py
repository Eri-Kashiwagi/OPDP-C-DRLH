
# -*- coding: utf-8 -*-
# @Time     : 2025-03-11-16:04
# 导入实例类
from Ins.Instance import Instance
# 导入gurobipy优化库
from gurobipy import *
# 导入类型注解
from typing import Dict, List, Optional
# 导入数学库
import math


# Gurobi模型构建器类
class GrbModelBuilder(object):


    # 构造函数，传入Instance对象
    def __init__(self,
                 ins: Instance):


        self._ins = ins  # 问题实例
        self.BigM = 7200  # 大M常数

        # 创建Gurobi模型对象
        self.model = Model('C_drone_gurobi')
        self.model.Params.NonConvex = 2  # 允许非凸模型
        self.obj = None  # 目标函数

        # 变量字典
        self.X: Dict[tuple, Var] = dict()  # 路径变量
        self.Y: Dict[int, Var] = dict()    # 编队数变量
        self.U: Dict[tuple, Var] = dict()  # 服务时间变量
        self.W: Dict[tuple, Var] = dict()  # 载重变量
        self.R: Dict[tuple, Var] = dict()  # 骑行时间变量
        self.F: Dict[tuple, Var] = dict()  # 能量变量

        self.W_f: Dict[tuple, Var] = dict()  # w 的辅助变量

        self.cons: Dict[Optional, Optional] = dict()  # 约束字典

        self.medial_Q = dict()  # 记录每个c下的载重 min{total_Q, single_Q * y[c]}

        # 中间变量
        self.V: Dict[tuple, Var] = dict()  # v = (w + m + w/y) ** (3/2)
        self.S: Dict[tuple, Var] = dict()  # s = w + m + w(i,j)^c / y(c)
        self.SS: Dict[tuple, Var] = dict()  # ss = s * s

        # test变量（可选）
        # self.Q: Dict[tuple, Var] = dict()
        # self.Z: Dict[tuple, Var] = dict()

    def build_model(self):

        self._add_vars()
        self._set_obj()
        self._add_cons()

    def _add_vars(self):
        for c in range(self._ins.para.droneMaxGroup):
            name_y = 'y_' + str(c)
            name_medial_q = "medial_Q_" + str(c)

            self.Y[c] = self.model.addVar(lb=0,
                                          ub=self._ins.para.numberEachGroup,
                                          vtype=GRB.INTEGER,
                                          name=name_y,
                                          column=None,
                                          obj=0)

            self.medial_Q[c] = self.model.addVar(lb=0,
                                                 ub=self._ins.para.total_Q,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_medial_q,
                                                 column=None,
                                                 obj=0)

            for i in range(self._ins.vertexNum):
                # serve time
                name_u = "u_" + str(i) + "_" + str(c)
                self.U[i, c] = self.model.addVar(lb=self._ins.graph.vertexDict[i].readyTime,
                                                 ub=self._ins.graph.vertexDict[i].dueTime,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_u,
                                                 column=None,
                                                 obj=0)

                # load
                name_w = "w_" + str(i) + "_" + str(c)
                self.W[i, c] = self.model.addVar(lb=0,
                                                 ub=self._ins.para.total_Q,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_w,
                                                 column=None,
                                                 obj=0)

                # ride time
                name_r = "r_" + str(i) + "_" + str(c)
                self.R[i, c] = self.model.addVar(lb=0,
                                                 ub=self._ins.para.T,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_r,
                                                 column=None,
                                                 obj=0)

                # energy
                name_f = "f_" + str(i) + "_" + str(c)
                self.F[i, c] = self.model.addVar(lb=0,
                                                 ub=self._ins.para.B,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_f,
                                                 column=None,
                                                 obj=0)

                name_w_f = "w_f_" + str(i) + "_" + str(c)
                self.W_f[i, c] = self.model.addVar(lb=0,
                                                   ub=1e6,
                                                   vtype=GRB.CONTINUOUS,
                                                   name=name_w_f,
                                                   column=None,
                                                   obj=0)

                name_v = "v_" + str(i) + "_" + str(c)
                self.V[i, c] = self.model.addVar(lb=math.sqrt(self._ins.para.w_drone + self._ins.para.w_battery) ** 3,
                                                 ub=math.sqrt(
                                                     self._ins.para.w_drone + self._ins.para.w_battery + self._ins.para.total_Q) ** 3,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_v,
                                                 column=None,
                                                 obj=0)
                name_s = "s_" + str(i) + "_" + str(c)
                self.S[i, c] = self.model.addVar(lb=self._ins.para.w_drone + self._ins.para.w_battery,
                                                 ub=self._ins.para.w_drone + self._ins.para.w_battery + self._ins.para.total_Q,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_s,
                                                 column=None,
                                                 obj=0)
                name_ss = "ss_" + str(i) + "_" + str(c)
                self.SS[i, c] = self.model.addVar(lb=(self._ins.para.w_drone + self._ins.para.w_battery) ** 2,
                                                  ub=(self._ins.para.w_drone + self._ins.para.w_battery +
                                                      self._ins.para.total_Q) ** 2,
                                                  vtype=GRB.CONTINUOUS,
                                                  name=name_ss,
                                                  column=None,
                                                  obj=0)

                # arc
                for j in range(self._ins.vertexNum):
                    if (i, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[i, j].adj == 1:
                        name_x = "x_" + str(i) + "_" + str(j) + "_" + str(c)
                        self.X[i, j, c] = self.model.addVar(lb=0,
                                                            ub=1,
                                                            vtype=GRB.BINARY,
                                                            name=name_x,
                                                            column=None,
                                                            obj=0)

                        # self.Z[i, j, c] = self.model.addVar(lb=0,
                        #                                     ub=1e6,
                        #                                     vtype=GRB.CONTINUOUS,
                        #                                     name="z_" + str(i) + "_" + str(j) + "_" + str(c),
                        #                                     column=None,
                        #                                     obj=0)
                        # self.Q[i, j, c] = self.model.addVar(lb=0,
                        #                                     ub=1e6,
                        #                                     vtype=GRB.CONTINUOUS,
                        #                                     name="q_" + str(i) + "_" + str(j) + "_" + str(c),
                        #                                     column=None,
                        #                                     obj=0)

    def _set_obj(self):
        obj_1 = LinExpr()
        obj_1_coe: List[float] = list()
        obj_1_var: List[Var] = list()

        for c in range(self._ins.para.droneMaxGroup):
            obj_1_coe.append(self._ins.para.c_1)
            obj_1_var.append(self.Y[c])
        obj_1.addTerms(obj_1_coe, obj_1_var)

        obj_2 = LinExpr()
        obj_2_coe: List[float] = list()
        obj_2_var: List[Var] = list()
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum):
                for j in range(self._ins.vertexNum):
                    if (i, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[i, j].adj == 1:
                        obj_2_coe.append(self._ins.graph.arcDict[i, j].distance * self._ins.para.c_2)
                        obj_2_var.append(self.X[i, j, c])
        obj_2.addTerms(obj_2_coe, obj_2_var)

        self.obj = obj_1 + obj_2
        self.model.setObjective(self.obj, GRB.MINIMIZE)

    def _add_cons(self):

        # 在添加变量时设置了ub，这个 numberEachGroup 的约束可以不写
        lhs = LinExpr()
        lhs_coe = list()
        lhs_var = list()
        for c in range(self._ins.para.droneMaxGroup):
            name_con = "number of each group_" + str(c)
            self.cons[name_con] = self.model.addConstr(self.Y[c] <= self._ins.para.numberEachGroup,
                                                       name=name_con)

            lhs_coe.append(1)
            lhs_var.append(self.Y[c])
        lhs.addTerms(lhs_coe, lhs_var)
        name_con = "drone_number_no_more_droneNum"
        self.cons[0] = self.model.addConstr(
            lhs <= self._ins.droneNum,
            name=name_con
        )

        # 添加约束3  y_c 和 x_{ij}^c 的关系
        for c in range(self._ins.para.droneMaxGroup):
            lhs = LinExpr()
            lhs_coe = list()
            lhs_var = list()
            for j in range(1, self._ins.orderNum + 1):
                lhs_coe.append(1)
                lhs_var.append(self.X[0, j, c])
            lhs.addTerms(lhs_coe, lhs_var)
            name_con = "the relationship between x and y_" + str(c)
            self.cons[name_con] = self.model.addConstr(
                lhs <= self.Y[c],
                name=name_con
            )

        # 约束4 每一个pickup 点至少被访问一次
        for i in range(1, self._ins.vertexNum - 1):
            lhs = LinExpr()
            lhs_coe = list()
            lhs_var = list()
            for j in range(1, self._ins.vertexNum):
                if ((i, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[i, j].adj == 1):
                    for c in range(self._ins.para.droneMaxGroup):
                        lhs_coe.append(1)
                        lhs_var.append(self.X[i, j, c])
            lhs.addTerms(lhs_coe, lhs_var)
            name_con = "visit pickup point mare than one_" + str(i)
            self.cons[name_con] = self.model.addConstr(
                lhs == 1,
                name=name_con
            )

        # 约束 5  pickup 和 delivery 同时在一架无人机上
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(1, self._ins.orderNum + 1):
                cur_p = i
                cur_d = i + self._ins.orderNum
                lhs = LinExpr()
                lhs_coe = list()
                lhs_var = list()

                for j in range(self._ins.vertexNum):
                    if ((cur_p, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[cur_p, j].adj == 1):
                        lhs_coe.append(1)
                        lhs_var.append(self.X[cur_p, j, c])
                    if ((cur_d, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[cur_d, j].adj == 1):
                        lhs_coe.append(-1)
                        lhs_var.append(self.X[cur_d, j, c])
                lhs.addTerms(lhs_coe, lhs_var)

                name_con = "visit both pickup and delivery_" + str(cur_p) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    lhs == 0,
                    name=name_con
                )

        # 约束6 每架无人机从0 出发  回到 2n + 1  (虚拟的 0 或车场)
        for c in range(self._ins.para.droneMaxGroup):
            lhs_1 = LinExpr()
            lhs_1_coe = list()
            lhs_1_var = list()

            lhs_2 = LinExpr()
            lhs_2_coe = list()
            lhs_2_var = list()

            # visit_list = list(range(1, self._ins.orderNum + 1)) + [self._ins.vertexNum - 1]
            visit_list = list(range(self._ins.vertexNum))
            for j in visit_list:
                if (0, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[0, j].adj == 1:
                    lhs_1_coe.append(1)
                    lhs_1_var.append(self.X[0, j, c])
            lhs_1.addTerms(lhs_1_coe, lhs_1_var)
            name_con = "each drone starts at depot" + str(c)
            self.cons[name_con] = self.model.addConstr(
                lhs_1 == 1,
                name=name_con
            )

            visit_list = list(range(self._ins.orderNum + 1, self._ins.vertexNum - 1)) + [0]
            for i in visit_list:
                lhs_2_coe.append(1)
                lhs_2_var.append(self.X[i, self._ins.vertexNum - 1, c])
            lhs_2.addTerms(lhs_2_coe, lhs_2_var)
            name_con = "each drone end at depot" + str(c)
            self.cons[name_con] = self.model.addConstr(
                lhs_2 == 1,
                name=name_con
            )

            self.model.addConstr(
                lhs_1 == lhs_2,
                name='start = return'
            )

        # 约束 7 流平衡
        for c in range(self._ins.para.droneMaxGroup):
            for h in range(1, self._ins.vertexNum - 1):
                lhs = LinExpr()
                lhs_coe = list()
                lhs_var = list()

                for i in range(self._ins.vertexNum - 1):
                    if ((i, h) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[i, h].adj == 1):
                        lhs_coe.append(1)
                        lhs_var.append(self.X[i, h, c])

                for j in range(1, self._ins.vertexNum):
                    if ((h, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[h, j].adj == 1):
                        lhs_coe.append(-1)
                        lhs_var.append(self.X[h, j, c])
                lhs.addTerms(lhs_coe, lhs_var)
                name_con = "flow conversation_" + str(h) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    lhs == 0,
                    name=name_con
                )

        # 约束8  时间、载重 连续性约束
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                for j in range(1, self._ins.vertexNum):
                    if ((i, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[i, j].adj == 1):
                        name_con = "time_sub_tour_" + str(i) + "_" + str(j) + "_" + str(c)
                        self.cons[name_con] = self.model.addConstr(
                            self.U[i, c] + self._ins.graph.arcDict[i, j].travelTime - self.U[j, c] + self.BigM * (
                                    self.X[i, j, c] - 1) <= 0,
                            name=name_con
                        )

        # 约束 10 和 11   pickup and delivery 现后顺序约束  及  ride time  约束
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(1, self._ins.orderNum + 1):
                cur_p = i
                cur_d = i + self._ins.orderNum

                name_con = "order between pickup and delivery_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.U[cur_p, c] + self._ins.graph.arcDict[cur_p, cur_d].travelTime - self.U[cur_d, c] <= 0,
                    name=name_con
                )

                name_con = "ride time limit_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.U[cur_d, c] - self.U[cur_p, c] - self.R[cur_p, c] <= 0,
                    name=name_con
                )

                name_con = "ride time no larger T_" + str(c) + "_" + str(i)
                self.cons[name_con] = self.model.addConstr(
                    self.R[cur_p, c] <= self._ins.para.T,
                    name=name_con
                )

        # 约束12 载重 连续性约束
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                for j in range(1, self._ins.vertexNum - 1):
                    if ((i, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[i, j].adj == 1):
                        name_con = "payload_sub_tour_" + str(i) + "_" + str(j) + "_" + str(c)
                        self.cons[name_con] = self.model.addConstr(
                            self.W[j, c] >= self.W[i, c] + self._ins.graph.vertexDict[
                                j].demand - self._ins.para.total_Q * (1 - self.X[i, j, c]),
                            name=name_con
                        )

            name_con = "Q_c_" + str(c)
            self.cons[name_con] = self.model.addConstr(
                self.medial_Q[c] == self._ins.para.single_Q * self.Y[c],
                name=name_con
            )

            for i in range(self._ins.vertexNum):
                name_con = "w[i,c] <= Q_c_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.W[i, c] - self.medial_Q[c] <= 0,
                    name=name_con
                )

        # 约束14 和 15 energy consumption constraints  v = (w + m + w/y) ** (3/2)
        alf = math.sqrt(self._ins.para.Para_Gravity ** 3 * 1.0 / (
                2 * self._ins.para.Para_AirFluidDensity * self._ins.para.Para_SpinningBlade * self._ins.para.Para_Rotor))
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                for j in range(1, self._ins.vertexNum):
                    if ((i, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[i, j].adj == 1):
                        name_con = "energy_sub_route_" + str(i) + "_" + str(j) + "_" + str(c)
                        self.cons[name_con] = self.model.addConstr(
                            self.F[i, c] + alf * self.V[i, c] * self._ins.graph.arcDict[i, j].travelTime / (
                                    3600 * 1000) <= self.F[j, c] + self._ins.para.B * (1 - self.X[i, j, c]),
                            name=name_con
                        )

                        # self.model.addConstr(
                        #     self.F[i, c] <= 1e3 * (1 - self.X[i, j, c]),
                        # )

        # s = (w + m + w/y) 对 这个公式进行表达  (s - w_drone - m_battery) * y[c] = w[i, c]
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                name_con = "s=(w+m+w(ij)^c/y)_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.W[i, c] == self.Y[c] * (self.S[i, c] - self._ins.para.w_battery - self._ins.para.w_drone),
                    name=name_con
                )

        # v * v = s * s * s 由以下两个约束完成
        # v * v = ss * s
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                name_con = "v^2=ss*s_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.V[i, c] ** 2 == self.S[i, c] * self.SS[i, c],
                    name=name_con
                )

        # ss = s * s
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                name_con = "ss=s*s_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.SS[i, c] == self.S[i, c] ** 2,
                    name=name_con
                )

        # q = w /c
        # for c in range(self._ins.para.droneMaxGroup):
        #     for i in range(self._ins.vertexNum - 1):
        #         for j in range(1, self._ins.vertexNum):
        #             if ((i, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[i, j].adj == 1):
        #                 name_con = "q=(w+m+w(ij)^c/y)_" + str(i) + "_" + str(c)
        #                 self.model.addQConstr(
        #                     self.Q[i, j, c] * self.Y[c] == self.W[i, c] + (self._ins.para.w_battery + self._ins.para.w_drone) * self.Y[c],
        #                     name=name_con
        #                 )
        #                 # z = q ** 3/2
        #                 name_con = "q=(w+m+w(ij)^c/y)_" + str(i) + "_" + str(c)
        #                 self.model.addGenConstrPow(
        #                     self.Q[i, j, c], self.Z[i, j, c], 1.5,
        #                     name=name_con
        #                 )
        #
        #                 name_con = "energy_sub_route_" + str(i) + "_" + str(j) + "_" + str(c)
        #                 self.model.addQConstr(
        #                     self.F[i, c] + alf * self._ins.graph.arcDict[i, j].travelTime * (
        #                         self._ins.para.w_battery + self._ins.para.w_drone + self.Z[i, j, c]) <= self.F[
        #                         j, c] + self._ins.para.B * (1 - self.X[i, j, c]),
        #                     name=name_con
        #                 )

        # 约束 15
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum):
                name_con = "energy consumption no greater than_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.F[i, c] <= self._ins.para.B,
                    name=name_con
                )

    def solve_and_print_result_(self):

        self.model.Params.NonConvex = 2
        self.model.optimize()

        routeList = []
        droneNumEachGroup = []

        if self.model.status == GRB.OPTIMAL:
            print("Obj value: ", round(self.model.ObjVal, 4))
            print("********* Solution ***********")
            for c in range(self._ins.para.droneMaxGroup):
                if self.Y[c].x >= 0.98:
                    print("c-drone", c, "有", round(self.Y[c].x, 1), "架无人机，服务路径是：", end=" ")
                    droneNumEachGroup.append(abs(self.Y[c].x))
                    route = []
                    end = True
                    i = 0
                    route.append(0)
                    while end:
                        for j in range(1, self._ins.vertexNum):
                            if (i, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[i, j].adj == 1:
                                if self.X[i, j, c].x >= 0.5:
                                    route.append(j)
                                    i = j
                                    # break
                        if i == self._ins.vertexNum - 1:
                            end = False

                    print(route, "cost =", end=" ")
                    cost_1 = round(round(self.Y[c].x, 1) * self._ins.para.c_1, 2)
                    cost_2 = 0
                    for k in range(len(route) - 1):
                        cost_2 += self._ins.para.c_2 * self._ins.graph.arcDict[route[k], route[k + 1]].distance
                    cost_2 = round(cost_2, 2)
                    print(round(cost_1 + cost_2, 2), "Fixed cost = ", cost_1, "Travel cost = ", cost_2)
                    routeList.append(route)
                else:
                    print("c-drone", c, "有", round(self.Y[c].x, 1), "架无人机，空的路径是：", end=" ")
                    droneNumEachGroup.append(abs(self.Y[c].x))
                    # droneNumEachGroup.append(abs(self.Y[c].x))
                    route = []
                    end = True
                    i = 0
                    route.append(0)
                    while end:
                        for j in range(1, self._ins.vertexNum):
                            if (i, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[i, j].adj == 1:
                                if self.X[i, j, c].x >= 0.9:
                                    route.append(j)
                                    i = j
                                    break
                        if i == self._ins.vertexNum - 1:
                            end = False
                    print(route, "cost =", end=" ")
                    cost_1 = round(round(self.Y[c].x, 1) * self._ins.para.c_1, 2)
                    cost_2 = 0
                    for k in range(len(route) - 1):
                        cost_2 += self._ins.para.c_2 * self._ins.graph.arcDict[route[k], route[k + 1]].distance
                    cost_2 = round(cost_2, 2)
                    print(round(cost_1 + cost_2, 2), "Fixed cost = ", cost_1, "Travel cost = ", cost_2)
                    routeList.append(route)

        elif self.model.status == GRB.INFEASIBLE:
            print("模型不可行")
        elif self.model.status == GRB.UNBOUNDED:
            print("模型无界")
        else:
            print("模型不能求解，问题未知")

    def solve_and_print_result(self):
        self.model.Params.NonConvex = 2
        self.model.optimize()
        # self.model.computeIIS()
        # self.model.write('infeasible.ilp')

        routeList = []
        droneNumEachGroup = []
        routes = []

        if self.model.status == GRB.OPTIMAL:
            print("Obj value: ", round(self.model.ObjVal, 4))
            print("********* Solution ***********")
            for c in range(self._ins.para.droneMaxGroup):
                if self.Y[c].x >= 0.98:
                    print("c-drone", c, "有", round(self.Y[c].x, 1), "架无人机，服务路径是：", end=" ")
                    droneNumEachGroup.append(abs(self.Y[c].x))

                    cur_ver = 0
                    route = [cur_ver]
                    cost_travel = 0
                    while cur_ver != self._ins.vertexNum - 1:
                        for var_x in self.X:
                            if (self.X[var_x].X >= 0.98) and (var_x[-1] == c):
                                if var_x[0] == cur_ver:
                                    route.append(var_x[1])
                                    cur_ver = var_x[1]
                                    cost_travel += self._ins.graph.arcDict[
                                                       var_x[0], var_x[1]].distance * self._ins.para.c_2
                    cost_fixed = round(round(self.Y[c].X, 1) * self._ins.para.c_1)
                    routeList.append(route)
                    routes.append((abs(self.Y[c].x), route))
                    print(route, "cost =", end=" ")
                    print(round(cost_fixed + cost_travel, 2), "Fixed cost = ", cost_fixed, "Travel cost = ",
                          cost_travel)

                # energy
                for i in range(self._ins.vertexNum):
                    for j in range(self._ins.vertexNum):
                        if ((i, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[i, j].adj == 1):
                            if self.X[i, j, c].x >= 0.98:
                                print(f'{self.F[i, c].varName}={self.F[i, c].x}')
                #                 print(f'{self.V[i, c].varName}={self.V[i, c].x}')
                #                 print(f'{self.W[i, c].varName}={self.W[i, c].x}')
        # print()
        return [round(self.model.ObjVal, 4), self.model.ObjBound, self.model.status, self.model.Runtime, routes]
