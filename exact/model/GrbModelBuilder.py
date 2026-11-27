"""Nonconvex mixed-integer quadratically constrained OPDP-C model."""
from exact.instance.Instance import Instance

from gurobipy import *

from typing import Dict, List, Optional

import math
from exact.model.BigM import calculate_arc_big_m, summarize_big_m


class GrbModelBuilder(object):

    def __init__(self,
                 ins: Instance, env=None):

        self._ins = ins
        # Time propagation shares this bound. Payload and energy use separate per-arc values.
        self.BigM = 7200
        self.load_big_m, self.energy_big_m = calculate_arc_big_m(self._ins)

        self.model = Model('OPDP-C', env=env)
        self.model.Params.NonConvex = 2
        self.obj = None

        self.X: Dict[tuple, Var] = dict()
        self.Y: Dict[int, Var] = dict()
        self.U: Dict[tuple, Var] = dict()
        self.W: Dict[tuple, Var] = dict()
        self.R: Dict[tuple, Var] = dict()
        self.F: Dict[tuple, Var] = dict()

        self.W_f: Dict[tuple, Var] = dict()

        self.cons: Dict[Optional, Optional] = dict()

        self.medial_Q = dict()

        self.V: Dict[tuple, Var] = dict()
        self.S: Dict[tuple, Var] = dict()
        self.SS: Dict[tuple, Var] = dict()

    def big_m_summary(self) -> Dict[str, float]:
        return summarize_big_m(self.load_big_m, self.energy_big_m)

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

                name_u = "u_" + str(i) + "_" + str(c)
                self.U[i, c] = self.model.addVar(lb=self._ins.graph.vertexDict[i].readyTime,
                                                 ub=self._ins.graph.vertexDict[i].dueTime,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_u,
                                                 column=None,
                                                 obj=0)

                name_w = "w_" + str(i) + "_" + str(c)
                self.W[i, c] = self.model.addVar(lb=0,
                                                 ub=self._ins.para.total_Q,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_w,
                                                 column=None,
                                                 obj=0)

                name_r = "r_" + str(i) + "_" + str(c)
                self.R[i, c] = self.model.addVar(lb=0,
                                                 ub=self._ins.para.T,
                                                 vtype=GRB.CONTINUOUS,
                                                 name=name_r,
                                                 column=None,
                                                 obj=0)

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

                for j in range(self._ins.vertexNum):
                    if (i, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[i, j].adj == 1:
                        name_x = "x_" + str(i) + "_" + str(j) + "_" + str(c)
                        self.X[i, j, c] = self.model.addVar(lb=0,
                                                            ub=1,
                                                            vtype=GRB.BINARY,
                                                            name=name_x,
                                                            column=None,
                                                            obj=0)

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

        for c in range(self._ins.para.droneMaxGroup):
            lhs_1 = LinExpr()
            lhs_1_coe = list()
            lhs_1_var = list()

            lhs_2 = LinExpr()
            lhs_2_coe = list()
            lhs_2_var = list()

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

        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                for j in range(1, self._ins.vertexNum - 1):
                    if ((i, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[i, j].adj == 1):
                        name_con = "payload_sub_tour_" + str(i) + "_" + str(j) + "_" + str(c)
                        self.cons[name_con] = self.model.addConstr(
                            self.W[j, c] >= self.W[i, c] + self._ins.graph.vertexDict[
                                j].demand - self.load_big_m[i, j] * (1 - self.X[i, j, c]),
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

        alf = math.sqrt(self._ins.para.Para_Gravity ** 3 * 1.0 / (
                2 * self._ins.para.Para_AirFluidDensity * self._ins.para.Para_SpinningBlade * self._ins.para.Para_Rotor))
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                for j in range(1, self._ins.vertexNum):
                    if ((i, j) in self._ins.graph.arcDict.keys()) and (self._ins.graph.arcDict[i, j].adj == 1):
                        name_con = "energy_sub_route_" + str(i) + "_" + str(j) + "_" + str(c)
                        self.cons[name_con] = self.model.addConstr(
                            self.F[i, c] + alf * self.V[i, c] * self._ins.graph.arcDict[i, j].travelTime / (
                                    3600 * 1000) <= self.F[j, c] + self.energy_big_m[i, j] * (
                                    1 - self.X[i, j, c]),
                            name=name_con
                        )

        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                name_con = "s=(w+m+w(ij)^c/y)_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.W[i, c] == self.Y[c] * (self.S[i, c] - self._ins.para.w_battery - self._ins.para.w_drone),
                    name=name_con
                )

        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                name_con = "v^2=ss*s_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.V[i, c] ** 2 == self.S[i, c] * self.SS[i, c],
                    name=name_con
                )

        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                name_con = "ss=s*s_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.SS[i, c] == self.S[i, c] ** 2,
                    name=name_con
                )

        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum):
                name_con = "energy consumption no greater than_" + str(i) + "_" + str(c)
                self.cons[name_con] = self.model.addConstr(
                    self.F[i, c] <= self._ins.para.B,
                    name=name_con
                )
