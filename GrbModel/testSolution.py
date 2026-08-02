# Institution：SRIBD
# Name: Yandong He
# TIME: 2024/10/26  16:47
import math


def testSolutionFeasibility(routeList, droneNumEachGroup, data):
    boolen = True
    result = {}

    if len(routeList) > data.droneMaxGroup:
        result = "droneMaxGroup 约束没有满足"
        boolen = False
    else:
        result = "一切正常"
    num = 0
    for item in droneNumEachGroup:
        num += item
    if num > data.droneNum:
        result = "droneNum 约束没有满足"
        boolen = False
    else:
        result = "一切正常"
    # 载重
    payload = 0
    flag = False
    for r in range(len(routeList)):
        if len(routeList[r]) > 2:
            for i in range(len(routeList[r])):
                payload += data.orderDemand[routeList[r][i]]
                if payload > data.total_Q or payload > data.single_Q * droneNumEachGroup[r]:
                    joined_string = '-'.join(map(str, routeList[r]))
                    result = " payload 超了，超载路径是：" + joined_string
                    print("实际载重是：", payload, "最大允许载重：", data.total_Q, " or ",data.single_Q * droneNumEachGroup[r], "超载路径：", routeList[r])
                    boolen = False
                    flag = True
                    break
                else:
                    continue
            if flag:
                break


    # 时间 (时间窗  及  骑行时间）
    flag = False
    for r in range(len(routeList)):
        if len(routeList[r]) <= 2:
            continue
        else:
            arrivalTime = 0
            for i in range(len(routeList[r]) - 1):
                nodeID_1 = routeList[r][i]
                nodeID_2 = routeList[r][i + 1]
                travelTime = data.travelTime[nodeID_1][nodeID_2]
                arrivalTime += travelTime
                if arrivalTime > data.orderTWs[nodeID_2][1]:
                    boolen = False
                    result = " order timeWindwo 约束被违反了"
                    print("违反时间窗的路径、订单是：", routeList[r], routeList[r][i + 1])
                    flag = False
                    break
                else:
                    continue
            if flag:
                break

    # 骑行时间
    flag = False
    for r in range(len(routeList)):
        if len(routeList[r]) <= 2:
            continue
        else:
            for i in range(len(routeList[r]) - 1):
                if 0 < routeList[r][i] and routeList[r][i] <= data.orderNum:
                    rideTime = 0
                    part_of_list = routeList[r][i:len(routeList[r])]
                    for item in part_of_list:
                        if item != routeList[r][i] + data.orderNum:
                            rideTime += data.travelTime[routeList[r][i]][routeList[r][i + 1]]
                        else:
                            break
                    if rideTime > data.T:
                        boolen = False
                        result = " order ride time 约束被违反了"
                        print("违反时间窗的路径、订单是：", routeList[r], routeList[r][i])
                        flag = False
                        break
                    else:
                        continue
                else:
                    continue
            if flag:
                break

    # 能耗
    flag = False
    alpha = math.sqrt(data.drone_g ** 3 / (2 * data.drone_ρ * data.drone_ς * data.drone_h))
    for c in range(data.droneMaxGroup):
        if len(routeList[c]) > 2:
            energyConsumption = 0
            payload = 0
            for i in range(len(routeList[c]) - 1):
                nodeID_1 = routeList[c][i]
                nodeID_2 = routeList[c][i + 1]
                travelTime = data.travelTime[nodeID_1][nodeID_2] / 3600
                payload += data.orderDemand[nodeID_1]
                totalPayload = math.sqrt(data.w_drone + data.w_battery + payload / droneNumEachGroup[c]) ** 3
                energyConsumption += alpha * totalPayload * travelTime / 1000
                if energyConsumption > data.B:
                    boolen = False
                    result = " order 能量消耗约束被违反了"
                    print("违反能量消耗的路径、订单是：", routeList[c], routeList[c][i + 1])
                    flag = False
                    break
                else:
                    continue
            if flag:
                break

    return boolen, result


from Ins.Instance import Instance
from gurobipy import *
class GrbModelBuilder2(object):

    def __init__(self,
                 ins: Instance):

        self._ins = ins

        self.model = Model("c_drones")
        self.model.Params.LogToConsole = True  # 显示求解过程
        self.model.Params.TimeLimit = 7200
        self.BigM = 7200

        # decision variable
        self.x = {}  # arc (i,j) 被无人机 c 访问
        self.y = {}  # c-drone c 配置的无人机数量
        self.u = {}  # c-drone c 服务节点 i 的时间
        self.w = {}  # c-drone c 离开 节点 i 后上的载重
        self.w_f = {}  # w 的辅助变量
        self.r = {}  # request p 的 ride time
        self.f = {}  # c-drone c 在节点 i 的累计能量消耗
        self.medial_Q = {}  # 记录 每个 c 下的 载重 min {data.tatal_Q, data.single_Q * y [c]}

        # 中间变量
        self.v = {}  # v = (w + m + w/y) ** (3/2)
        self.s = {}  # s = w + m + w(i,j)^c / y(c)
        self.ss = {}  # ss = s * s

    def build_model(self):
        self._add_vars()
        self._set_objective()
        self._add_cons()

    def _add_vars(self):

        for c in range(self._ins.droneNum):
            name = "y_" + str(c)
            name_medial_Q = "medial_Q_" + str(c)
            self.y[c] = self.model.addVar(lb=0, ub=self._ins.para.numberEachGroup, vtype=GRB.INTEGER, name=name)
            self.medial_Q[c] = self.model.addVar(lb=0, ub=self._ins.para.total_Q, vtype=GRB.CONTINUOUS,
                                                 name=name_medial_Q)
            for i in range(self._ins.vertexNum):
                name_u = "u_" + str(i) + "_" + str(c)
                name_r = "r_" + str(i) + "_" + str(c)
                name_f = "f_" + str(i) + "_" + str(c)
                name_w = "w_" + str(i) + "_" + str(c)
                name_w_f = "w_f_" + str(i) + "_" + str(c)
                name_v = "v_" + str(i) + "_" + str(c)
                name_s = "s_" + str(i) + "_" + str(c)
                name_ss = "ss_" + str(i) + "_" + str(c)
                self.u[i, c] = self.model.addVar(lb=0, ub=7200, vtype=GRB.CONTINUOUS, name=name_u)
                self.r[i, c] = self.model.addVar(lb=0, ub=self._ins.para.T, vtype=GRB.CONTINUOUS, name=name_r)
                self.f[i, c] = self.model.addVar(lb=0, ub=self._ins.para.B, vtype=GRB.CONTINUOUS, name=name_f)
                self.w[i, c] = self.model.addVar(lb=0, ub=self._ins.para.total_Q, vtype=GRB.CONTINUOUS, name=name_w)
                self.w_f[i, c] = self.model.addVar(vtype=GRB.CONTINUOUS, name=name_w_f)
                self.v[i, c] = self.model.addVar(lb=math.sqrt(self._ins.para.w_drone + self._ins.para.w_battery) ** 3,
                                                 ub=math.sqrt(
                                                     self._ins.para.w_drone + self._ins.para.w_battery + self._ins.para.total_Q) ** 3,
                                                 vtype=GRB.CONTINUOUS, name=name_v)
                self.s[i, c] = self.model.addVar(lb=self._ins.para.w_drone + self._ins.para.w_battery,
                                                 ub=self._ins.para.w_drone + self._ins.para.w_battery + self._ins.para.total_Q,
                                                 vtype=GRB.CONTINUOUS, name=name_s)
                self.ss[i, c] = self.model.addVar(lb=(self._ins.para.w_drone + self._ins.para.w_battery) ** 2,
                                                  ub=(
                                                             self._ins.para.w_drone + self._ins.para.w_battery + self._ins.para.total_Q) ** 2,
                                                  vtype=GRB.CONTINUOUS,
                                                  name=name_ss)
                for j in range(self._ins.vertexNum):
                    name_x = "x_" + str(i) + "_" + str(j) + "_" + str(c)
                    self.x[i, j, c] = self.model.addVar(lb=0, ub=1, vtype=GRB.BINARY, name=name_x)

    def _set_objective(self):

        # 定义 成本系数
        cost = [([0.0] * self._ins.vertexNum) for p in range(self._ins.vertexNum)]
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum):
                for j in range(self._ins.vertexNum):
                    if (i, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[i, j].adj == 1:
                        cost[i][j] = round(self._ins.para.c_2 * self._ins.graph.arcDict[i, j].distance, 4)

        # 定义模板函数定义一个线性表达式
        obj_1 = LinExpr(0)
        for c in range(self._ins.para.droneMaxGroup):
            obj_1.addTerms(self._ins.para.c_1, self.y[c])
        obj_2 = LinExpr(0)
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum):
                for j in range(self._ins.vertexNum):
                    if i != j:
                        obj_2.addTerms(cost[i][j], self.x[i, j, c])

        self.model.setObjective(obj_1 + obj_2, GRB.MINIMIZE)

    def _add_cons(self):

        # 添加约束 2 和  3   总的 无人机数量约束 以及 每一个y【c】 限制
        for c in range(self._ins.para.droneMaxGroup):
            self.model.addConstr(self.y[c] <= self._ins.para.numberEachGroup, name="number of each group_" + str(c))

        lhs = LinExpr(0)
        for c in range(self._ins.para.droneMaxGroup):
            lhs.addTerms(1, self.y[c])
        self.model.addConstr(lhs <= self._ins.droneNum, name="drone_number_no_more_droneNum")
        print("无人机数量：", self._ins.droneNum)

        # 添加约束3  y_c 和 x_{ij}^c 的关系
        for c in range(self._ins.para.droneMaxGroup):
            lhs = LinExpr(0)
            for j in range(1, self._ins.orderNum + 1):
                lhs.addTerms(1, self.x[0, j, c])
            self.model.addConstr(self.y[c] >= lhs, name="the relationship between x and y_" + str(c))

        # 约束4 每一个pickup 点至少被访问一次
        for i in range(1, self._ins.vertexNum - 1):
            lhs = LinExpr(0)
            for j in range(1, self._ins.vertexNum):
                for c in range(self._ins.para.droneMaxGroup):
                    if i != j:
                        lhs.addTerms(1, self.x[i, j, c])
            self.model.addConstr(lhs == 1, name="visit pickup point mare than one_" + str(i))

        # 约束 5  pickup 和 delivery 同时在一架无人机上
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(1, self._ins.orderNum + 1):
                lhs_1 = LinExpr(0)
                lhs_2 = LinExpr(0)
                for j in range(1, self._ins.vertexNum - 1):  # data.nodeNum
                    if i != j:
                        lhs_1.addTerms(1, self.x[i, j, c])
                for j in range(1, self._ins.vertexNum):
                    if i + self._ins.orderNum != j:
                        lhs_2.addTerms(1, self.x[i + self._ins.orderNum, j, c])
                self.model.addConstr(lhs_1 == lhs_2, name="visit both pickup and delivery_" + str(i) + "_" + str(c))

        # 约束6 每架无人机从0 出发  回到 2n + 1  (虚拟的 0 或车场)
        for c in range(self._ins.para.droneMaxGroup):
            lhs_1 = LinExpr(0)
            for j in range(1, self._ins.orderNum + 1):
                lhs_1.addTerms(1, self.x[0, j, c])
            for j in range(self._ins.vertexNum - 1, self._ins.vertexNum):
                lhs_1.addTerms(1, self.x[0, j, c])
            self.model.addConstr(lhs_1 == 1, name="each drone starts at depot" + str(c))

        for c in range(self._ins.para.droneMaxGroup):
            lhs_2 = LinExpr(0)
            for i in range(self._ins.orderNum + 1, self._ins.vertexNum - 1):
                lhs_2.addTerms(1, self.x[i, self._ins.vertexNum - 1, c])
            for i in range(0, 1):
                lhs_2.addTerms(1, self.x[i, self._ins.vertexNum - 1, c])
            self.model.addConstr(lhs_2 == 1, name="each drone end at depot" + str(c))

        # 约束 7 流平衡
        for c in range(self._ins.para.droneMaxGroup):
            for j in range(1, self._ins.vertexNum - 1):
                lhs_1 = LinExpr(0)
                for i in range(self._ins.vertexNum - 1):
                    if i != j:
                        lhs_1.addTerms(1, self.x[i, j, c])
                lhs_2 = LinExpr(0)
                for i in range(1, self._ins.vertexNum):
                    if j != i:
                        lhs_2.addTerms(1, self.x[j, i, c])
                self.model.addConstr(lhs_1 == lhs_2, name="flow conversation_" + str(j) + "_" + str(c))

        # 约束8 和 9  时间、载重 连续性约束 以及 时间窗
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                for j in range(1, self._ins.vertexNum):
                    if (i, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[i, j].adj == 1:
                        self.model.addConstr(
                            self.u[i, c] + self._ins.graph.arcDict[i, j].travelTime - self.u[
                                j, c] - self.BigM + self.BigM * self.x[i, j, c] <= 0,
                            name="time_sub_tour_" + str(i) + "_" + str(j) + "_" + str(c))

        # 约束 9 due time 约束
        for i in range(self._ins.vertexNum):
            for c in range(self._ins.para.droneMaxGroup):
                self.model.addConstr(self.u[i, c] <= self._ins.graph.vertexDict[i].dueTime,
                                     name=" due time_" + str(i) + "_" + str(c))  # 截至时间  可以提前到

        # 约束 10 和 11   pickup and delivery 现后顺序约束  及  ride time  约束
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(1, self._ins.orderNum + 1):
                if (i, i + self._ins.orderNum) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[
                    i, i + self._ins.orderNum].adj == 1:
                    self.model.addConstr(
                        self._ins.graph.arcDict[i, i + self._ins.orderNum].travelTime <= self.u[
                            i + self._ins.orderNum, c] -
                        self.u[i, c],
                        name="order between pickup and delivery_" + str(i) + "_" + str(c))
                    self.model.addConstr(self.u[i + self._ins.orderNum, c] - self.u[i, c] <= self.r[i, c],
                                         name="ride time limit_" + str(i) + "_" + str(c))
                    self.model.addConstr(self.r[i, c] <= self._ins.para.T,
                                         name=" ride time no larger T_" + str(c) + "_" + str(i))

        # 约束12 载重 连续性约束
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                for j in range(1, self._ins.vertexNum - 1):
                    if (i, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[i, j].adj == 1:
                        self.model.addConstr(self.w[j, c] >= self.w[i, c] + self._ins.graph.vertexDict[
                            j].demand - self._ins.para.total_Q * (1 - self.x[i, j, c]),
                                             name="payload_sub_tour_" + str(i) + "_" + str(j) + "_" + str(c))
        #  w [i, c] >= max {0, data.orderDemand[i]}
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum):
                self.model.addConstr(self.w[i, c] >= 0)
                # model.addConstr(w[i, c] >= data.orderDemand[i])
        # 计算 每一个c-drone 的 载重 medial_Q[c]  （单个无人机载重 * 每组c_drone的无人机个数）
        for c in range(self._ins.para.droneMaxGroup):
            self.model.addConstr(self.medial_Q[c] == self._ins.para.single_Q * self.y[c], name="Q_c_" + str(c))
        # w[i,c] <= min {medial_Q[c], medial_Q[c] + q[i]}
        a = 10
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum):
                self.model.addConstr(self.w[i, c] <= self.medial_Q[c], name=" w[i,c] <= Q_c_" + str(i) + "_" + str(c))
                # model.addConstr(w[i, c] <= medial_Q[c] + data.orderDemand[i], name=" w[i,c] <= Q_c + q[i]_" + str(i) + "_" + str(c))

        # 约束14 和 15 energy consumption constraints  v = (w + m + w/y) ** (3/2)
        alf = math.sqrt(self._ins.para.Para_Gravity ** 3 * 1.0 / (
                2 * self._ins.para.Para_AirFluidDensity * self._ins.para.Para_SpinningBlade * self._ins.para.Para_Rotor))
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                for j in range(1, self._ins.vertexNum):
                    if (i, j) in self._ins.graph.arcDict.keys() and self._ins.graph.arcDict[i, j].adj == 1:
                        self.model.addConstr(
                            self.f[i, c] + alf * self.v[i, c] * self._ins.graph.arcDict[i, j].travelTime / (
                                    3600 * 1000) <= self.f[j, c] + self._ins.para.B * (
                                    1 - self.x[i, j, c]),
                            name="energy_sub_route_" + str(i) + "_" + str(j) + "_" + str(c))

        # s = (w + m + w/y) 对 这个公式进行表达  (s - w_drone - m_battery) * y[c] = w[i, c]
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                self.model.addConstr(
                    self.w[i, c] == (self.s[i, c] - self._ins.para.w_battery - self._ins.para.w_drone) * self.Y[c],
                    name="s=(w+m+w(ij)^c/y)_" + str(i) + "_" + str(c))

        # v * v = s * s * s 由以下两个约束完成
        # v * v = ss * s
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                self.model.addConstr(self.v[i, c] ** 2 == self.s[i, c] * self.ss[i, c],
                                     name="v^2=ss*s_" + str(i) + "_" + str(c))

        # ss = s * s
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum - 1):
                self.model.addConstr(self.ss[i, c] == self.s[i, c] ** 2, name="ss=s*s_" + str(i) + "_" + str(c))

        # 约束 15
        for c in range(self._ins.para.droneMaxGroup):
            for i in range(self._ins.vertexNum):
                self.model.addConstr(self.f[i, c] <= self._ins.para.B,
                                     name=" energy consumption no greater than_" + str(i) + "_" + str(c))

    def solve_and_print(self):
        routeList = []
        droneNumEachGroup = []
        self.model.Params.NonConvex = 2
        self.model.optimize()

        if self.model.status == GRB.OPTIMAL:
            print("Obj value: ", round(self.model.ObjVal, 4))
            # print("********* Solution ***********")
            # for c in range(self._ins.para.droneMaxGroup):
            #     if self.y[(c)].x >= 0.98:
            #         print("c-drone", c, "有", round(self.y[(c)].x, 1), "架无人机，服务路径是：", end=" ")
            #         droneNumEachGroup.append(abs(self.y[(c)].x))
            #         route = []
            #         end = True
            #         i = 0
            #         route.append(0)
            #         while end:
            #             for j in range(1, self._ins.vertexNum):
            #                 if i != j:
            #                     if self.x[(i, j, c)].x >= 0.5:
            #                         route.append(j)
            #                         i = j
            #                         break
            #             if i == self._ins.vertexNum - 1:
            #                 end = False
            #         print(route, "cost =", end=" ")
            #         cost_1 = round(round(self.y[(c)].x, 1) * self._ins.para.c_1, 2)
            #         cost_2 = 0
            #         for k in range(len(route) - 1):
            #             cost_2 += self._ins.para.c_2 * self._ins.graph.arcDict[route[k], route[k + 1]].distance
            #         cost_2 = round(cost_2, 2)
            #         print(round(cost_1 + cost_2, 2), "Fixed cost = ", cost_1, "Travel cost = ", cost_2)
            #         routeList.append(route)
            # else:
            #     print("c-drone", c, "有", round(self.y[(c)].x, 1), "架无人机，空的路径是：", end=" ")
            #     droneNumEachGroup.append(abs(self.y[(c)].x))
            #     route = []
            #     end = True
            #     i = 0
            #     route.append(0)
            #     while end:
            #         for j in range(1, self._ins.vertexNum):
            #             if i != j:
            #                 if self.x[(i, j, c)].x >= 0.9:
            #                     route.append(j)
            #                     i = j
            #                     break
            #         if i == self._ins.vertexNum - 1:
            #             end = False
            #     print(route, "cost =", end=" ")
            #     cost_1 = round(round(self.y[(c)].x, 1) * self._ins.para.c_1, 2)
            #     cost_2 = 0
            #     for k in range(len(route) - 1):
            #         cost_2 += self._ins.para.c_2 * self._ins.graph.arcDict[route[k], route[k + 1]].distance
            #     cost_2 = round(cost_2, 2)
            #     print(round(cost_1 + cost_2, 2), "Fixed cost = ", cost_1, "Travel cost = ", cost_2)
            #     routeList.append(route)

        elif self.model.status == GRB.INFEASIBLE:
            print("模型不可行")
        elif self.model.status == GRB.UNBOUNDED:
            print("模型无界")
        else:
            print("模型不能求解，问题未知")