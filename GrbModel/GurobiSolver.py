# Institution：SRIBD
# Name: Yandong He
# TIME: 2024/10/21  10:44
import math

from gurobipy import *
import time
import ReadData as rd
import testSolution as ts


def solve (data):
    model = Model("c_drones")
    model.Params.LogToConsole = True  # 显示求解过程
    model.Params.TimeLimit = 7200
    BigM = 7200
    # decision variable
    x = {}  #  arc (i,j) 被无人机 c 访问
    y = {}  # c-drone c 配置的无人机数量
    u = {}  # c-drone c 服务节点 i 的时间
    w = {}  # c-drone c 离开 节点 i 后上的载重
    w_f  = {}  # w 的辅助变量
    r = {} # request p 的 ride time
    f = {} # c-drone c 在节点 i 的累计能量消耗
    medial_Q = {}  #  记录 每个 c 下的 载重 min {data.tatal_Q, data.single_Q * y [c]}

    # 中间变量
    v = {}  #  v = (w + m + w/y) ** (3/2)
    s = {}  # s = w + m + w(i,j)^c / y(c)
    ss = { } # ss = s * s

    for c in range(data.droneMaxGroup):
        name = "y_" + str(c)
        name_medial_Q = "medial_Q_" + str(c)
        y[c] = model.addVar(lb=0, ub=data.numberEachGroup, vtype=GRB.INTEGER, name=name)
        medial_Q[c] =  model.addVar(lb=0, ub=data.total_Q, vtype=GRB.CONTINUOUS, name=name_medial_Q)
        for i in range(data.nodeNum):
            name_u = "u_" + str(i) + "_" + str(c)
            name_r = "r_" + str(i) + "_" + str(c)
            name_f = "f_" + str(i) + "_" + str(c)
            name_w = "w_" + str(i) + "_" + str(c)
            name_w_f = "w_f_" + str(i) + "_" + str(c)
            name_v = "v_" + str(i) + "_" + str(c)
            name_s = "s_" + str(i) + "_" + str(c)
            name_ss = "ss_" + str(i) + "_" + str(c)
            u[i, c] = model.addVar(lb=0, ub=7200, vtype=GRB.CONTINUOUS, name=name_u)
            r[i, c] = model.addVar(lb=0, ub=data.T, vtype=GRB.CONTINUOUS, name=name_r)
            f[i, c] = model.addVar(lb=0, ub=data.B, vtype=GRB.CONTINUOUS, name=name_f)
            w[i, c] = model.addVar(lb=0, ub=data.total_Q, vtype=GRB.CONTINUOUS, name=name_w)
            w_f[i, c] = model.addVar(vtype=GRB.CONTINUOUS, name=name_w_f)
            v[i, c] = model.addVar(lb=math.sqrt(data.w_drone + data.w_battery) ** 3,
                                   ub=math.sqrt(data.w_drone + data.w_battery + data.total_Q) ** 3,
                                   vtype=GRB.CONTINUOUS, name=name_v)
            s[i, c] = model.addVar(lb=data.w_drone + data.w_battery, ub=data.w_drone + data.w_battery + data.total_Q,
                                   vtype=GRB.CONTINUOUS, name=name_s)
            ss[i, c] = model.addVar(lb=(data.w_drone + data.w_battery) ** 2,
                                    ub=(data.w_drone + data.w_battery + data.total_Q) ** 2, vtype=GRB.CONTINUOUS,
                                    name=name_ss)
            for j in range(2 * data.orderNum + 2):
                name_x = "x_" + str(i) + "_" + str(j) + "_" + str(c)
                x[i, j, c] = model.addVar(lb=0, ub=1,vtype=GRB.BINARY, name = name_x)

    # 定义 成本系数
    cost = [([0] * data.nodeNum) for p in range(data.nodeNum)]
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum):
            for j in range(data.nodeNum):
                cost [i][j] = round(data.c_2 * data.disMatrix[i][j], 4)

    # 定义模板函数定义一个线性表达式
    obj_1 = LinExpr(0)
    for c in range(data.droneMaxGroup):
        obj_1.addTerms(data.c_1, y[c])
    obj_2 = LinExpr(0)
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum):
            for j in range(data.nodeNum):
                if i != j:
                    obj_2.addTerms(cost[i][j], x[i, j, c])

    model.setObjective(obj_1 + obj_2 , GRB.MINIMIZE)

    # 添加约束 2 和  3   总的 无人机数量约束 以及 每一个y【c】 限制
    for c in range(data.droneMaxGroup):
        model.addConstr(y[c] <= data.numberEachGroup, name="number of each group_" + str(c))

    lhs = LinExpr(0)
    for c in range(data.droneMaxGroup):
        lhs.addTerms(1, y[c])
    model.addConstr(lhs <= data.droneNum, name="drone_number_no_more_droneNum")
    print("无人机数量：",data.droneNum)

    # 添加约束3  y_c 和 x_{ij}^c 的关系
    for c in range(data.droneMaxGroup):
        lhs = LinExpr(0)
        for j in range(1, data.orderNum + 1):
            lhs.addTerms(1, x[0, j, c])
        model.addConstr(y[c] >= lhs, name="the relationship between x and y_" + str(c))

    # 约束4 每一个pickup 点至少被访问一次
    for i in range(1, data.nodeNum - 1):
        lhs = LinExpr(0)
        for j in range(1, data.nodeNum):
            for c in range(data.droneMaxGroup):
                if i != j:
                    lhs.addTerms(1, x[i, j, c])
        model.addConstr(lhs == 1, name="visit pickup point mare than one_"+str(i))
    
    # 约束 5  pickup 和 delivery 同时在一架无人机上
    for c in range(data.droneMaxGroup):
        for i in range(1, data.orderNum + 1):
            lhs_1 = LinExpr(0)
            lhs_2 = LinExpr(0)
            for j in range(1, data.nodeNum - 1):  #  data.nodeNum
                if i != j:
                    lhs_1.addTerms(1, x[i, j, c])
            for j in range(1, data.nodeNum):
                if i + data.orderNum != j :
                    lhs_2.addTerms(1, x[i + data.orderNum, j, c])
            model.addConstr(lhs_1 == lhs_2, name="visit both pickup and delivery_"+str(i)+ "_"+str(c))
   
    # 约束6 每架无人机从0 出发  回到 2n + 1  (虚拟的 0 或车场)
    for c in range(data.droneMaxGroup):
        lhs_1 = LinExpr(0)
        for j in range(1, data.orderNum + 1):
            lhs_1.addTerms(1, x[0, j, c])
        for j in range(data.nodeNum - 1, data.nodeNum):
            lhs_1.addTerms(1, x[0, j, c])
        model.addConstr(lhs_1 == 1, name="each drone starts at depot"+ str(c))
   
    # 约束6 每架无人机从0 出发  回到 2n + 1  (虚拟的 0 或车场)
    for c in range(data.droneMaxGroup):
        lhs_2 = LinExpr(0)
        for i in range(data.orderNum + 1, data.nodeNum - 1):
            lhs_2.addTerms(1, x[i, data.nodeNum - 1, c])
        for i in range(0, 1):
            lhs_2.addTerms(1, x[i, data.nodeNum - 1, c])
        model.addConstr(lhs_2 == 1, name="each drone end at depot"+ str(c))
    
    # 约束 7 流平衡
    for c in range(data.droneMaxGroup):
        for j in range(1, data.nodeNum - 1):
            lhs_1 = LinExpr(0)
            for i in range(data.nodeNum - 1):
                if i != j:
                    lhs_1.addTerms(1, x[i, j, c])
            lhs_2 = LinExpr(0)
            for i in range(1, data.nodeNum):
                if j != i:
                    lhs_2.addTerms(1, x[j, i, c])
            model.addConstr(lhs_1 == lhs_2, name="flow conversation_"+ str(j)+"_"+str(c))

    
    # 约束8 和 9  时间、载重 连续性约束 以及 时间窗
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum - 1):
            for j in range(1, data.nodeNum):
                if i != j:
                    model.addConstr(
                        u[i, c] + data.travelTime[i][j] - u[j, c] - BigM + BigM * x[i, j, c] <= 0,
                        name="time_sub_tour_" + str(i) + "_" + str(j) + "_" + str(c))

    # 约束 9 due time 约束
    for i in range(data.nodeNum):
        for c in range(data.droneMaxGroup):
            model.addConstr(u[i, c] <= data.orderTWs[i][1], name=" due time_" + str(i) + "_" + str(c))  # 截至时间  可以提前到
            model.addConstr(u[i, c] >= data.orderTWs[i][0], name=" ready time_" + str(i) + "_" + str(c))


    # 约束 10 和 11   pickup and delivery 现后顺序约束  及  ride time  约束
    for c in range(data.droneMaxGroup):
        for i in range(1, data.orderNum + 1):
            model.addConstr(data.travelTime[i][i + data.orderNum] <= u[i + data.orderNum, c] - u[i, c],
                            name="order between pickup and delivery_" + str(i) + "_" + str(c))
            model.addConstr(u[i + data.orderNum, c] - u[i, c] <= r[i, c],
                            name="ride time limit_" + str(i) + "_" + str(c))
            model.addConstr(r[i, c] <= data.T, name=" ride time no larger T_" + str(c) + "_" + str(i))


    # 约束12 载重 连续性约束
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum - 1):
            for j in range(1, data.nodeNum - 1):
                if i != j:
                    model.addConstr(w[j,c] >= w[i, c] + data.orderDemand[j] - data.total_Q * (1 - x[i, j, c]),
                        name="payload_sub_tour_" + str(i) + "_" + str(j) + "_" + str(c))
    #  w [i, c] >= max {0, data.orderDemand[i]}
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum ):
            model.addConstr(w[i, c] >= 0)
            #model.addConstr(w[i, c] >= data.orderDemand[i])
    # 计算 每一个c-drone 的 载重 medial_Q[c]  （单个无人机载重 * 每组c_drone的无人机个数）
    for c in range(data.droneMaxGroup):
        model.addConstr(medial_Q[c] == data.single_Q * y[c], name="Q_c_" + str(c))
    # w[i,c] <= min {medial_Q[c], medial_Q[c] + q[i]}
    a = 10
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum):
            model.addConstr(w[i, c] <= medial_Q[c], name=" w[i,c] <= Q_c_" + str(i) + "_" + str(c))
            #model.addConstr(w[i, c] <= medial_Q[c] + data.orderDemand[i], name=" w[i,c] <= Q_c + q[i]_" + str(i) + "_" + str(c))


    # 约束14 和 15 energy consumption constraints  v = (w + m + w/y) ** (3/2)
    alf = math.sqrt(data.drone_g ** 3 * 1.0 / (2 * data.drone_ρ * data.drone_ς * data.drone_h))
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum - 1):
            for j in range(1, data.nodeNum):
                if i != j:
                    model.addConstr(f[i, c] + alf * v[i, c] * data.travelTime[i][j] / (3600 * 1000) <= f[j, c] + data.B * (1 - x[i, j, c]),
                                    name="energy_sub_route_" + str(i) + "_" + str(j) + "_" + str(c))
    
    # s = (w + m + w/y) 对 这个公式进行表达  (s - w_drone - m_battery) * y[c] = w[i, c]
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum - 1):
            model.addConstr(w[i, c] == (s[i, c] - data.w_battery - data.w_drone) * y[c],name="s=(w+m+w(ij)^c/y)_" + str(i) + "_" + str(c))

    # v * v = s * s * s 由以下两个约束完成
    # v * v = ss * s
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum - 1):
          model.addConstr(v[i, c] ** 2 == s[i, c] * ss[i, c],name="v^2=ss*s_" + str(i) + "_" +  str(c))

    # ss = s * s
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum - 1):
                model.addConstr(ss[i, c] == s[i, c] ** 2,name="ss=s*s_" + str(i) + "_" + str(c))

    # 约束 15
    for c in range(data.droneMaxGroup):
        for i in range(data.nodeNum):
            model.addConstr(f[i, c] <= data.B, name=" energy consumption no greater than_" + str(i) + "_" + str(c))


    model.write("c_drone_model.lp")


    routeList = []
    droneNumEachGroup = []
    model.Params.NonConvex = 2
    model.optimize()




    if model.status == GRB.OPTIMAL:
        print("Obj value: ", round(model.ObjVal, 4))
        print("********* Solution ***********")
        for c in range(data.droneMaxGroup):
            if y[(c)].x >= 0.98:
                print("c-drone", c, "有", round(y[(c)].x, 1), "架无人机，服务路径是：", end=" ")
                droneNumEachGroup.append(abs(y[(c)].x))
                route = []
                end = True
                i = 0
                route.append(0)
                while end:
                    for j in range(1, data.nodeNum):
                        if i != j:
                            if x[(i, j, c)].x >= 0.5:
                                route.append(j)
                                i = j
                                break
                    if i == data.nodeNum - 1:
                        end = False
                print(route,"cost =",end=" ")
                cost_1 = round(round(y[(c)].x, 1) * data.c_1,2)
                cost_2 = 0
                for k in range(len(route) - 1):
                    cost_2 += data.c_2 * data.disMatrix[route[k]][route[k+1]]
                cost_2 = round(cost_2, 2)
                print(round(cost_1 + cost_2,2),"Fixed cost = ", cost_1, "Travel cost = ", cost_2)
                routeList.append(route)
            else:
                print("c-drone", c, "有", round(y[(c)].x, 1), "架无人机，空的路径是：", end=" ")
                droneNumEachGroup.append(abs(y[(c)].x))
                route = []
                end = True
                i = 0
                route.append(0)
                while end:
                    for j in range(1, data.nodeNum):
                        if i != j:
                            if x[(i, j, c)].x >= 0.9:
                                route.append(j)
                                i = j
                                break
                    if i == data.nodeNum - 1:
                        end = False
                print(route, "cost =", end=" ")
                cost_1 = round(round(y[(c)].x, 1) * data.c_1, 2)
                cost_2 = 0
                for k in range(len(route) - 1):
                    cost_2 += data.c_2 * data.disMatrix[route[k]][route[k + 1]]
                cost_2 = round(cost_2, 2)
                print(round(cost_1 + cost_2, 2), "Fixed cost = ", cost_1, "Travel cost = ", cost_2)
                routeList.append(route)
        # 测试得到的解 是否 满足所有的约束
        result = ts.testSolutionFeasibility(routeList, droneNumEachGroup, data)
        if result[0]:
            print("得到的解通过了测试，满足各种约束")
        else:
            print("得到的解没通过测试，这个约束有问题：", result[1])
    elif model.status == GRB.INFEASIBLE:
        print("模型不可行")
    elif model.status == GRB.UNBOUNDED:
        print("模型无界")
    else:
        print("模型不能求解，问题未知")


data = rd.Data
filepath = '../Benchmarks/A/A2_5_5'
data = rd.readData(filepath)
print("*************  solve procedure *************")
startTime = time.time()
solve(data)
endTime = time.time()
execution_time = endTime - startTime
print("程序运行时间为：", round(execution_time,2), "秒")