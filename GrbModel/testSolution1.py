# Institution：SRIBD
# Name: Yandong He
# TIME: 2024/10/26  16:47
import math


def testSolutionFeasibility(routeList, droneNumEachGroup, data):
    # 立即返回式判定，发现不可行直接return，result不会被覆盖
    if len(routeList) > data.droneMaxGroup:
        return False, "droneMaxGroup 约束没有满足"
    num = sum(droneNumEachGroup)
    if num > data.droneNum:
        return False, "droneNum 约束没有满足"
    # 载重
    for r in range(len(routeList)):
        payload = 0
        if len(routeList[r]) > 2:
            for i in range(len(routeList[r])):
                payload += data.orderDemand[routeList[r][i]]
                if payload > data.total_Q or payload > data.single_Q * droneNumEachGroup[r]:
                    joined_string = '-'.join(map(str, routeList[r]))
                    print("实际载重是：", payload, "最大允许载重：", data.total_Q, " or ",data.single_Q * droneNumEachGroup[r], "超载路径：", routeList[r])
                    return False, " payload 超了，超载路径是：" + joined_string


    # 时间 (时间窗 及 骑行时间）
    for r in range(len(routeList)):
        if len(routeList[r]) <= 2:
            continue
        arrivalTime = 0
        for i in range(len(routeList[r]) - 1):
            nodeID_1 = routeList[r][i]
            nodeID_2 = routeList[r][i + 1]
            travelTime = data.travelTime[nodeID_1][nodeID_2]
            arrivalTime += travelTime
            if arrivalTime > data.orderTWs[nodeID_2][1]:
                print("违反时间窗的路径、订单是：", routeList[r], routeList[r][i + 1])
                return False, " order timeWindwo 约束被违反了"

    # 骑行时间
    for r in range(len(routeList)):
        if len(routeList[r]) <= 2:
            continue
        for i in range(len(routeList[r]) - 1):
            if 0 < routeList[r][i] <= data.orderNum:
                rideTime = 0
                part_of_list = routeList[r][i:len(routeList[r])]
                for item in part_of_list:
                    if item != routeList[r][i] + data.orderNum:
                        rideTime += data.travelTime[routeList[r][i]][routeList[r][i + 1]]
                    else:
                        break
                if rideTime > data.T:
                    print("违反时间窗的路径、订单是：", routeList[r], routeList[r][i])
                    return False, " order ride time 约束被违反了"

    # 能耗
    alpha = math.sqrt(data.drone_g ** 3 / (2 * data.drone_ρ * data.drone_ς * data.drone_h))
    for c in range(len(routeList)):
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
                    print("违反能量消耗的路径、订单是：", routeList[c], routeList[c][i + 1])
                    return False, " order 能量消耗约束被违反了"
    return True, "一切正常"


