# Institution：SRIBD
# Name: Yandong He
# TIME: 2024/10/21  10:44
import math

# 数据类，存储无人机配送问题的相关参数和数据
class Data:
    orderNum = 0  # 订单数量
    droneNum = 0  # 无人机数量
    droneSpeed = 0  # 无人机速度
    drone_g = 0 # 重力加速度
    drone_ρ = 0 # 空气流体密度
    drone_ς = 0 # 螺旋桨圆盘面积
    drone_h = 0 # 无人机旋翼高度
    orderID = []  # 订单编号列表
    orderX = [] #(km)  # 订单X坐标
    orderY = []  # 订单Y坐标
    orderDemand = []  #(kg)  # 订单需求
    orderTWs = [] # (second)  # 订单时间窗
    disMatrix = [[]]  # 距离矩阵
    travelTime = [[]]  # 旅行时间矩阵
    c_1 = 22.4  # 单位飞机固定成本 （中通研究院 56000元 / 2500次 = 34.3元/次）
    c_2 = 0.595  # 无人机单位距离旅行成本 （中通研究院 29750元 / 50000km = 0.595）
    droneMaxGroup = 0  # 最大可用无人机组数
    numberEachGroup = 1  # 每组无人机数量
    T = 3600  # 总服务时间（秒）
    B = 2 # (kWh  0.27  cheng chun)  # 电池容量
    single_Q = 5 # (kg)  # 单架无人机最大载重
    total_Q = 25  # 总载重
    nodeNum = 0  # 节点总数
    w_drone = 2  # (kg)  # 无人机自重
    w_battery = 1  # (kg)  # 电池重量

# 读取数据文件，解析并填充Data类的属性
def readData (path):
    data = Data
    # 打开数据文件，按行读取
    with open(path, 'r', encoding='utf-8') as file:
        lines = file.readlines()
        # 读取第二行的一般参数
        general_data = lines[1].split()
        data.droneNum = int(general_data[0])  # 无人机数量
        data.orderNum = int(general_data[1])  # 订单数量
        data.droneSpeed = float(general_data[2])  # 无人机速度
        data.drone_g = float (general_data[3])  # 重力加速度
        data.drone_ρ = float(general_data[4])  # 空气密度
        data.drone_ς = float (general_data[5])  # 螺旋桨面积
        data.drone_h = float (general_data[6])  # 旋翼高度
        data.droneMaxGroup = data.droneNum  # 最大无人机组数初始化
        data.nodeNum = 2 * data.orderNum + 2  # 节点总数=2*订单数+2

        # 读取订单节点信息（编号、坐标、需求、时间窗）
        for line in lines[3:3 + data.orderNum * 2 + 2]:
            order_info = line.split()
            data.orderID.append(int(order_info[0]))  # 订单编号
            data.orderX.append(float(order_info[1]))  # X坐标
            data.orderY.append(float(order_info[2]))  # Y坐标
            data.orderDemand.append(float(order_info[3]))  # 需求
            tw = []
            tw.append(float(order_info[4]))  # 时间窗起点
            tw.append(float(order_info[5]))  # 时间窗终点
            data.orderTWs.append(tw)  # 添加到时间窗列表

    # 初始化距离矩阵和旅行时间矩阵
    data.disMatrix = [([0] * data.nodeNum) for p in range(data.nodeNum)]
    data.travelTime = [([0] * data.nodeNum) for p in range(data.nodeNum)]
    # 计算节点间距离和旅行时间
    for i in range(data.nodeNum):
        for j in range(data.nodeNum):
            if i != j :
                temp = (data.orderX[i] - data.orderX[j]) ** 2 + (data.orderY[i] - data.orderY[j]) ** 2
                data.disMatrix[i][j] = round(math.sqrt(temp), 4)  # km，欧氏距离
                data.travelTime[i][j] = round(data.disMatrix[i][j] * 3600.0 / data.droneSpeed, 4)  # (second)，按速度换算
            else:
                data.disMatrix[i][j] = 0  # 自己到自己距离为0
                data.travelTime[i][j] = 0  # 自己到自己时间为0

    # 计算每个订单的最大可用无人机组数（受载重限制）
    validNum = 0
    data.droneMaxGroup = data.droneNum
    for i in range(1, data.orderNum):
        validNum = data.droneNum - math.floor(data.orderDemand[i] / data.single_Q)
        if data.droneMaxGroup > validNum:
            data.droneMaxGroup = validNum
        else:
            continue
    return data
