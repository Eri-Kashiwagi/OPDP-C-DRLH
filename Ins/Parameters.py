# -*- coding: utf-8 -*-
# @Time     : 2025-01-03-15:41


DEFAULT_DRONE_PARA = {
    "droneSpeed": 3600,
    "Gravity": 9.81,
    "AirFluidDensity": 1.204,
    "SpinningBlade": 0.1,
    "Rotor": 6,
}


class Parameters(object):

    def __init__(self):

        """
        Mathematical Model
        """
        # Cost related
        self.c_1 = 100.0
        self.c_2 = 1.0

        # Energy related
        self.Para_Gravity = DEFAULT_DRONE_PARA["Gravity"]
        self.Para_AirFluidDensity = DEFAULT_DRONE_PARA["AirFluidDensity"]
        self.Para_SpinningBlade = DEFAULT_DRONE_PARA["SpinningBlade"]
        self.Para_Rotor = DEFAULT_DRONE_PARA["Rotor"]

        self.droneMaxGroup = 6
        self.numberEachGroup = 6
        self.totalDroneNumOverride = 50
        self.T = 3600
        self.B = 0.03
        self.single_Q = 2
        self.total_Q = self.single_Q * self.numberEachGroup
        # 货物需求缩放使用固定的基准编队规模，不能随实验中的 L 一起变化。
        # 否则 L=2/4/6 对比时，订单重量本身也会被改掉，三组结果不再是同一个算例。
        self.demandScaleNumberEachGroup = 6
        # 初始解统一用 L=2 构造，避免不同 L 实验从不同启发式起点出发。
        # 主搜索和修复算子仍使用 numberEachGroup 作为当前实验的真实 L。
        self.initialSolutionL = 2
        self.w_drone = 2.0
        self.w_battery = 2.0

        self.fixed_cost = 1000

        """
        Alns Algorithm
        """
        self.relatedness_w = {
            'distance': 9,
            'serveTime': 3,
            'load': 2,
        }

    def read_parameter(self, drone_para):
        if not isinstance(drone_para, dict):
            return

        self.Para_Gravity = float(drone_para.get("Gravity", drone_para.get("g", self.Para_Gravity)))
        self.Para_AirFluidDensity = float(
            drone_para.get("AirFluidDensity", drone_para.get("rho", self.Para_AirFluidDensity))
        )
        self.Para_SpinningBlade = float(
            drone_para.get("SpinningBlade", drone_para.get("zeta", self.Para_SpinningBlade))
        )
        self.Para_Rotor = float(drone_para.get("Rotor", drone_para.get("rotor", self.Para_Rotor)))

        if "single_Q" in drone_para:
            self.single_Q = float(drone_para["single_Q"])
        if "numberEachGroup" in drone_para:
            self.numberEachGroup = int(drone_para["numberEachGroup"])
        if "demandScaleNumberEachGroup" in drone_para:
            self.demandScaleNumberEachGroup = int(drone_para["demandScaleNumberEachGroup"])
        if "initialSolutionL" in drone_para:
            self.initialSolutionL = int(drone_para["initialSolutionL"])
        if "B" in drone_para and drone_para["B"] is not None:
            self.B = float(drone_para["B"])

        self.total_Q = self.single_Q * self.numberEachGroup
