# -*- coding: utf-8 -*-
# @Time     : 2025-03-11-17:50
from GrbModel.GrbModelBuilder import GrbModelBuilder
from Ins.Instance import Instance
from Ins.Parameters import Parameters
from Ins.common import *

filepath = '../Benchmarks/pdp_100/lc101.txt'
para = Parameters()
ins = Instance(para=para)

drone_para = {"droneSpeed": 150, "Gravity": 9.8, "AirFluidDensity": 1.204,
              "SpinningBlade": 0.0064, "Rotor": 4}

# ins.read_data(filepath=filepath)
# ins.calc_alpha()
# ins.graph.calc_arcs()
ins.read_pdp_benchmark(filepath=filepath,
                       drone_para=drone_para,
                       order_num=10)

grb = GrbModelBuilder(ins=ins)
grb.build_model()
grb.solve_and_print_result()

# grb.model.computeIIS()
# grb.model.write('grb_feasible.ilp')
# grb.model.write('new_grb.lp')

# route = [0, 3, 8, 5, 4, 10, 9, 11]
# check_route_feasible(ins=ins,
#                      route=route,
#                      fleet_size=2)
print()
