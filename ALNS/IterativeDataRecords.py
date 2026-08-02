# -*- coding: utf-8 -*-
# @Time     : 2025-03-30-11:21
# -*- coding: utf-8 -*-
# @Time     : 2024-08-21-10:28
from Ins.Instance import Instance
from ALNS import ALNS
import datetime
import pandas as pd
import os

class Records(object):

    def __init__(self,
                 f,
                 ins: Instance,
                 grb_sol,
                 ini_sol,
                 alns,
                 drone_para,
                 suffix):
        """
        记录在一个完整的ALNS中的迭代过程
        :param f:
        :param drone_para:
        """
        self.ins = ins
        self.f = os.path.splitext(os.path.basename(f))[0]
        self.suffix = suffix
        self.insInfo = pd.DataFrame({'file': [self.f],
                                     'OrderNum': [ins.orderNum], 'DroneNum': [ins.droneNum]})
        self.energyInfo = pd.DataFrame({'droneSpeed': [drone_para['droneSpeed']], 'Gravity': [drone_para['Gravity']],
                                        'AirFluidDensity': [drone_para['AirFluidDensity']],
                                        'SpinningBlade': [drone_para['SpinningBlade']], 'Rotor': [drone_para['Rotor']]})
        self.droneInfo = pd.DataFrame({
            "c_1": [ins.para.c_1], "c_2": [ins.para.c_2],
            "droneMaxGroup": [ins.para.droneMaxGroup], "numberEachGroup": [ins.para.numberEachGroup],
            "T": [ins.para.T], "B": [ins.para.B], "single_Q": [ins.para.single_Q], "total_Q": [ins.para.total_Q],
            "w_drone": [ins.para.w_drone], "w_battery": [ins.para.w_battery],
            "benchmarkCapacity": [getattr(ins, "benchmarkCapacity", None)],
            "rawMaxDemand": [getattr(ins, "rawMaxDemand", None)],
            "demandScaleFactor": [getattr(ins, "demandScaleFactor", None)],
            "demandScaleNumberEachGroup": [getattr(ins.para, "demandScaleNumberEachGroup", None)],
            "initialSolutionL": [getattr(ins.para, "initialSolutionL", None)]
        })
        self.grbSol = pd.DataFrame(
            {'GRB OBJ(LB)': [grb_sol[0]], 'UB': [grb_sol[1]],
             'Gap_Gurobi (percent)': [round((grb_sol[1] - grb_sol[0]) / grb_sol[1], 5)],
             'Sol Status': [grb_sol[2]], 'GRB Runtime': [grb_sol[3]],
             'GRB Routes': [grb_sol[-1]]})
        self.alns_sol = dict()
        self.iniSol = pd.DataFrame({'Savings Solution': [ini_sol]})
        self.removalOps = pd.DataFrame({'Removal Ops': [alns.removalOps]})
        self.repairOps = pd.DataFrame({'Repair Ops': [alns.repairOps]})
        self.fleetOps = pd.DataFrame({'Fleet Ops': [alns.fleetOps]})
        self.destroy_bucket_counter = {}

        # is: 0-False, 1-True
        self.IterativeRecords = {
            'iteration times': list(),
            'op pair': list(),
            'fleet op pair': list(),
            'cur obj': list(),
            'cur route': list(),

            'sol obj': list(),     # 新增
            'sol route': list(),   # 新增

            'best obj': list(),
            'best route': list(),
            'removal ops wights': list(),
            'removal ops scores': list(),
            'repair ops wights': list(),
            'repair ops scores': list(),
            'fleet ops wights': list(),
            'fleet ops scores': list(),
            'run time': list(),
        }

        # self.removalOps = alns.removalOps
        # for i in range(len(alns.removalOps)):
        #     self.IterativeRecords = {
        #         f'{alns.removalOps[i]}': []
        #     }
        #
        # self.repairOps = alns.repairOps
        # for i in range(len(alns.repairOps)):
        #     self.IterativeRecords = {
        #         f'{alns.repairOps[i]}': []
        #     }
        #
        # self.fleetOps = alns.fleetOps
        # for i in range(len(alns.fleetOps)):
        #     self.IterativeRecords = {
        #         f'{alns.fleetOps[i]}': []
        #     }

    def append_numeric_result(self,
                              iter_time, op_pair, fleet_op,
                              cur_obj, cur_routes,sol_obj, sol_routes, best_obj, best_routes,
                              removal_op_weights, removal_op_scores,
                              repair_op_weights, repair_op_scores,
                              fleet_op_weights, fleet_op_scores,
                              run_time):
        self.IterativeRecords['iteration times'].append(iter_time)
        self.IterativeRecords['op pair'].append(op_pair)
        self.IterativeRecords['fleet op pair'].append(fleet_op)
        self.IterativeRecords['cur obj'].append(cur_obj)
        self.IterativeRecords['cur route'].append(cur_routes)
        self.IterativeRecords['sol obj'].append(sol_obj)       # 新增
        self.IterativeRecords['sol route'].append(sol_routes)  # 新增
        self.IterativeRecords['best obj'].append(best_obj)
        self.IterativeRecords['best route'].append(best_routes)
        self.IterativeRecords['removal ops wights'].append(removal_op_weights)
        self.IterativeRecords['removal ops scores'].append(removal_op_scores)
        self.IterativeRecords['repair ops wights'].append(repair_op_weights)
        self.IterativeRecords['repair ops scores'].append(repair_op_scores)
        self.IterativeRecords['fleet ops wights'].append(fleet_op_weights)
        self.IterativeRecords['fleet ops scores'].append(fleet_op_scores)
        self.IterativeRecords['run time'].append(run_time)

    def append_destroy_bucket(self, bucket_id):
        if bucket_id is None:
            return
        try:
            b = int(bucket_id)
        except Exception:
            return
        self.destroy_bucket_counter[b] = int(self.destroy_bucket_counter.get(b, 0)) + 1

    def records_to_excel(self,
                         alns: ALNS):
        records_dir = getattr(self.ins, "records_dir", None)
        if records_dir is None:
            records_dir = os.path.join(os.getcwd(), 'result')
        os.makedirs(records_dir, exist_ok=True)
        # 只保留数据文件名部分，避免拼接绝对路径
        file_base = os.path.basename(self.f)
        file_name = os.path.join(records_dir, f'{datetime.date.today().strftime("%Y-%m-%d")}{file_base}OrderNum-{self.ins.orderNum}-DroneNum-{self.ins.droneNum}-{self.suffix}.xlsx')

        self.alns_sol['ALNS Obj'] = [alns.bestSol.totalCost]
        self.alns_sol['run time'] = [alns.total_run_time]
        self.alns_sol['Gap_ALNS_UB'] = [(alns.bestSol.totalCost - self.grbSol.iloc[0]['UB'])]
        self.alns_sol['Gap_ALNS_UB (percent)'] = [round(
            (alns.bestSol.totalCost - self.grbSol.iloc[0]['UB']) / self.grbSol.iloc[0]['UB'], 5)]
        self.alns_sol['Gap_ALNS_LB'] = [(alns.bestSol.totalCost - self.grbSol.iloc[0]['GRB OBJ(LB)'])]
        self.alns_sol['Gap_ALNS_LB (percent)'] = [round(
            (alns.bestSol.totalCost - self.grbSol.iloc[0]['GRB OBJ(LB)']) / self.grbSol.iloc[0]['GRB OBJ(LB)'], 5)]
        self.alns_sol['ALNS routes'] = [alns.bestSol.routes]
        self.alns_sol = pd.DataFrame(self.alns_sol)

        with pd.ExcelWriter(file_name, engine='openpyxl') as writer:
            rows = 0
            # ins info
            self.insInfo.to_excel(writer, index=False, header=True, startrow=0, sheet_name='Sheet1')
            rows += 2
            # energy info
            self.energyInfo.to_excel(writer, index=False, header=True, startrow=rows, sheet_name='Sheet1')
            rows += len(self.energyInfo) + 1
            # drone info
            self.droneInfo.to_excel(writer, index=False, header=True, startrow=rows, sheet_name='Sheet1')
            rows += len(self.droneInfo) + 1
            # gurobi solution
            self.grbSol.to_excel(writer, index=False, header=True, startrow=rows, sheet_name='Sheet1')
            rows += len(self.grbSol) + 1
            # savings solution
            self.iniSol.to_excel(writer, index=False, header=True, startrow=rows, sheet_name='Sheet1')
            rows += len(self.iniSol) + 1
            # ALNS solution
            self.alns_sol.to_excel(writer, index=False, header=True, startrow=rows, sheet_name='Sheet1')
            rows += len(self.iniSol) + 1
            # Ops
            self.removalOps.to_excel(writer, index=False, header=True, startrow=rows + 2, sheet_name='Sheet1')
            self.repairOps.to_excel(writer, index=False, header=True, startrow=rows + 4, sheet_name='Sheet1')
            self.fleetOps.to_excel(writer, index=False, header=True, startrow=rows + 6, sheet_name='Sheet1')

            df = pd.DataFrame(self.IterativeRecords)
            df.to_excel(writer, index=False, header=True, startrow=rows + 8, sheet_name='Sheet1')
            # === 新增：算子调用次数汇总（写入新工作表 Ops Summary） ===
            from collections import Counter

            # 1) 从迭代记录里取出每次选择的算子 ID
            op_pairs = self.IterativeRecords.get('op pair', [])
            fleet_pairs = self.IterativeRecords.get('fleet op pair', [])

            # 移除/修复的 id 列表（跳过 '/'）
            rem_ids = [p[0] for p in op_pairs if isinstance(p, (list, tuple)) and len(p) == 2]
            rep_ids = [p[1] for p in op_pairs if isinstance(p, (list, tuple)) and len(p) == 2]
            # 车队算子 id 列表（有的迭代没有触发，用 '/' 占位）
            flt_ids = [fid for fid in fleet_pairs if isinstance(fid, int)]

            rem_cnt = Counter(rem_ids)
            rep_cnt = Counter(rep_ids)
            flt_cnt = Counter(flt_ids)

            # 2) 读取 ALNS 累计用时（若不存在则安全回退为 0）
            def safe_times(arr, n):
                try:
                    lst = list(arr)
                    if len(lst) < n: lst += [0.0] * (n - len(lst))
                    return lst[:n]
                except Exception:
                    return [0.0] * n

            rem_time = safe_times(getattr(alns, 'destroy_time_total', None), len(alns.removalOps))
            rep_time = safe_times(getattr(alns, 'repair_time_total',  None), len(alns.repairOps))
            flt_time = safe_times(getattr(alns, 'fleet_time_total',   None), len(alns.fleetOps))

            # 3) 组装 Summary 表
            rows = []
            for i, op in enumerate(alns.removalOps):
                name  = getattr(op, '__name__', str(op))
                calls = int(rem_cnt.get(i, 0))
                tot   = float(rem_time[i])
                rows.append({'Type': 'Removal', 'ID': i, 'Operator': name,
                            'Calls': calls, 'TotalTime(s)': round(tot, 6),
                            'AvgTime(s)': round(tot / calls, 6) if calls else None})

            for i, op in enumerate(alns.repairOps):
                name  = getattr(op, '__name__', str(op))
                calls = int(rep_cnt.get(i, 0))
                tot   = float(rep_time[i])
                rows.append({'Type': 'Repair', 'ID': i, 'Operator': name,
                            'Calls': calls, 'TotalTime(s)': round(tot, 6),
                            'AvgTime(s)': round(tot / calls, 6) if calls else None})

            for i, op in enumerate(alns.fleetOps):
                name  = getattr(op, '__name__', str(op))
                calls = int(flt_cnt.get(i, 0))
                tot   = float(flt_time[i])
                rows.append({'Type': 'Fleet', 'ID': i, 'Operator': name,
                            'Calls': calls, 'TotalTime(s)': round(tot, 6),
                            'AvgTime(s)': round(tot / calls, 6) if calls else None})

            summary_df = pd.DataFrame(rows).sort_values(['Type', 'ID']).reset_index(drop=True)
            summary_df.to_excel(writer, index=False, sheet_name='Ops Summary')

            # DR destroy-bucket final summary (no per-iteration write)
            if self.destroy_bucket_counter:
                total_calls = int(sum(self.destroy_bucket_counter.values()))
                bucket_rows = []
                for bid in sorted(self.destroy_bucket_counter.keys()):
                    calls = int(self.destroy_bucket_counter[bid])
                    bucket_rows.append({
                        'Destroy Bucket': int(bid),
                        'Calls': calls,
                        'Ratio': (calls / total_calls) if total_calls > 0 else 0.0
                    })
                pd.DataFrame(bucket_rows).to_excel(
                    writer, index=False, sheet_name='Destroy Bucket Summary'
                )
