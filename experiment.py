# -*- coding: utf-8 -*-
# @Time     : 2026-01-21
# @Author   : (patched)

import os
import random
import secrets
import json
import zipfile
import datetime
import math
import contextlib
import io
from typing import List, Optional

import numpy as np
import pandas as pd

from Ins.Instance import Instance
from Ins.Parameters import DEFAULT_DRONE_PARA, Parameters
from ALNS.InitialSol import Saving
from ALNS.ALNS import ALNS
from ALNS.IterativeDataRecords import Records
from ALNS.BaseFiles.Route import Route
from DR.DR_ALNS import STATE_MODE_FULL, STATE_MODE_NO_ENERGY_1


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

STAGE = "test"          # "train" | "test" | "all"
RUN_MODE = "all"        # "alns" | "dr" | "random" | "both" | "all"
DRLH_MODEL_LABEL = "DRLH50"

FIXED_SEEDS = [0]
N_RANDOM = 0

COMPUTE_GUROBI_ONCE = False
GUROBI_TIME_LIMIT = 3600

WRITE_RECORDS = True

TRAIN_BENCHMARK_SET = "pdp_400"
TEST_BENCHMARK_SET = "pdp_100"
PDP100_TEST_DATASETS = [
    f"{prefix}{series}{idx:02d}"
    for prefix in ("lc", "lr", "lrc")
    for series in (1, 2)
    for idx in range(1, 6)
]

TRAIN_BENCH_DIR = os.path.join(PROJECT_ROOT, "Benchmarks", TRAIN_BENCHMARK_SET)
TEST_BENCH_DIR = os.path.join(PROJECT_ROOT, "Benchmarks", TEST_BENCHMARK_SET)
TRAIN_DATASETS = None
TEST_DATASETS = PDP100_TEST_DATASETS
TRAIN_PREFIXES = ["lc1_4_", "lc2_4_", "lr1_4_", "lr2_4_", "lrc1_4_", "lrc2_4_"]
TEST_PREFIXES = None
TRAIN_SUFFIX_RANGES = None
TEST_SUFFIX_RANGES = None

ORDER_NUMS = [20, 30]
TRAIN_ORDER_NUM = 10
L_LIST = [4]

N_ENVS = 12
TOTAL_TIMESTEPS = 600_000
N_STEPS = 512
SAVE_EVERY_STEPS = 10_000
STATE_MODE = STATE_MODE_FULL
TEMP_ACTION_BINS = 10
TEMP_ACTION_LOW = 0.1
TEMP_ACTION_HIGH = 2.0
EXPERIMENT_TAG = "basic_7_state_temp_action"
EXPERIMENT_ROOT = os.path.join(PROJECT_ROOT, "result")
SB3_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "DRLH50.zip")

EPOCHS = 7
ITER_TIMES = 200
MAX_NO_IMPROVE = 7
MAX_COMPUTE_TIME = 3600
TOL_RATE = 0.05
CALIBRATED_B0 = 0.03

ALNS_VERBOSE = True   # 你想看 print 就 True

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

class DebugCallback(BaseCallback):
    def __init__(self, log_every=10_000, verbose=1, windowed=True):
        super().__init__(verbose)
        self.log_every = int(log_every)
        self.windowed = bool(windowed)

        self.nvec = None
        self.counts = None
        self._next_log = None

        # window accumulators
        self._reset_window_stats()

    def _reset_window_stats(self):
        self.obs_n = 0
        self.obs_sum = 0.0
        self.obs_sumsq = 0.0
        self.obs_zero = 0

        self.best_cost_sum = 0.0
        self.best_cost_n = 0

        self.accepted_sum = 0.0
        self.accepted_n = 0

    def _init_counts(self):
        # VecEnv 的 action_space 仍然是 MultiDiscrete，一般有 nvec
        nvec = getattr(self.training_env.action_space, "nvec", None)
        if nvec is None:
            self.nvec = None
            self.counts = None
            return
        self.nvec = np.asarray(nvec, dtype=int)
        self.counts = [np.zeros(int(n), dtype=np.int64) for n in self.nvec]

    def _on_training_start(self) -> None:
        self._init_counts()
        self._next_log = int(self.log_every)

    def _pick_obs(self):
        # 不同 SB3 版本 locals 命名不完全一致，做个稳健兜底
        obs = self.locals.get("new_obs", None)
        if obs is None:
            obs = self.locals.get("obs", None)
        if obs is None:
            obs = self.locals.get("observations", None)
        return obs

    def _accumulate_obs(self, obs):
        obs = np.asarray(obs)
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)

        self.obs_n += obs.size
        self.obs_sum += float(obs.sum())
        self.obs_sumsq += float((obs * obs).sum())
        self.obs_zero += int((np.abs(obs) < 1e-8).sum())

    def _accumulate_actions(self, actions):
        if self.counts is None:
            return
        a = np.asarray(actions)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        k = min(a.shape[1], len(self.counts))
        for j in range(k):
            idx = a[:, j].astype(int)
            idx = idx[(idx >= 0) & (idx < self.counts[j].shape[0])]
            np.add.at(self.counts[j], idx, 1)

    def _accumulate_infos(self, infos):
        if not infos:
            return
        for d in infos:
            if not isinstance(d, dict):
                continue
            bc = d.get("best_cost", None)
            if bc is not None and np.isfinite(bc):
                self.best_cost_sum += float(bc)
                self.best_cost_n += 1

            acc = d.get("accepted", None)
            if acc is not None:
                # accepted 可能是 bool/0/1
                self.accepted_sum += float(bool(acc))
                self.accepted_n += 1

    def _log_and_print(self):
        # obs stats
        if self.obs_n > 0:
            mean = self.obs_sum / self.obs_n
            var = max(0.0, self.obs_sumsq / self.obs_n - mean * mean)
            std = float(np.sqrt(var))
            zero_frac = float(self.obs_zero / self.obs_n)

            self.logger.record("debug/obs_zero_frac", zero_frac)
            self.logger.record("debug/obs_mean", float(mean))
            self.logger.record("debug/obs_std", float(std))

            if self.verbose:
                print(f"[debug] timesteps={self.num_timesteps} obs_zero_frac={zero_frac:.4f} mean={mean:.4f} std={std:.4f}")

        # info stats
        if self.best_cost_n > 0:
            bc_mean = self.best_cost_sum / self.best_cost_n
            self.logger.record("debug/best_cost_mean", float(bc_mean))
            if self.verbose:
                print(f"[debug] timesteps={self.num_timesteps} best_cost_mean={bc_mean:.4f}")

        if self.accepted_n > 0:
            acc_rate = self.accepted_sum / self.accepted_n
            self.logger.record("debug/accepted_rate", float(acc_rate))
            if self.verbose:
                print(f"[debug] timesteps={self.num_timesteps} accepted_rate={acc_rate:.4f}")

        # action stats
        if self.counts is not None:
            for j, cnt in enumerate(self.counts):
                tot = int(cnt.sum())
                if tot <= 0:
                    continue
                p = cnt / tot
                p_nz = p[p > 0]
                ent = float(-(p_nz * np.log(p_nz)).sum())  # 熵越低越塌缩

                self.logger.record(f"debug/action{j}_entropy", ent)

                if self.verbose:
                    top = np.argsort(-cnt)[:5]
                    top_str = ", ".join([f"{int(i)}:{int(cnt[i])}" for i in top])
                    print(f"[debug] timesteps={self.num_timesteps} action_dim{j} entropy={ent:.4f} top5={top_str}")

        if self.windowed:
            if self.counts is not None:
                for c in self.counts:
                    c.fill(0)
            self._reset_window_stats()

    def _on_step(self) -> bool:
        obs = self._pick_obs()
        if obs is not None:
            self._accumulate_obs(obs)

        actions = self.locals.get("actions", None)
        if actions is not None:
            self._accumulate_actions(actions)

        infos = self.locals.get("infos", None)
        if infos is not None:
            self._accumulate_infos(infos)

        # timesteps 到点就打（避免必须整除）
        if self._next_log is not None and self.num_timesteps >= self._next_log:
            self._log_and_print()
            self._next_log += int(self.log_every)

        return True



def set_all_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def safe_gap(obj, lb):
    if obj is None or lb is None:
        return None
    obj = float(obj)
    lb = float(lb)
    if not np.isfinite(obj) or not np.isfinite(lb) or abs(lb) < 1e-12:
        return None
    return abs(obj - lb) / abs(lb)


def nanmean(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def read_sb3_model_steps(model_path: str):
    """Return (num_timesteps, total_timesteps) from SB3 zip metadata."""
    try:
        with zipfile.ZipFile(model_path, "r") as zf:
            raw = zf.read("data").decode("utf-8", errors="ignore")
        obj = json.loads(raw)
        return obj.get("num_timesteps"), obj.get("_total_timesteps")
    except Exception:
        return None, None


def format_model_info(model_path: str) -> str:
    abs_path = os.path.abspath(model_path)
    if not os.path.exists(model_path):
        return f"path={abs_path} | missing"
    size = os.path.getsize(model_path)
    mtime = datetime.datetime.fromtimestamp(os.path.getmtime(model_path)).strftime("%Y-%m-%d %H:%M:%S")
    num_steps, total_steps = read_sb3_model_steps(model_path)
    return (
        f"path={abs_path} | size={size}B | mtime={mtime} | "
        f"num_timesteps={num_steps} | total_timesteps={total_steps}"
    )


def record_excel_path(out_dir: str, filepath: str, order_num: int, drone_num: int, suffix: str) -> str:
    file_base = os.path.splitext(os.path.basename(filepath))[0]
    today = datetime.date.today().strftime("%Y-%m-%d")
    name = f"{today}{file_base}OrderNum-{int(order_num)}-DroneNum-{int(drone_num)}-{suffix}.xlsx"
    return os.path.join(out_dir, name)


def read_existing_record_result(path: str, expected_l: Optional[int] = None) -> Optional[float]:
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_excel(path, sheet_name="Sheet1", header=None, nrows=12)
    except Exception as exc:
        print(f"[SKIP-CHECK] unreadable record, rerun: {path} | {exc}")
        return None

    try:
        if expected_l is not None:
            param_names = list(df.iloc[4].dropna())
            param_vals = list(df.iloc[5].dropna())
            params = dict(zip(param_names, param_vals))
            got_l = int(params.get("numberEachGroup"))
            if got_l != int(expected_l):
                print(f"[SKIP-CHECK] L mismatch, rerun: {path} | got={got_l}, expected={expected_l}")
                return None
        value = df.iloc[11, 0]
        value = float(value)
        if np.isfinite(value):
            return value
    except Exception as exc:
        print(f"[SKIP-CHECK] invalid record, rerun: {path} | {exc}")
        return None
    return None


def enable_random_baseline(alns_obj: ALNS):
    def _rand_destroy():
        return int(np.random.randint(len(alns_obj.removalOps)))

    def _rand_repair():
        return int(np.random.randint(len(alns_obj.repairOps)))

    alns_obj.select_destroy = _rand_destroy
    alns_obj.select_repair = _rand_repair
    alns_obj.update_weight = (lambda: None)


def list_benchmark_files(
    folder: str,
    datasets: Optional[List[str]] = None,
    prefixes: Optional[List[str]] = None,
    suffix_ranges: Optional[List[tuple]] = None,
):
    if datasets is not None:
        out = []
        for ds in datasets:
            if os.path.isabs(ds) or os.path.sep in ds or ds.lower().endswith(".txt"):
                p = ds if os.path.isabs(ds) else os.path.join(folder, ds)
            else:
                p = os.path.join(folder, f"{ds}.txt")
            if os.path.exists(p):
                out.append(p)
            else:
                print(f"[WARN] benchmark not found: {p}")
        return out

    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(".txt")
    ]
    files.sort()

    if prefixes:
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        prefixes = [p.lower() for p in prefixes]
        files = [
            f for f in files
            if os.path.splitext(os.path.basename(f))[0].lower().startswith(tuple(prefixes))
        ]

    if suffix_ranges:
        keep = []
        for f in files:
            stem = os.path.splitext(os.path.basename(f))[0].lower()
            num = ""
            i = len(stem) - 1
            while i >= 0 and stem[i].isdigit():
                num = stem[i] + num
                i -= 1
            if not num:
                continue
            val = int(num)
            if any(lo <= val <= hi for lo, hi in suffix_ranges):
                keep.append(f)
        files = keep

    return files


def build_instance(
    filepath: str,
    order_num: int,
    drone_para: dict,
    seed: Optional[int] = None,
    battery_budget: Optional[float] = None,
    c1: Optional[float] = None,
    c2: Optional[float] = None,
    records_dir: Optional[str] = None,
) -> Instance:
    if seed is not None:
        set_all_seeds(int(seed))
    para = Parameters()
    ins = Instance(para=para)
    ins.read_pdp_benchmark(filepath=filepath, drone_para=drone_para, order_num=int(order_num))
    if battery_budget is not None:
        ins.para.B = float(battery_budget)
    if c1 is not None:
        ins.para.c_1 = float(c1)
    if c2 is not None:
        ins.para.c_2 = float(c2)
    if records_dir is not None:
        ins.records_dir = records_dir
    ins.drone_para = dict(drone_para)
    ins.filepath = filepath
    return ins


def _single_order_route_energy(ins: Instance, order_id: int) -> float:
    order = ins.graph.orderDict[order_id]
    q = float(order.p.demand)
    y = int(math.ceil(q / float(ins.para.single_Q))) if q > 0 else 1
    y = max(1, min(y, int(ins.para.numberEachGroup)))

    route = [0, order.p.vertexID, order.d.vertexID, ins.vertexNum - 1]
    cur_load = 0.0
    cur_energy = 0.0
    for u, v in zip(route[:-1], route[1:]):
        arc = ins.graph.arcDict[u, v]
        cur_energy += Route.calc_energy(
            ins=ins,
            fleet_size=y,
            cur_load=cur_load,
            tra_time=arc.travelTime,
        )
        cur_load += float(ins.graph.vertexDict[v].demand)
    return float(cur_energy)


def calibrate_battery_budget(files: list, order_num: int, drone_para: dict) -> float:
    single_energies = []
    init_energies = []
    over_limit_routes = 0
    max_init_fleet_size = 0
    max_group_limit = int(Parameters().numberEachGroup)

    for filepath in files:
        ins = build_instance(filepath=filepath, order_num=order_num, drone_para=drone_para)
        ins.para.B = 1e9

        for order_id in ins.orderList:
            e = _single_order_route_energy(ins, order_id)
            if np.isfinite(e):
                single_energies.append(float(e))

        savings = Saving(ins=ins)
        ins.savings = savings
        with contextlib.redirect_stdout(io.StringIO()):
            ini_sol = savings.run()
        for route in ini_sol.routes.values():
            max_group_limit = int(ins.para.numberEachGroup)
            route_fleet = int(getattr(route, "fleetSize", 0) or 0)
            max_init_fleet_size = max(max_init_fleet_size, route_fleet)
            if route_fleet > int(ins.para.numberEachGroup):
                over_limit_routes += 1
            if getattr(route, "energyList", None):
                e = float(route.energyList[-1])
                if np.isfinite(e):
                    init_energies.append(e)

    if not single_energies:
        raise RuntimeError("battery calibration failed: no single-order energy samples")
    if not init_energies:
        raise RuntimeError("battery calibration failed: no initial-route energy samples")

    b_single = float(np.percentile(single_energies, 95))
    b_route = float(np.percentile(init_energies, 90)) / 0.85
    b0 = max(b_single, b_route)
    if not np.isfinite(b0) or b0 <= 0:
        raise RuntimeError(f"battery calibration failed: invalid B0={b0}")

    print(
        "[B-CALIB] "
        f"instances={len(files)} "
        f"single_samples={len(single_energies)} "
        f"init_samples={len(init_energies)} "
        f"B_single_p95={b_single:.6f} "
        f"B_route_p90_u85={b_route:.6f} "
        f"B0={b0:.6f}"
    )
    if over_limit_routes:
        print(
            "[B-CALIB][WARN] "
            f"initial solution has {over_limit_routes} routes over numberEachGroup="
            f"{max_group_limit}; max_init_fleet_size={max_init_fleet_size}"
        )
    return b0


def _ensure_grb_sol(grb_sol):
    # Records 用到 [0],[1],[2],[3],[-1]
    try:
        gs = list(grb_sol) if grb_sol is not None else []
    except Exception:
        gs = []

    while len(gs) < 5:
        gs.append(None)

    lb, ub = gs[0], gs[1]

    if ub is None and lb is None:
        lb = ub = 1.0
    elif ub is None:
        ub = lb
    elif lb is None:
        lb = ub

    if ub in (None, 0):
        ub = float(lb) if lb not in (None, 0) else 1.0
        if lb is None:
            lb = ub

    gs[0] = float(lb)
    gs[1] = float(ub)
    gs[2] = gs[2] if gs[2] is not None else "NA"
    gs[3] = float(gs[3] or 0.0)
    if gs[-1] is None:
        gs[-1] = "NA"
    return gs


def run_alns_once(
    ins: Instance,
    seed: int,
    alns_para: dict,
    *,
    mode: str,
    sb3_model=None,
    suffix: str = "",
    filepath: Optional[str] = None,
    drone_para: Optional[dict] = None,
    grb_sol: Optional[list] = None,
):
    set_all_seeds(int(seed))

    if filepath is None:
        filepath = getattr(ins, "filepath", "")
    if drone_para is None:
        drone_para = getattr(ins, "drone_para", None)

    if not isinstance(drone_para, dict) or "droneSpeed" not in drone_para:
        raise ValueError(f"invalid drone_para: {drone_para}")

    grb_sol = _ensure_grb_sol(grb_sol)

    savings = Saving(ins=ins)
    ins.savings = savings
    ini_sol = savings.run()

    alns = ALNS(ins=ins)
    try:
        alns.dr_agent = None
    except Exception:
        pass

    if mode == "rand":
        enable_random_baseline(alns)

    # keep removal-rate range consistent with training (if provided)
    try:
        alns.removalRateMin = float(alns_para.get("rate_low", alns.removalRateMin))
        alns.removalRateMax = float(alns_para.get("rate_high", alns.removalRateMax))
    except Exception:
        pass

    records = Records(
        f=filepath,
        ins=ins,
        grb_sol=grb_sol,
        ini_sol=str(ini_sol),
        alns=alns,
        drone_para=drone_para,
        suffix=suffix,
    )

    # 给你现在的 rec.records_to_excel(alns=rec.alns) 用
    try:
        records.alns = alns
    except Exception:
        pass

    if mode in ("alns", "rand"):
        alns.run_alns(ini_sol=ini_sol, para_settings=alns_para, records=records)
        best_cost = float(getattr(alns.bestSol, "totalCost", np.inf))
        return best_cost, records

    if mode == "dr":
        if sb3_model is None:
            raise ValueError("mode='dr' but sb3_model is None")

        from DR.DR_ALNS import vec_state

        st = alns.reset_search(ini_sol=ini_sol, para_settings=alns_para, records=records, reset_weights=True)
        obs = np.asarray(vec_state(st, state_mode=STATE_MODE), dtype=np.float32)

        done = False
        while not done:
            action, _ = sb3_model.predict(obs, deterministic=False)
            st, done, info = alns.step_once(action=action)
            obs = np.asarray(vec_state(st, state_mode=STATE_MODE), dtype=np.float32)

        # sync runtime for Excel output (DR path didn't call run_alns)
        alns.total_run_time = float(getattr(alns, "_sw_total_runtime", 0.0))

        best_cost = float(getattr(alns.bestSol, "totalCost", np.inf))
        return best_cost, records

    raise ValueError(f"unknown mode: {mode}")


def sb3_pretrain(train_files: list, order_num: int, out_dir: str):
    if not train_files:
        raise RuntimeError("no train files")

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor

    drone_para = dict(DEFAULT_DRONE_PARA)
    # 如果本次实验只跑一个 L，训练环境也使用同一个 L，避免“L=6 训练、L=4 测试”的口径偏移。
    if L_LIST and len(L_LIST) == 1 and L_LIST[0] is not None:
        drone_para["numberEachGroup"] = int(L_LIST[0])
    drone_para["demandScaleNumberEachGroup"] = 6
    drone_para["initialSolutionL"] = 2
    drone_para["B"] = float(CALIBRATED_B0)

    alns_para_train = {
        "epochs": 5,
        "iter_times": 200,
        "max_no_improve_iter": int(MAX_NO_IMPROVE),
        "max_compute_time": float("inf"),
        "tolerance_rate": float(TOL_RATE),
        "sa_T0": 2.0,
        "sa_Tmin": 0.1,
        "num_rate_bins": 10,
        "use_temp_bucket": True,
        "num_temp_bins": int(TEMP_ACTION_BINS),
        "temp_low": float(TEMP_ACTION_LOW),
        "temp_high": float(TEMP_ACTION_HIGH),
        "debug_order_check": True,
        "verbose": False,
    }

    from DR.DR_ALNS import make_sb3_env

    base_seed = 0
    env_fns = [
        make_sb3_env(
            benchmark_files=train_files,
            order_num=order_num,
            drone_para=drone_para,
            alns_para=alns_para_train,
            use_rate_bucket=True,
            num_rate_bins=10,
            rate_low=0.02,
            rate_high=0.10,
            use_temp_bucket=True,
            num_temp_bins=int(TEMP_ACTION_BINS),
            temp_low=float(TEMP_ACTION_LOW),
            temp_high=float(TEMP_ACTION_HIGH),
            reward_mode="paper",
            state_mode=STATE_MODE,
            seed=base_seed + i,
            rank=i,
        )
        for i in range(int(N_ENVS))
    ]

    if int(N_ENVS) > 1:
        env = SubprocVecEnv(env_fns, start_method="spawn")
    else:
        env = DummyVecEnv(env_fns)
    env = VecMonitor(env)

    os.makedirs(os.path.dirname(SB3_MODEL_PATH), exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        device="cpu",
        n_steps=int(N_STEPS),
        batch_size=512,
        n_epochs=4,
        learning_rate=2e-4,
        gamma=0.995,
        gae_lambda=0.97,
        clip_range=0.1,
        vf_coef=0.5,
        ent_coef=0.03,
        seed=base_seed,
    )

    ckpt_cb = CheckpointCallback(
        save_freq=int(SAVE_EVERY_STEPS),
        save_path=os.path.join(out_dir, "sb3_checkpoints"),
        name_prefix="dralns_ppo",
    )
    from stable_baselines3.common.callbacks import CallbackList

    debug_cb = DebugCallback(log_every=1000, verbose=1)

    callbacks = CallbackList([ckpt_cb, debug_cb])

    model.learn(total_timesteps=int(TOTAL_TIMESTEPS), progress_bar=True, callback=callbacks)

    model.save(SB3_MODEL_PATH)
    print(f"[OK] saved -> {SB3_MODEL_PATH}")


def evaluate_test(
    test_files: list,
    order_num: int,
    out_dir: str,
    l_value: Optional[int] = None,
    c1: Optional[float] = None,
    c2: Optional[float] = None,
    run_label: Optional[str] = None,
):
    if not test_files:
        print("[ERR] no test files found.")
        return

    run_plain = RUN_MODE in ("both", "alns", "all")
    run_dr = RUN_MODE in ("both", "dr", "all")
    run_random = RUN_MODE in ("both", "random", "all")

    sb3_model = None
    if run_dr:
        from stable_baselines3 import PPO
        if not os.path.exists(SB3_MODEL_PATH):
            print(f"[WARN] model not found: {SB3_MODEL_PATH}")
            run_dr = False
        else:
            print(f"[MODEL] {format_model_info(SB3_MODEL_PATH)}")
            sb3_model = PPO.load(SB3_MODEL_PATH, device="cpu")
            print(f"[OK] loaded: {SB3_MODEL_PATH}")

    drone_para = dict(DEFAULT_DRONE_PARA)
    if l_value is not None:
        drone_para["numberEachGroup"] = int(l_value)
    drone_para["demandScaleNumberEachGroup"] = 6
    drone_para["initialSolutionL"] = 2
    b0 = float(CALIBRATED_B0)
    print(f"[B-CALIB] using fixed unified test-pool B0={b0:.6f}")
    if l_value is not None:
        print(f"[L] using numberEachGroup={int(l_value)}")
    if c1 is not None or c2 is not None:
        print(f"[COST] using c1={float(c1) if c1 is not None else 'default'}, c2={float(c2) if c2 is not None else 'default'}")

    alns_para_eval = {
        "epochs": int(EPOCHS),
        "iter_times": int(ITER_TIMES),
        "max_no_improve_iter": int(MAX_NO_IMPROVE),
        "max_compute_time": int(MAX_COMPUTE_TIME),
        "tolerance_rate": float(TOL_RATE),
        "sa_T0": 2.0,
        "sa_Tmin": 0.1,
        "num_rate_bins": 10,
        "use_temp_bucket": True,
        "num_temp_bins": int(TEMP_ACTION_BINS),
        "temp_low": float(TEMP_ACTION_LOW),
        "temp_high": float(TEMP_ACTION_HIGH),
        "debug_order_check": True,
        "verbose": bool(ALNS_VERBOSE),
    }

    summary_rows = []
    os.makedirs(out_dir, exist_ok=True)

    def record_suffix(seed: int, method: str) -> str:
        # 每个 L 对应不同的约束强度和需求缩放，实例级 Records 文件也必须带 L 后缀。
        # 否则同一 dataset/seed/method 的 L=2、L=4、L=6 会写到同一个文件名里，后跑的结果覆盖先跑的结果。
        label = run_label or (f"L{int(l_value)}" if l_value is not None else None)
        base = f"seed{int(seed)}_{method}"
        return f"{base}_{label}" if label else base

    for filepath in test_files:
        ds = os.path.splitext(os.path.basename(filepath))[0]

        grb_result_cache = None
        status_str_cache, lb_val_cache, ub_val_cache = None, None, None

        alns_best_fixed, dr_best_fixed, rand_best_fixed = [], [], []
        rand_seeds = [secrets.randbelow(2**32) for _ in range(int(N_RANDOM))]
        seeds_to_run = list(FIXED_SEEDS) + rand_seeds

        for trial_idx, seed in enumerate(seeds_to_run):
            ins = build_instance(
                filepath=filepath,
                order_num=order_num,
                drone_para=drone_para,
                seed=int(seed),
                battery_budget=b0,
                c1=c1,
                c2=c2,
                records_dir=out_dir,
            )

            if COMPUTE_GUROBI_ONCE and grb_result_cache is None:
                from gurobipy import GRB
                from GrbModel.GrbModelBuilder import GrbModelBuilder

                grb = GrbModelBuilder(ins=ins)
                grb.build_model()
                grb.model.setParam(GRB.Param.TimeLimit, float(GUROBI_TIME_LIMIT))
                try:
                    grb.model.setParam(GRB.Param.Seed, int(FIXED_SEEDS[0]))
                except Exception:
                    pass

                grb_sol_info = grb.solve_and_print_result()
                grb_result_cache = grb_sol_info

                _status_map = {
                    GRB.OPTIMAL: "OPTIMAL",
                    GRB.TIME_LIMIT: "TIME_LIMIT",
                    GRB.INFEASIBLE: "INFEASIBLE",
                    GRB.INTERRUPTED: "INTERRUPTED",
                    GRB.INF_OR_UNBD: "INF_OR_UNBD",
                    GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",
                    GRB.SUBOPTIMAL: "SUBOPTIMAL",
                }
                try:
                    status_str_cache = _status_map.get(grb.model.Status, f"STATUS_{grb.model.Status}")
                except Exception:
                    status_str_cache = None
                try:
                    lb_val_cache = float(grb.model.ObjBound)
                except Exception:
                    lb_val_cache = None
                try:
                    ub_val_cache = float(grb.model.ObjVal) if grb.model.SolCount > 0 else None
                except Exception:
                    ub_val_cache = None

            row = {
                "dataset": ds,
                "orders": int(order_num),
                "trial": trial_idx,
                "seed": int(seed),
                "status": status_str_cache,
                "L": int(l_value) if l_value is not None else None,
                "B0": b0,
                "c_1": ins.para.c_1,
                "c_2": ins.para.c_2,
                "LB": lb_val_cache,
                "UB": ub_val_cache,
                "ALNS": None,
                "gap_ALNS": None,
                "DR_ALNS": None,
                "gap_DR_ALNS": None,
                "RAND_ALNS": None,
                "gap_RAND_ALNS": None,
            }

            if run_plain:
                suffix_alns = record_suffix(seed, "ALNS")
                record_path = record_excel_path(out_dir, filepath, order_num, ins.droneNum, suffix_alns)
                best_cost = read_existing_record_result(record_path, expected_l=l_value)
                if best_cost is not None:
                    print(f"[SKIP] existing ALNS record: {record_path} | obj={best_cost:.4f}")
                    rec = None
                else:
                    best_cost, rec = run_alns_once(
                        ins=ins,
                        seed=int(seed),
                        alns_para=alns_para_eval,
                        mode="alns",
                        suffix=suffix_alns,
                        filepath=filepath,
                        drone_para=drone_para,
                        grb_sol=grb_result_cache,
                    )
                row["ALNS"] = best_cost
                row["gap_ALNS"] = safe_gap(best_cost, lb_val_cache)
                if WRITE_RECORDS and rec is not None:
                    rec.records_to_excel(alns=rec.alns)
                if seed in FIXED_SEEDS:
                    alns_best_fixed.append(best_cost)

            if run_random:
                suffix_rand = record_suffix(seed, "RAND")
                record_path = record_excel_path(out_dir, filepath, order_num, ins.droneNum, suffix_rand)
                best_cost = read_existing_record_result(record_path, expected_l=l_value)
                if best_cost is not None:
                    print(f"[SKIP] existing RAND record: {record_path} | obj={best_cost:.4f}")
                    rec = None
                else:
                    best_cost, rec = run_alns_once(
                        ins=ins,
                        seed=int(seed),
                        alns_para=alns_para_eval,
                        mode="rand",
                        suffix=suffix_rand,
                        filepath=filepath,
                        drone_para=drone_para,
                        grb_sol=grb_result_cache,
                    )
                row["RAND_ALNS"] = best_cost
                row["gap_RAND_ALNS"] = safe_gap(best_cost, lb_val_cache)
                if WRITE_RECORDS and rec is not None:
                    rec.records_to_excel(alns=rec.alns)
                if seed in FIXED_SEEDS:
                    rand_best_fixed.append(best_cost)

            if run_dr:
                suffix_dr = record_suffix(seed, DRLH_MODEL_LABEL)
                record_path = record_excel_path(out_dir, filepath, order_num, ins.droneNum, suffix_dr)
                best_cost = read_existing_record_result(record_path, expected_l=l_value)
                if best_cost is not None:
                    print(f"[SKIP] existing DR record: {record_path} | obj={best_cost:.4f}")
                    rec = None
                else:
                    best_cost, rec = run_alns_once(
                        ins=ins,
                        seed=int(seed),
                        alns_para=alns_para_eval,
                        mode="dr",
                        sb3_model=sb3_model,
                        suffix=suffix_dr,
                        filepath=filepath,
                        drone_para=drone_para,
                        grb_sol=grb_result_cache,
                    )
                row["DR_ALNS"] = best_cost
                row["gap_DR_ALNS"] = safe_gap(best_cost, lb_val_cache)
                if WRITE_RECORDS and rec is not None:
                    rec.records_to_excel(alns=rec.alns)
                if seed in FIXED_SEEDS:
                    dr_best_fixed.append(best_cost)

            summary_rows.append(row)

        mean_alns = nanmean(alns_best_fixed) if run_plain else None
        mean_dr = nanmean(dr_best_fixed) if run_dr else None
        mean_rand = nanmean(rand_best_fixed) if run_random else None

        summary_rows.append(
            {
                "dataset": ds,
                "orders": int(order_num),
                "trial": "MEAN_FIXED",
                "seed": ",".join(map(str, FIXED_SEEDS)),
                "status": status_str_cache,
                "L": int(l_value) if l_value is not None else None,
                "B0": b0,
                "c_1": c1,
                "c_2": c2,
                "LB": lb_val_cache,
                "UB": ub_val_cache,
                "ALNS": mean_alns,
                "gap_ALNS": safe_gap(mean_alns, lb_val_cache) if run_plain else None,
                "DR_ALNS": mean_dr,
                "gap_DR_ALNS": safe_gap(mean_dr, lb_val_cache) if run_dr else None,
                "RAND_ALNS": mean_rand,
                "gap_RAND_ALNS": safe_gap(mean_rand, lb_val_cache) if run_random else None,
            }
        )

    if summary_rows:
        summary_labels = []
        if run_dr:
            summary_labels.append(DRLH_MODEL_LABEL)
        elif run_plain and run_random:
            summary_labels.append("ALNS_RAND_ALNS")
        elif run_plain:
            summary_labels.append("ALNS")
        elif run_random:
            summary_labels.append("RAND_ALNS")
        if run_label:
            summary_labels.append(run_label)
        suffix = f"_{'_'.join(summary_labels)}" if summary_labels else ""
        bench_name = os.path.basename(os.path.normpath(TEST_BENCH_DIR))
        out_path = os.path.join(out_dir, f"summary_results_{bench_name}_order{int(order_num)}_sb3{suffix}.xlsx")
        pd.DataFrame(summary_rows).to_excel(out_path, index=False)
        print(f"[OK] wrote: {out_path}")


def main():
    out_dir = EXPERIMENT_ROOT
    os.makedirs(out_dir, exist_ok=True)

    train_files = list_benchmark_files(TRAIN_BENCH_DIR, TRAIN_DATASETS, TRAIN_PREFIXES, TRAIN_SUFFIX_RANGES)
    test_files = list_benchmark_files(TEST_BENCH_DIR, TEST_DATASETS, TEST_PREFIXES, TEST_SUFFIX_RANGES)
    order_nums = [int(n) for n in ORDER_NUMS]

    if STAGE in ("train", "all"):
        train_order_num = int(TRAIN_ORDER_NUM)
        print("=" * 60)
        print("[STAGE] SB3 PRETRAIN")
        print("experiment:", EXPERIMENT_TAG, "| state_mode:", STATE_MODE)
        print("train_dir:", TRAIN_BENCH_DIR)
        print("n_train_files:", len(train_files))
        print("order_num:", train_order_num)
        print("n_envs:", N_ENVS, "| total_timesteps:", TOTAL_TIMESTEPS)
        sb3_pretrain(train_files=train_files, order_num=train_order_num, out_dir=out_dir)

    if STAGE in ("test", "all"):
        print("=" * 60)
        print("[STAGE] TEST EVAL")
        print("experiment:", EXPERIMENT_TAG, "| state_mode:", STATE_MODE)
        print("test_dir:", TEST_BENCH_DIR)
        print("n_test_files:", len(test_files))
        l_values = list(L_LIST) if L_LIST else [None]
        for order_num in order_nums:
            for l_value in l_values:
                run_label = f"L{int(l_value)}" if l_value is not None else None
                print("-" * 60)
                print(f"[ORDER-LOOP] order_num={order_num}")
                print(f"[L-LOOP] numberEachGroup={l_value}")
                evaluate_test(
                    test_files=test_files,
                    order_num=order_num,
                    out_dir=out_dir,
                    l_value=l_value,
                    run_label=run_label,
                )


if __name__ == "__main__":
    main()


