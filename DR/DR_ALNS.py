# -*- coding: utf-8 -*-
"""DR-ALNS (SB3/Gym adapter)

你要对齐 DR-ALNS 官方（SB3）训练口径：
- 不再使用你们自写的 DRPPO；
- 把 ALNS 的一次迭代（destroy+repair+SA accept + 可选 fleet）当作 Gym 环境的一个 step；
- 用 Stable-Baselines3 (SB3) 的 PPO/A2C 等算法进行预训练。

按你的要求：
- **state 精简**：SB3 只使用最基础的 7 个搜索状态特征。
- **action 恢复原文形式**：使用 (destroy_id, repair_id, q_bin, T_bin)。

本文件提供：
- BucketCfg + `rate_from_bin` / `temp_from_bin`（供 `ALNS.step_once()` 消费）
- `vec_state(state_dict) -> np.ndarray(shape=(7,), dtype=float32)`
- `DRALNSGymEnv`：Gym/Gymnasium 环境（env.step == ALNS.step_once）
- （可选）create_vec_env / train_sb3_ppo：帮你快速接上 SB3

依赖说明：
- gymnasium/gym、stable_baselines3 都做了“可选导入”。你项目环境装好即可运行。

"""

from __future__ import annotations

import importlib
import math
import os
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

# -----------------------------
# Optional gym / gymnasium
# -----------------------------
_GYM_API = None
try:
    import gymnasium as gym  # type: ignore
    from gymnasium import spaces  # type: ignore

    _GYM_API = "gymnasium"
except Exception:
    try:
        import gym  # type: ignore
        from gym import spaces  # type: ignore

        _GYM_API = "gym"
    except Exception:
        gym = None  # type: ignore
        spaces = None  # type: ignore
        _GYM_API = None


# =============================
# 1) Bucket config & mappings
# =============================

@dataclass(frozen=True)
class BucketCfg:
    """离散桶到连续超参的映射配置（保持与你旧版 DRPPO cfg 口径一致）。"""

    # removal-rate bucket
    use_rate_bucket: bool = True
    num_rate_bins: int = 10
    rate_low: float = 0.02
    rate_high: float = 0.10

    # SA-temperature bucket
    use_temp_bucket: bool = False
    num_temp_bins: int = 40
    temp_low: float = 0.1
    temp_high: float = 5.0


def _clip_int(x: int, lo: int, hi: int) -> int:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def rate_from_bin(q_bin: int, cfg: BucketCfg) -> float:
    """把离散 q_bin 映射成 removal_rate（线性分桶）。"""
    if (not cfg.use_rate_bucket) or cfg.num_rate_bins <= 1:
        return float(0.5 * (cfg.rate_low + cfg.rate_high))
    q = _clip_int(int(q_bin), 0, int(cfg.num_rate_bins) - 1)
    t = float(q) / float(max(1, int(cfg.num_rate_bins) - 1))
    return float(cfg.rate_low + t * (cfg.rate_high - cfg.rate_low))


def temp_from_bin(T_bin: int, cfg: BucketCfg) -> float:
    """把离散 T_bin 映射成 SA 温度（线性分桶）。"""
    if (not cfg.use_temp_bucket) or cfg.num_temp_bins <= 1:
        return float(0.5 * (cfg.temp_low + cfg.temp_high))
    b = _clip_int(int(T_bin), 0, int(cfg.num_temp_bins) - 1)
    t = float(b) / float(max(1, int(cfg.num_temp_bins) - 1))
    return float(cfg.temp_low + t * (cfg.temp_high - cfg.temp_low))


def patch_alns_bucket_functions() -> None:
    """把 rate_from_bin/temp_from_bin 注入到 ALNS 模块全局命名空间里。

    你现在的 ALNS.step_once() 里直接引用了全局符号 rate_from_bin/temp_from_bin。
    为了避免你再改 ALNS 文件，这里用 monkey-patch 的方式把函数挂进去。
    """
    candidates = [
        "ALNS.ALNS",  # 项目常见结构：from ALNS.ALNS import ALNS
        "ALNS",       # 有些项目把 ALNS.py 放在顶层
    ]
    for mod_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            setattr(mod, "rate_from_bin", rate_from_bin)
            setattr(mod, "temp_from_bin", temp_from_bin)
        except Exception:
            continue


# =============================
# 2) State vectorization (7-d)
# =============================

OBS_DIM = 7
STATE_MODE_FULL = "full"
STATE_MODE_NO_ENERGY_1 = "no_energy_1"


def vec_state(state: Dict[str, float], state_mode: str = STATE_MODE_FULL) -> np.ndarray:
    """把 ALNS.get_state() 产出的 dict 转成 (7,) float32。

    当前只保留最基础的搜索过程状态：
    0 best_improved, 1 current_accepted, 2 current_improved, 3 is_current_best,
    4 cost_diff_best, 5 stagnation_count, 6 search_budget。
    """

    # ---- 0~3: flags ----
    b = np.float32(1.0 if float(state.get("best_improved", 0.0)) >= 0.5 else 0.0)
    a = np.float32(1.0 if float(state.get("current_accepted", 0.0)) >= 0.5 else 0.0)
    i = np.float32(1.0 if float(state.get("current_improved", 0.0)) >= 0.5 else 0.0)
    cb = np.float32(1.0 if float(state.get("is_current_best", 0.0)) >= 0.5 else 0.0)

    # ---- 4: cost diff to best ----
    try:
        cdb = float(state.get("cost_diff_best", 0.0))
    except Exception:
        cdb = 0.0
    cdb = float(np.clip(cdb, -2.0, 2.0))
    cdb = np.float32(math.tanh(3.0 * cdb))

    # ---- 5: stagnation count ----
    try:
        stg = float(state.get("stagnation_count", 0.0))
    except Exception:
        stg = 0.0
    stg = float(np.clip(stg, 0.0, 500.0))
    stg = np.float32(math.tanh(stg / 50.0))

    # ---- 6: search budget ----
    try:
        bud = float(state.get("search_budget", 0.0))
    except Exception:
        bud = 0.0
    bud = np.float32(np.clip(bud, 0.0, 1.0))

    return np.array([b, a, i, cb, cdb, stg, bud], dtype=np.float32)


# =============================
# 3) Gym environment
# =============================


class _NoGymEnv:
    def __init__(self, *args, **kwargs):
        raise ImportError(
            "Gym/Gymnasium 未安装：请安装 gymnasium>=0.28 (推荐) 或 gym。"
        )


if gym is None or spaces is None:
    DRALNSGymEnv = _NoGymEnv  # type: ignore

else:

    class DRALNSGymEnv(gym.Env):  # type: ignore
        """把 ALNS 的 step-wise API 包装成 Gym Env。

        一个 env.step == 一次 ALNS.step_once。
        一个 episode == para_settings 定义的 (epochs * iter_times) 步（ALNS 内部自己维护 epoch/iter）。

        参数约定（与 run_this 里一致）：
        - benchmark_files: list[str]，每个 episode 随机抽一个 .txt instance
        - order_num: 订单数
        - drone_para: Parameters.read_parameter() 需要的 dict
        - alns_para: 传给 ALNS.reset_search()/step_once 的 para_settings dict
        - bucket_cfg: 负责 q_bin -> removal_rate，以及 T_bin -> SA temperature 的映射
        """

        metadata = {"render_modes": []}

        def __init__(
            self,
            benchmark_files: Sequence[str],
            order_num: int,
            drone_para: Dict[str, Any],
            alns_para: Dict[str, Any],
            bucket_cfg: BucketCfg = BucketCfg(),
            *,
            seed: Optional[int] = None,
            reward_mode: str = "paper",
            state_mode: str = STATE_MODE_FULL,
            instance_sampler: Optional[Callable[[np.random.Generator, Sequence[str]], str]] = None,
            reset_weights: bool = True,
        ):
            super().__init__()

            if not benchmark_files:
                raise ValueError("benchmark_files 不能为空")

            self.benchmark_files = list(benchmark_files)
            self.order_num = int(order_num)
            self.drone_para = dict(drone_para)
            self.alns_para = dict(alns_para)
            self.bucket_cfg = bucket_cfg
            # 同步 bucket 参数，确保 ALNS.step_once 使用和 Gym action_space 一致的离散映射。
            try:
                self.alns_para['num_rate_bins'] = int(bucket_cfg.num_rate_bins)
                self.alns_para['use_temp_bucket'] = bool(bucket_cfg.use_temp_bucket)
                self.alns_para['num_temp_bins'] = int(bucket_cfg.num_temp_bins)
                self.alns_para['temp_low'] = float(bucket_cfg.temp_low)
                self.alns_para['temp_high'] = float(bucket_cfg.temp_high)
            except Exception:
                pass
            self.reward_mode = str(reward_mode).lower()
            self.state_mode = str(state_mode).lower()
            self.instance_sampler = instance_sampler
            self.reset_weights = bool(reset_weights)

            self._rng = np.random.default_rng(seed)

            # Monkey-patch bucket mapping into ALNS module (for ALNS.step_once)
            patch_alns_bucket_functions()

            # ---- 动作空间维度：destroy/repair 需要知道算子数量 ----
            n_destroy, n_repair = self._probe_op_dims()
            n_rate = int(bucket_cfg.num_rate_bins) if bucket_cfg.use_rate_bucket else 1
            n_temp = int(bucket_cfg.num_temp_bins) if bucket_cfg.use_temp_bucket else 1


            # action = (destroy_id, repair_id, q_bin, T_bin)
            self.action_space = spaces.MultiDiscrete([n_destroy, n_repair, n_rate, n_temp])

            # obs = 7-d vec_state, 每维基本都被 clip/tanh 到 [-1,1]
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
            )

            # runtime states
            self.ins = None
            self.alns = None
            self._prev_best_cost: Optional[float] = None

        # -------- project imports --------
        @staticmethod
        def _import_project():
            """懒加载项目类，避免 import 时炸。"""
            Parameters = importlib.import_module("Ins.Parameters").Parameters
            Instance = importlib.import_module("Ins.Instance").Instance
            Saving = importlib.import_module("ALNS.InitialSol").Saving
            ALNSCls = importlib.import_module("ALNS.ALNS").ALNS
            return Parameters, Instance, Saving, ALNSCls

        def _probe_op_dims(self) -> Tuple[int, int]:
            """构造一个临时 ALNS 对象以探测 removalOps/repairOps 长度。

            这样 action_space 在 __init__ 时就能确定（SB3 要求）。
            """
            Parameters, Instance, Saving, ALNSCls = self._import_project()

            para = Parameters()
            if hasattr(para, "read_parameter"):
                try:
                    para.read_parameter(self.drone_para)
                except Exception:
                    pass

            # Instance(...) 构造器在不同代码库里签名可能不同，这里做兼容
            try:
                ins = Instance(para=para)
            except TypeError:
                ins = Instance(para)

            # 选第一个文件探测即可（只是为了拿到算子列表长度）
            p0 = self.benchmark_files[0]

            # Drone-PDP 项目：优先用 read_pdp_benchmark；否则回退到 read_data/calc_arc
            if hasattr(ins, "read_pdp_benchmark"):
                ins.read_pdp_benchmark(filepath=p0, drone_para=self.drone_para, order_num=self.order_num)
            else:
                if hasattr(ins, "read_data"):
                    ins.read_data(file_name=p0, num_order=self.order_num)
                if hasattr(ins, "calc_arc"):
                    ins.calc_arc()

            alns = ALNSCls(ins=ins)
            n_destroy = int(len(getattr(alns, "removalOps")))
            n_repair = int(len(getattr(alns, "repairOps")))
            return n_destroy, n_repair

        # -------- instance sampling --------
        def _sample_file(self) -> str:
            if self.instance_sampler is not None:
                return str(self.instance_sampler(self._rng, self.benchmark_files))
            return str(self._rng.choice(self.benchmark_files))

        # -------- Gym API --------
        def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
            if seed is not None:
                self._rng = np.random.default_rng(seed)

            Parameters, Instance, Saving, ALNSCls = self._import_project()

            episode_seed = int(self._rng.integers(0, 2**32 - 1, dtype=np.uint32))
            random.seed(episode_seed)
            np.random.seed(episode_seed)

            file_path = self._sample_file()

            # build instance
            para = Parameters()
            if hasattr(para, 'read_parameter'):
                try:
                    para.read_parameter(self.drone_para)
                except Exception:
                    pass

            try:
                ins = Instance(para=para)
            except TypeError:
                ins = Instance(para)

            if hasattr(ins, 'read_pdp_benchmark'):
                ins.read_pdp_benchmark(filepath=file_path, drone_para=self.drone_para, order_num=self.order_num)
            else:
                if not hasattr(ins, 'read_data'):
                    raise AttributeError('Instance missing read_pdp_benchmark/read_data loaders; add one or adapt DR_ALNS.DRALNSGymEnv.reset()')
                ins.read_data(file_name=file_path, num_order=self.order_num)
                if hasattr(ins, 'calc_arc'):
                    ins.calc_arc()

            # initial solution
            # （尽量复用你 run_this 的口径：Saving.run()）
            # episode_seed 同步控制 Python random 与 np.random，保证 ALNS 内部随机算子可复现。
            savings = Saving(ins=ins)
            ins.savings = savings
            ini_sol = savings.run()

            # alns object
            alns = ALNSCls(ins=ins)
            try:
                alns.dr_agent = None
            except Exception:
                pass
            # 同步 removal rate 范围，使 BucketCfg 的 rate_low/high 生效
            try:
                alns.removalRateMin = float(self.bucket_cfg.rate_low)
                alns.removalRateMax = float(self.bucket_cfg.rate_high)
            except Exception:
                pass

            # step-wise init
            # 你 ALNS.reset_search() 现在支持 bucket_cfg；若你的代码还没合进去，这里会自动降级。
            try:
                st = alns.reset_search(
                    ini_sol=ini_sol,
                    para_settings=self.alns_para,
                    records=None,
                    bucket_cfg=self.bucket_cfg,
                    reset_weights=self.reset_weights,
                )
            except TypeError:
                st = alns.reset_search(
                    ini_sol=ini_sol,
                    para_settings=self.alns_para,
                    records=None,
                    reset_weights=self.reset_weights,
                )

            self.ins = ins
            self.alns = alns
            self._prev_best_cost = float(getattr(alns.bestSol, "totalCost", np.inf))

            obs = vec_state(st, state_mode=self.state_mode)
            info = {"file": file_path, "best_cost": self._prev_best_cost}

            if _GYM_API == "gymnasium":
                return obs, info
            # gym(old) signature
            return obs

        def step(self, action):
            if self.alns is None:
                raise RuntimeError("env.step() called before reset()")

            # SB3 对 MultiDiscrete 会传 np.ndarray
            a = np.asarray(action, dtype=np.int64).reshape(-1)
            if a.size < 2:
                raise ValueError(f"action 维度错误：期望>=2，得到 {a}")
            # 固定 4 维：不足就补 0（q_bin/T_bin 默认 0）。
            if a.size < 4:
                a = np.pad(a, (0, 4 - a.size), mode="constant", constant_values=0)

            destroy_id = int(a[0])
            repair_id = int(a[1])
            q_bin = int(a[2])
            T_bin = int(a[3])


            prev_best = float(self._prev_best_cost if self._prev_best_cost is not None else np.inf)

            st_next, done, info_step = self.alns.step_once(action=(destroy_id, repair_id, q_bin, T_bin))

            best_now = float(info_step.get("best_cost", getattr(self.alns.bestSol, "totalCost", np.inf)))
            best_improved = bool(best_now < prev_best - 1e-12)

            # reward：默认沿用 DR-ALNS 原文稀疏奖励（paper）
            if self.reward_mode in ("paper", "sparse", "r1"):
                reward = 5.0 if best_improved else 0.0
            elif self.reward_mode in ("rank", "dense"):
                # 非重点：给一个可跑的密集版（仅用于 debug）
                if bool(info_step.get("repair_failed", False)):
                    reward = -1.0
                elif bool(info_step.get("accepted", False)):
                    reward = 1.0 if bool(info_step.get("current_improved", False)) else 0.05
                else:
                    reward = -0.15
            else:
                reward = 5.0 if best_improved else 0.0

            self._prev_best_cost = best_now

            obs = vec_state(st_next, state_mode=self.state_mode)

            # time-limit / epoch-end 区分 terminated vs truncated（gymnasium 语义）
            reason = str(info_step.get("reason", ""))
            truncated = bool(done and reason == "time_limit")
            terminated = bool(done and not truncated)

            info = dict(info_step)
            info.update(
                {
                    "best_improved": best_improved,
                    "prev_best_cost": prev_best,
                    "best_cost": best_now,
                }
            )

            if _GYM_API == "gymnasium":
                return obs, float(reward), terminated, truncated, info

            # gym(old)
            done_old = bool(done)
            return obs, float(reward), done_old, info


# =============================
# 4) SB3 helpers (optional)
# =============================


def make_env(
    benchmark_files: Sequence[str],
    order_num: int,
    drone_para: Dict[str, Any],
    alns_para: Dict[str, Any],
    bucket_cfg: BucketCfg,
    *,
    base_seed: int,
    rank: int,
    reward_mode: str = "paper",
    state_mode: str = STATE_MODE_FULL,
):
    """给 SubprocVecEnv/DummyVecEnv 用的 thunk。"""

    def _thunk():
        return DRALNSGymEnv(
            benchmark_files=benchmark_files,
            order_num=order_num,
            drone_para=drone_para,
            alns_para=alns_para,
            bucket_cfg=bucket_cfg,
            seed=int(base_seed) + int(rank) * 1000,
            reward_mode=reward_mode,
            state_mode=state_mode,
        )

    return _thunk


# ------------------------------------------------------------------
# Backward-compatible wrapper (older scripts expect make_sb3_env)
# ------------------------------------------------------------------
def make_sb3_env(
    benchmark_files: Sequence[str],
    order_num: int,
    drone_para: Dict[str, Any],
    alns_para: Dict[str, Any],
    *,
    use_rate_bucket: bool = True,
    num_rate_bins: int = 10,
    rate_low: float = 0.02,
    rate_high: float = 0.10,
    use_temp_bucket: bool = False,
    num_temp_bins: int = 40,
    temp_low: float = 0.1,
    temp_high: float = 5.0,
    reward_mode: str = "paper",
    state_mode: str = STATE_MODE_FULL,
    seed: int = 0,
    rank: int = 0,
):
    """给旧版 run_this 脚本用的 thunk。

    旧脚本会这样用：
        env_fns = [make_sb3_env(..., seed=base_seed+i) for i in range(N_ENVS)]

    本函数把旧参数组装成 BucketCfg，然后复用 make_env()。
    """

    bucket_cfg = BucketCfg(
        use_rate_bucket=bool(use_rate_bucket),
        num_rate_bins=int(num_rate_bins),
        rate_low=float(rate_low),
        rate_high=float(rate_high),
        use_temp_bucket=bool(use_temp_bucket),
        num_temp_bins=int(num_temp_bins),
        temp_low=float(temp_low),
        temp_high=float(temp_high),
    )
    return make_env(
        benchmark_files=benchmark_files,
        order_num=order_num,
        drone_para=drone_para,
        alns_para=alns_para,
        bucket_cfg=bucket_cfg,
        base_seed=int(seed),
        rank=int(rank),
        reward_mode=reward_mode,
        state_mode=state_mode,
    )


def create_vec_env(
    benchmark_files: Sequence[str],
    order_num: int,
    drone_para: Dict[str, Any],
    alns_para: Dict[str, Any],
    bucket_cfg: BucketCfg,
    *,
    n_envs: int = 1,
    base_seed: int = 0,
    reward_mode: str = "paper",
    state_mode: str = STATE_MODE_FULL,
    start_method: str = "spawn",
):
    """创建 SB3 的 VecEnv。

    这里把 SB3 的依赖延迟到函数内部 import，避免你只是 import 本模块就报错。
    """

    try:
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # type: ignore
    except Exception as e:
        raise ImportError(
            "stable_baselines3 未安装或版本不对。请安装 stable-baselines3>=2.0。"
        ) from e

    env_fns = [
        make_env(
            benchmark_files,
            order_num,
            drone_para,
            alns_para,
            bucket_cfg,
            base_seed=base_seed,
            rank=i,
            reward_mode=reward_mode,
            state_mode=state_mode,
        )
        for i in range(int(n_envs))
    ]

    if int(n_envs) == 1:
        return DummyVecEnv(env_fns)
    return SubprocVecEnv(env_fns, start_method=start_method)


def train_sb3_ppo(
    benchmark_files: Sequence[str],
    order_num: int,
    drone_para: Dict[str, Any],
    alns_para: Dict[str, Any],
    bucket_cfg: BucketCfg,
    *,
    total_timesteps: int,
    n_envs: int = 8,
    base_seed: int = 0,
    device: str = "cpu",
    save_path: Optional[str] = None,
    reward_mode: str = "paper",
    state_mode: str = STATE_MODE_FULL,
    ppo_kwargs: Optional[Dict[str, Any]] = None,
):
    """最小可跑的 SB3 PPO 训练入口（你要自己写脚本的话也可以不调用它）。"""

    try:
        from stable_baselines3 import PPO  # type: ignore
    except Exception as e:
        raise ImportError(
            "stable_baselines3 未安装或版本不对。请安装 stable-baselines3>=2.0。"
        ) from e

    env = create_vec_env(
        benchmark_files,
        order_num,
        drone_para,
        alns_para,
        bucket_cfg,
        n_envs=n_envs,
        base_seed=base_seed,
        reward_mode=reward_mode,
        state_mode=state_mode,
    )

    kwargs = dict(
        policy="MlpPolicy",
        env=env,
        device=device,
        verbose=1,
    )
    if ppo_kwargs:
        kwargs.update(ppo_kwargs)

    model = PPO(**kwargs)
    model.learn(total_timesteps=int(total_timesteps))

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        model.save(save_path)

    return model


__all__ = [
    "BucketCfg",
    "rate_from_bin",
    "temp_from_bin",
    "vec_state",
    "DRALNSGymEnv",
    "create_vec_env",
    "train_sb3_ppo",
]
