"""PPO actions, seven-feature observations and the Gymnasium search environment."""
from dataclasses import dataclass
from pathlib import Path
import math
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ALNS.ALNS import ALNS
from ALNS.InitialSol import Saving
from Ins.Instance import Instance
from Ins.Parameters import Parameters

CONTROL_INDICES = {"full": (0, 1, 2, 3), "operator_only": (0, 1), "parameter_only": (2, 3)}
ABLATION_PROTOCOL = "uniform_unlearned_v1"


@dataclass(frozen=True)
class BucketCfg:
    use_rate_bucket: bool = True
    num_rate_bins: int = 10
    rate_low: float = .02
    rate_high: float = .10
    use_temp_bucket: bool = True
    num_temp_bins: int = 10
    temp_low: float = .1
    temp_high: float = 2.


def vec_state(state):
    """Transform the seven search-state variables to the policy input vector."""
    b = np.float32(1.0 if float(state.get("best_improved", 0.0)) >= 0.5 else 0.0)
    a = np.float32(1.0 if float(state.get("current_accepted", 0.0)) >= 0.5 else 0.0)
    i = np.float32(1.0 if float(state.get("current_improved", 0.0)) >= 0.5 else 0.0)
    cb = np.float32(1.0 if float(state.get("is_current_best", 0.0)) >= 0.5 else 0.0)
    try:
        cdb = float(state.get("cost_diff_best", 0.0))
    except Exception:
        cdb = 0.0
    cdb = float(np.clip(cdb, -2.0, 2.0))
    cdb = np.float32(math.tanh(3.0 * cdb))
    try:
        stg = float(state.get("stagnation_count", 0.0))
    except Exception:
        stg = 0.0
    stg = float(np.clip(stg, 0.0, 500.0))
    stg = np.float32(math.tanh(stg / 50.0))
    try:
        bud = float(state.get("search_budget", 0.0))
    except Exception:
        bud = 0.0
    bud = np.float32(np.clip(bud, 0.0, 1.0))
    return np.array([b, a, i, cb, cdb, stg, bud], dtype=np.float32)


def decode_policy_action(action, control_mode, action_dimensions=(6, 6, 10, 10)):
    """Fill unlearned action dimensions uniformly from the matched discrete sets."""
    indices = CONTROL_INDICES[control_mode]
    values = np.asarray(action, dtype=np.int64).reshape(-1)
    if values.size != len(indices):
        raise ValueError(f"{control_mode} expects {len(indices)} actions, got {values.size}")
    if len(action_dimensions) != 4 or any(int(n) < 1 for n in action_dimensions):
        raise ValueError("Four positive action dimensions are required")
    decoded = [None] * 4
    for index, value in zip(indices, values):
        if not 0 <= value < action_dimensions[index]:
            raise ValueError(f"Action dimension {index} out of range: {value}")
        decoded[index] = int(value)
    for index, size in enumerate(action_dimensions):
        if decoded[index] is None:
            decoded[index] = int(np.random.randint(int(size)))
    return tuple(decoded)


class DRALNSGymEnv(gym.Env):
    """One environment transition is one destroy–repair–accept iteration."""
    metadata = {"render_modes": []}

    def __init__(self, benchmark_files, order_num, drone_para, alns_para, bucket_cfg,
                 *, seed=None, reward_mode="paper", control_mode="full"):
        super().__init__()
        if not benchmark_files or reward_mode != "paper":
            raise ValueError("Supply benchmark instances and the paper's sparse reward.")
        self.files = list(benchmark_files)
        self.orders = order_num
        self.drone = dict(drone_para)
        self.buckets = bucket_cfg
        self.search = dict(alns_para, num_rate_bins=bucket_cfg.num_rate_bins,
                           use_temp_bucket=bucket_cfg.use_temp_bucket, num_temp_bins=bucket_cfg.num_temp_bins,
                           temp_low=bucket_cfg.temp_low, temp_high=bucket_cfg.temp_high)
        self.control_mode = control_mode
        self._rng = np.random.default_rng(seed)
        self.dimensions = (len(ALNS.removalOps), len(ALNS.repairOps),
                           bucket_cfg.num_rate_bins, bucket_cfg.num_temp_bins)
        self.action_space = spaces.MultiDiscrete([self.dimensions[k] for k in CONTROL_INDICES[control_mode]])
        self.observation_space = spaces.Box(-1., 1., shape=(7,), dtype=np.float32)
        self.alns = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        episode_seed = int(self._rng.integers(0, 2**32 - 1, dtype=np.uint32))
        random.seed(episode_seed)
        np.random.seed(episode_seed)
        path = str(self._rng.choice(self.files))
        parameters = Parameters()
        parameters.read_parameter(self.drone)
        ins = Instance(parameters)
        ins.read_pdp_benchmark(path, self.drone, self.orders)
        ins.savings = Saving(ins=ins)
        initial = ins.savings.run()
        self.alns = ALNS(ins=ins)
        self.alns.dr_agent = None
        self.alns.removalRateMin = float(self.buckets.rate_low)
        self.alns.removalRateMax = float(self.buckets.rate_high)
        state = self.alns.reset_search(initial, self.search, records=None, reset_weights=True)
        self.best_cost = float(self.alns.bestSol.totalCost)
        return vec_state(state), {"dataset": Path(path).stem, "best_cost": self.best_cost}

    def step(self, action):
        if self.alns is None:
            raise RuntimeError("Call reset before taking a search step.")
        decoded = decode_policy_action(action, self.control_mode, self.dimensions)
        state, done, info = self.alns.step_once(decoded)
        cost = float(info["best_cost"])
        improved = cost < self.best_cost - 1e-12
        info = dict(info, best_improved=improved, prev_best_cost=self.best_cost, best_cost=cost)
        self.best_cost = cost
        truncated = bool(done and info.get("reason") == "time_limit")
        return vec_state(state), 5.0 if improved else 0.0, bool(done and not truncated), truncated, info
