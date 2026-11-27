"""Train a PPO controller on 60 instances from the 200-task Li & Lim pool."""
import argparse
import csv
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from DR.DR_ALNS import BucketCfg, DRALNSGymEnv
from Ins.Parameters import DEFAULT_DRONE_PARA
from policies import POLICIES, export_actor, policy_directory
from protocol import ROOT, TRAINING_POOL_HASH, benchmark_files, code_digest, file_hash, run_directory, write_json


class Returns(BaseCallback):
    """Mean return across the latest 100 completed training episodes."""
    def __init__(self, stream):
        super().__init__()
        self.writer = csv.writer(stream)
        self.stream = stream
        self.writer.writerow(["total_environment_steps", "mean_episode_return"])

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        episodes = self.model.ep_info_buffer
        if episodes:
            mean = np.mean([episode["r"] for episode in episodes])
            self.writer.writerow([self.num_timesteps, float(mean)])
            self.stream.flush()


def training_settings(short):
    return {
        "parallel_environments": 2 if short else 12,
        "target_steps": 32 if short else 600_000,
        "drone": dict(DEFAULT_DRONE_PARA, numberEachGroup=4, demandScaleNumberEachGroup=6,
                      initialSolutionL=2, B=0.03),
        "search": dict(epochs=1 if short else 5, iter_times=8 if short else 200,
                       max_no_improve_iter=7, tolerance_rate=0.05, sa_T0=2.0,
                       sa_Tmin=0.1, debug_order_check=True, verbose=False),
        "buckets": dict(use_rate_bucket=True, num_rate_bins=10, rate_low=0.02, rate_high=0.10,
                        use_temp_bucket=True, num_temp_bins=10, temp_low=0.1, temp_high=2.0),
        "ppo": dict(policy="MlpPolicy", device="cpu", n_steps=8 if short else 512,
                    batch_size=16 if short else 512, n_epochs=1 if short else 4,
                    learning_rate=2e-4, gamma=.995, gae_lambda=.97, clip_range=.1,
                    vf_coef=.5, ent_coef=.03, stats_window_size=100),
    }


def train(method, seed, files, settings, output, short):
    run = output / method / f"seed_{seed}"
    receipt = run / "training.json"
    if receipt.exists():
        prior = json.loads(receipt.read_text(encoding="utf-8"))
        policy_directory(output, method, seed, allow_short=short)
        if file_hash(run / "training_curve.csv") != prior["training_curve_sha256"]:
            raise ValueError("The saved training curve differs from its completion record")
        print(f"{method}, seed {seed} already complete", flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    orders = 10 if method == "DRLH10" else 50
    factories = [partial(
        DRALNSGymEnv, benchmark_files=[str(path) for path in files], order_num=orders,
        drone_para=settings["drone"], alns_para=settings["search"], bucket_cfg=BucketCfg(**settings["buckets"]),
        seed=seed + rank * 1001, reward_mode="paper", control_mode=POLICIES[method],
    ) for rank in range(settings["parallel_environments"])]
    start = perf_counter()
    vec = SubprocVecEnv(factories, start_method="spawn") if len(factories) > 1 else DummyVecEnv(factories)
    try:
        env = VecMonitor(vec)
        model = PPO(env=env, seed=seed, verbose=0, **settings["ppo"])
        curve = run / "training_curve.csv"
        with curve.open("w", encoding="utf-8", newline="") as stream:
            model.learn(total_timesteps=settings["target_steps"], callback=Returns(stream), log_interval=None)
        elapsed = perf_counter() - start
        meta = export_actor(model.policy.state_dict(), run, method, seed, model.num_timesteps, not short)
        write_json(receipt, dict(**meta, num_requests=orders, training_seconds=elapsed,
                                 training_curve_sha256=file_hash(curve)))
        print(f"{method}, seed {seed}, {model.num_timesteps} environment steps", flush=True)
    finally:
        vec.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=list(POLICIES), default=["DRLH50"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="Independent PPO training seeds.")
    parser.add_argument("--short-check", action="store_true", help="32 steps in two real environments.")
    parser.add_argument("--output", type=Path, help="Default is runs/training or runs/training_check.")
    args = parser.parse_args()
    settings = training_settings(args.short_check)
    if any(seed < 0 or seed + (settings["parallel_environments"] - 1) * 1001 >= 2**32 for seed in args.seeds):
        parser.error("Each training seed and its environment seeds must fit an unsigned 32-bit integer.")
    output = args.output or ROOT / "runs" / ("training_check" if args.short_check else "training")
    files = benchmark_files("pdp_200")
    hasher = sha256()
    for path in files:
        hasher.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    if hasher.hexdigest() != TRAINING_POOL_HASH:
        raise ValueError("The ordered 60-file training pool differs from the recorded study inputs.")
    config = dict(**settings, training_pool_sha256=TRAINING_POOL_HASH, source_sha256=code_digest(),
                  versions={name: version(name) for name in ("torch", "numpy", "gymnasium", "stable-baselines3")})
    with run_directory(output, config):
        for method in dict.fromkeys(args.methods):
            for seed in dict.fromkeys(args.seeds):
                train(method, seed, files, settings, output, args.short_check)


if __name__ == "__main__":
    main()
