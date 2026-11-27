"""Portable actor weights and the policy distribution used in the search."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

POLICIES = {
    "DRLH50": "full",
    "DRLH50_operator_only": "operator_only",
    "DRLH50_parameter_only": "parameter_only",
    "DRLH10": "full",
}
ACTION_SIZES = {"full": [6, 6, 10, 10], "operator_only": [6, 6], "parameter_only": [10, 10]}
ACTOR_KEYS = (
    "mlp_extractor.policy_net.0.weight", "mlp_extractor.policy_net.0.bias",
    "mlp_extractor.policy_net.2.weight", "mlp_extractor.policy_net.2.bias",
    "action_net.weight", "action_net.bias",
)


def export_actor(state, directory, method, training_seed, steps, standard):
    """Store the six CPU actor tensors used by the published two-layer MLP."""
    from protocol import write_json
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "policy.npz"
    arrays = {key: state[key].detach().cpu().numpy() for key in ACTOR_KEYS}
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(target)
    info = {
        "format": 1, "method": method, "control_mode": POLICIES[method],
        "observation_size": 7, "action_sizes": ACTION_SIZES[POLICIES[method]],
        "training_seed": training_seed, "environment_steps": int(steps),
        "training_protocol": "paper" if standard else "short_check",
        "actor_sha256": sha256(target.read_bytes()).hexdigest(),
    }
    write_json(directory / "policy.json", info)
    return info


class SearchPolicy:
    def __init__(self, network, metadata):
        self.network = network
        self.num_timesteps = metadata["environment_steps"]
        self.training_seed = metadata["training_seed"]

    def predict(self, observation, deterministic=False):
        return self.network.predict(observation, deterministic=deterministic)


@lru_cache(maxsize=4)
def load_policy(directory, method):
    """Restore the actor into SB3's original observation and sampling code."""
    from gymnasium import spaces
    import torch
    from stable_baselines3.common.policies import ActorCriticPolicy

    directory = Path(directory)
    meta = json.loads((directory / "policy.json").read_text(encoding="utf-8"))
    path = directory / "policy.npz"
    mode = POLICIES[method]
    action_sizes = ACTION_SIZES[mode]
    if (meta["format"] != 1 or meta["method"] != method or meta["control_mode"] != mode
            or meta["observation_size"] != 7 or meta["action_sizes"] != action_sizes
            or meta["actor_sha256"] != sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f"Policy metadata or weights differ for {method}")
    policy = ActorCriticPolicy(
        spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32),
        spaces.MultiDiscrete(action_sizes), lr_schedule=lambda _: 0.0,
        net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh,
    )
    named = dict(policy.named_parameters())
    with np.load(path, allow_pickle=False) as weights, torch.no_grad():
        if set(weights.files) != set(ACTOR_KEYS):
            raise ValueError(f"Unexpected tensor names in {method}")
        for key in ACTOR_KEYS:
            array = weights[key]
            if array.shape != tuple(named[key].shape) or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Invalid actor tensor {key}")
            named[key].copy_(torch.from_numpy(array))
    policy.set_training_mode(False)
    return SearchPolicy(policy, meta)


def policy_directory(models_dir, method, training_seed, allow_short=False):
    directory = Path(models_dir) / method / f"seed_{training_seed}"
    try:
        meta = json.loads((directory / "policy.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing {method}, training seed {training_seed}. Train it with "
            f"'python train.py --methods {method} --seeds {training_seed}', then select "
            "'--models-dir runs/training'."
        ) from exc
    if meta["training_seed"] != training_seed:
        raise ValueError(f"The training seed does not match {method}")
    if not allow_short and (meta["training_protocol"] != "paper" or meta["environment_steps"] != 602112):
        raise ValueError(f"{method} requires the complete 602112-step training protocol")
    load_policy(directory, method)
    return directory
