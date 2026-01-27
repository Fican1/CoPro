"""Train CoPro on an AnalogGym-style circuit environment.

This script is intentionally minimal and CoPro-only.

Example:
  python main_train.py --steps 200 --group_size 8 --device cpu

Notes:
- The provided AMP_PFC environment calls external SPICE simulations. Make sure `ngspice`
  is installed and the netlists under `CoPro_AnalogGym/simulations` are configured.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch

from ckt_graphs import GraphAMPPFC
from models import ActorCriticRGCN
from optimizer import CircuitOptimizer, OptimizerConfig


def _register_env(env_id: str):
    from gymnasium.envs.registration import register

    # Allow re-registering in interactive sessions.
    env_dict = gym.envs.registration.registry.copy()
    for key in list(env_dict.keys()):
        if env_id in key:
            del gym.envs.registration.registry[key]

    register(
        id=env_id,
        entry_point="AMP_PFC:AMPPFCEnv",
        max_episode_steps=50,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id", type=str, default="sky130AMP_PFC-v0")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--noise_scale", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--save_dir", type=str, default="./saved_weights")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    _register_env(args.env_id)
    env = gym.make(args.env_id)

    # Build the policy network.
    ckt_graph = GraphAMPPFC()
    if args.device != "cpu":
        if hasattr(ckt_graph, "edge_index"):
            ckt_graph.edge_index = ckt_graph.edge_index.to(args.device)
        if hasattr(ckt_graph, "edge_type"):
            ckt_graph.edge_type = ckt_graph.edge_type.long().to(args.device)

    policy = ActorCriticRGCN().Actor(ckt_graph)

    config = OptimizerConfig(
        group_size=int(args.group_size),
        learning_rate=float(args.lr),
        noise_scale=float(args.noise_scale),
        device=str(args.device),
        hv_ref_point=None,
    )

    optimizer = CircuitOptimizer(env=env, policy_network=policy, config=config)

    print("=" * 80)
    print("CoPro_AnalogGym training")
    print(f"env_id: {args.env_id}")
    print(f"device: {config.device}")
    print(f"steps: {args.steps} | group_size: {config.group_size}")
    print("=" * 80)

    for step in range(int(args.steps)):
        metrics = optimizer.train_step(step=step, verbose=False)

        if (step + 1) % int(args.log_every) == 0:
            msg = [
                f"step={step + 1}",
                f"loss={metrics.get('loss', float('nan')):.4f}",
                f"feasible_ratio={metrics.get('feasible_ratio', float('nan')):.3f}",
                f"mean_violation={metrics.get('mean_violation', float('nan')):.4f}",
            ]
            if "mean_delta_hv" in metrics:
                msg.append(f"mean_delta_hv={metrics['mean_delta_hv']:.4f}")
            print(" | ".join(msg))

        if (step + 1) % int(args.save_every) == 0:
            stamp = datetime.today().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(args.save_dir, f"copro_policy_step{step + 1}_{stamp}.pth")
            optimizer.save_policy(path)
            print(f"saved: {path}")

    # Save final policy.
    stamp = datetime.today().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(args.save_dir, f"copro_policy_final_{stamp}.pth")
    optimizer.save_policy(path)
    print(f"saved: {path}")

    # Basic evaluation: sample one group and report objective stats.
    try:
        trajs = optimizer.rollout(verbose=False)
        objs = np.stack([t.objectives for t in trajs], axis=0)
        print("objective (min-space) mean:", objs.mean(axis=0))
    except Exception:
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
