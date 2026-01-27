"""CoPro_AnalogGym optimizer (CoPro-only).

This module implements a simple black-box optimization loop for analog circuits:
1) Sample a group of candidate actions from the current policy (tanh-squashed Gaussian).
2) Evaluate each action with the simulator environment.
3) Build per-sample objectives and constraint violations.
4) Run one CoPro E-step + weighted MLE M-step to update the policy.

Paper alignment:
- Objectives: [FOML, FOMS, Active Area] in maximization form.
- Internal optimization uses minimization form: [-FOML, -FOMS, Active Area].
- Hard constraint: phase margin must be within [45, 90] degrees.

This file intentionally contains no reward shaping logic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from core.copro import CoPro, CoProConfig
from core.trajectory import Trajectory


PRIMARY_OBJECTIVE_NAMES: Tuple[str, ...] = ("FOML", "FOMS", "Active Area")


def unpack_reset(reset_ret: Any) -> np.ndarray:
    """Unpack `env.reset()` return value across Gym/Gymnasium variants."""
    if isinstance(reset_ret, (tuple, list)) and len(reset_ret) >= 1:
        return reset_ret[0]
    return reset_ret


def unpack_step(step_ret: Any) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
    """Unpack `env.step()` return value across Gym/Gymnasium variants."""
    # Gymnasium: (obs, reward, terminated, truncated, info)
    if isinstance(step_ret, (tuple, list)) and len(step_ret) == 5:
        obs, reward, terminated, truncated, info = step_ret
        done = bool(terminated) or bool(truncated)
        return obs, float(reward), done, (info or {})

    # Gym: (obs, reward, done, info)
    if isinstance(step_ret, (tuple, list)) and len(step_ret) == 4:
        obs, reward, done, info = step_ret
        return obs, float(reward), bool(done), (info or {})

    raise ValueError(f"Unrecognized env.step() return format: {type(step_ret)}")


def extract_metrics(info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract a flat metrics dictionary from env info."""
    if info is None:
        return {}
    perf = info.get("performance")
    if isinstance(perf, dict):
        merged = dict(perf)
        merged.update({k: v for k, v in info.items() if k != "performance"})
        return merged
    return dict(info)


def build_objectives(metrics: Dict[str, Any]) -> np.ndarray:
    """Build minimization-space objectives [-FOML, -FOMS, Active Area]."""
    def _get_float(key: str) -> float:
        v = metrics.get(key, None)
        try:
            v = float(v)
        except Exception:
            return float("nan")
        return v

    foml = _get_float("FOML")
    foms = _get_float("FOMS")

    area = metrics.get("Active Area", metrics.get("Active_Area", None))
    try:
        area = float(area)
    except Exception:
        area = float("nan")

    objs = np.array([-foml, -foms, area], dtype=np.float64)
    objs = np.nan_to_num(objs, nan=float("inf"), posinf=float("inf"), neginf=float("inf"))
    return objs


def compute_violation(metrics: Dict[str, Any], pm_lower: float = 45.0, pm_upper: float = 90.0) -> float:
    """Compute a nonnegative hard-constraint violation value (0 means feasible)."""
    pm = metrics.get("phase_margin (deg)", metrics.get("phase_margin", None))
    try:
        pm = float(pm)
    except Exception:
        return 1.0

    if not np.isfinite(pm):
        return 1.0

    v = 0.0
    if pm < pm_lower:
        v += (pm_lower - pm) / max(1e-12, pm_lower)
    if pm > pm_upper:
        v += (pm - pm_upper) / max(1e-12, pm_upper)
    return float(max(0.0, v))


def _make_state_id(state: np.ndarray) -> str:
    x = np.nan_to_num(np.asarray(state, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return str(hash(np.round(x, 6).tobytes()))


@dataclass
class OptimizerConfig(CoProConfig):
    """Configuration for `CircuitOptimizer`.

    This subclasses `CoProConfig` and adds rollout-related parameters.
    """

    noise_scale: float = 1.0
    circuit_spec: str = "AMP_PFC"
    state_consistency_tol: float = 1e-3


class CircuitOptimizer:
    """CoPro training loop wrapper for an AnalogGym-style environment."""

    def __init__(self, env: Any, policy_network: torch.nn.Module, config: OptimizerConfig):
        self.env = env
        self.config = config
        self.device = torch.device(self.config.device)

        self.copro = CoPro(policy=policy_network, objective_dim=3, config=config)

    def _reset_env(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        for fn_name in ("fast_reset", "reset_fast", "reset_to_initial"):
            if hasattr(self.env, fn_name) and callable(getattr(self.env, fn_name)):
                return getattr(self.env, fn_name)()
        return self.env.reset()

    def rollout(self, verbose: bool = False) -> List[Trajectory]:
        """Collect one group of trajectories from a shared context state."""
        trajectories: List[Trajectory] = []

        reset_ret = self._reset_env()
        shared_state = np.asarray(unpack_reset(reset_ret), dtype=np.float32)
        shared_state = np.nan_to_num(shared_state, nan=0.0, posinf=0.0, neginf=0.0)
        shared_state_id = _make_state_id(shared_state)

        state_t = torch.as_tensor(shared_state, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            actions_t, log_probs_t = self.copro.batch_sample_actions_policy(
                state_t, n_samples=int(self.config.group_size), noise_scale=float(self.config.noise_scale)
            )

        actions_np = actions_t.detach().cpu().numpy()
        log_probs_np = log_probs_t.detach().cpu().numpy()

        for design_idx in range(int(self.config.group_size)):
            # Reset before evaluation to keep the context consistent.
            reset_i = self._reset_env()
            state_i = np.asarray(unpack_reset(reset_i), dtype=np.float32)
            state_i = np.nan_to_num(state_i, nan=0.0, posinf=0.0, neginf=0.0)

            if not np.allclose(state_i, shared_state, rtol=0.0, atol=float(self.config.state_consistency_tol)):
                raise RuntimeError(
                    "Environment reset returned a different state for the same context. "
                    "CoPro expects group samples to share the same conditioning state."
                )

            action = np.asarray(actions_np[design_idx], dtype=np.float32)
            log_prob = float(log_probs_np[design_idx])

            step_ret = self.env.step(action)
            _, _, _, info = unpack_step(step_ret)
            metrics = extract_metrics(info)

            objectives = build_objectives(metrics)
            violation = compute_violation(metrics)

            mapped_real = info.get("real_action", None)
            if mapped_real is not None:
                try:
                    mapped_real = np.asarray(mapped_real, dtype=np.float64)
                except Exception:
                    mapped_real = None

            traj = Trajectory(
                state=shared_state.copy(),
                action=action.copy(),
                objectives=objectives,
                violation=violation,
                excess_cost=0.0,
                score=0.0,
                hv_gain=0.0,
                log_prob=log_prob,
                old_log_prob=log_prob,
                advantage=0.0,
                circuit_spec=str(self.config.circuit_spec),
                design_idx=int(design_idx),
                metrics=metrics,
                state_id=shared_state_id,
                mapped_real_action=mapped_real,
                env_real_action=mapped_real,
            )
            trajectories.append(traj)

        if verbose:
            feas = [t for t in trajectories if t.violation <= float(self.config.violation_tol)]
            print(f"[rollout] group_size={len(trajectories)} feasible={len(feas)}")

        return trajectories

    def train_step(self, step: int, verbose: bool = False) -> Dict[str, float]:
        trajectories = self.rollout(verbose=verbose)
        copro_metrics = self.copro.train_step(trajectories, step=step, verbose=verbose)

        v = np.array([t.violation for t in trajectories], dtype=np.float32)
        feas_ratio = float((v <= float(self.config.violation_tol)).mean())

        m: Dict[str, float] = dict(copro_metrics)
        m.update(
            {
                "feasible_ratio": feas_ratio,
                "mean_violation": float(v.mean()),
            }
        )
        return m

    def save_policy(self, path: str):
        torch.save(self.copro.policy.state_dict(), path)

    def load_policy(self, path: str, map_location: Optional[str] = None):
        state = torch.load(path, map_location=map_location or self.device)
        self.copro.policy.load_state_dict(state)
