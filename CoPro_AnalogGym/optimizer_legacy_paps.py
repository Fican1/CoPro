"""LEGACY (PAPS/CAPS baselines; kept temporarily during refactor).
Circuit Optimizer - Refactored GRPO for Analog Circuit Optimization.

This is the main optimizer class, refactored from the original 1520-line grpo.py
to a cleaner ~500-line implementation.

Core Design:
- Uses ContrastivePreferencePPO for policy updates
- ParetoPreferenceModel for preference comparison  
- ParetoArchive for maintaining good solutions
- Keeps diagnostics/debugging functionality

Training Flow:
1. Rollout: Sample designs using current policy
2. Compute objectives: Extract multi-objective performance
3. Compute advantages: Contrastive preference comparison
4. Generate DPO pairs: Pareto-based preference pairs
5. Update policy: PPO + DPO
6. Update archive: Maintain Pareto front
"""

import os
import time
import math
import copy
import json
import pickle
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib
try:
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg"):
        matplotlib.use("Agg")
except Exception:
    pass

import matplotlib.pyplot as plt

# Core modules
from core.trajectory import Trajectory
from core.archive import ParetoArchive
from core.paps import CAPS, CANPG, DC_CAPS

# Keep draw module for visualization
try:
    from draw import (
        log_step as draw_log_step,
        plot_progress as draw_plot_progress,
    )
except Exception:
    draw_log_step = lambda *args, **kwargs: None
    draw_plot_progress = lambda *args, **kwargs: None


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class OptimizerConfig:
    """Configuration for CircuitOptimizer with adaptive controllers."""
    # Training
    num_designs_per_circuit: int = 8
    learning_rate: float = 1e-4
    max_grad_norm: float = 2.0  # Reduced from 5.0 for noisy circuit tasks
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # PPO (base values, will be adapted)
    clip_epsilon: float = 0.2
    ppo_epochs: int = 4
    entropy_coef: float = 0.01
    target_kl: float = 0.02
    
    # Adaptive controller ranges (fixed, no need to tune)
    lr_min: float = 2e-5
    lr_max: float = 3e-4
    clip_min: float = 0.08
    clip_max: float = 0.30
    clip_target: float = 0.15
    
    # Algorithm selection
    algorithm: str = "DC_CAPS"  # "CAPS", "CANPG", "DC_CAPS"

    # CoPro (moment-projection) hyperparameters
    # NOTE: Only used when algorithm == "CoPro".
    copro_violation_tol: float = 0.0
    copro_eta: float = 0.5
    copro_rho: float = 0.5
    copro_beta: float = 0.0
    copro_dual_lr: float = 0.2
    copro_dual_iters: int = 50
    copro_dual_tol: float = 1e-4
    copro_delta0: float = 0.0
    copro_deltaT: float = 2000.0
    copro_s_temp: float = 1.0
    copro_h_max: float = 1.0
    copro_h_temp: float = 0.2
    copro_lambda_excess: float = 0.0
    copro_excess_temp: float = 1.0
    copro_use_kl_early_stop: bool = False
    copro_kl_mult: float = 5.0
    
    # Dual Contrastive Learning (DC_CAPS) - SIMPLIFIED
    use_feature_contrastive: bool = False    # DISABLED: no_grad issue, simplify
    use_action_contrastive: bool = False     # DISABLED: simplify training
    act_contrastive_weight: float = 0.05     # Reduced from 0.1
    contrastive_temperature: float = 0.1
    contrastive_margin: float = 0.3          # Reduced from 0.5 for easier gradient
    memory_capacity: int = 100
    
    # Exploration (adaptive)
    std_target: float = 0.40           # Target std for entropy adaptation
    noise_scale: float = 1.8           # Increased for better exploration
    noise_scale_min: float = 0.8
    noise_scale_max: float = 2.2
    
    # Hypervolume reference point
    hv_ref_point: Optional[np.ndarray] = None
    
    # Archive
    archive_capacity: int = 128
    archive_epsilon: float = 0.02
    
    # Stability
    mean_clip: float = 1.5
    
    # Constraint (primal-dual only, removed annealing)
    constraint_penalty_init: float = 0.1
    dual_lr: float = 0.05
    dual_ema_beta: float = 0.90
    constraint_penalty_max: float = 100.0
    
    # Diagnostics
    diagnostics_every: int = 10
    success_threshold: float = 0.0


# =============================================================================
# Action Normalizer
# =============================================================================

class ActionNormalizer:
    """Map normalized actions [-1, 1] to real action space."""
    
    def __init__(self, low: np.ndarray, high: np.ndarray):
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
    
    def action(self, a_norm: np.ndarray) -> np.ndarray:
        """Convert [-1,1] to [low, high]."""
        a_norm = np.clip(a_norm, -1.0, 1.0)
        return self.low + (a_norm + 1.0) * 0.5 * (self.high - self.low)
    
    def reverse_action(self, a_real: np.ndarray) -> np.ndarray:
        """Convert [low, high] to [-1, 1]."""
        return 2.0 * (a_real - self.low) / (self.high - self.low + 1e-8) - 1.0


def get_action_normalizer(env) -> ActionNormalizer:
    """Get action normalizer from environment with fallback support."""
    # Handle gym wrapper (e.g., TimeLimit)
    base_env = env.unwrapped if hasattr(env, 'unwrapped') else env
    
    # Try multiple attribute patterns for low/high bounds
    low, high = None, None
    
    # Pattern 1: Custom env attributes
    if hasattr(base_env, 'action_space_low') and hasattr(base_env, 'action_space_high'):
        low = base_env.action_space_low
        high = base_env.action_space_high
    # Pattern 2: Standard gym.spaces.Box attributes
    elif hasattr(base_env, 'action_space') and hasattr(base_env.action_space, 'low'):
        low = base_env.action_space.low
        high = base_env.action_space.high
    # Pattern 3: Check unwrapped env's action_space
    elif hasattr(env, 'action_space') and hasattr(env.action_space, 'low'):
        low = env.action_space.low
        high = env.action_space.high
    else:
        raise ValueError("Cannot find action space bounds in environment")
    
    try:
        from utils import ActionNormalizer as UtilsNormalizer
        return UtilsNormalizer(low, high)
    except Exception:
        return ActionNormalizer(low, high)



# =============================================================================
# Objective Extraction (from preference_engine)
# =============================================================================

# Primary objectives for circuit optimization
PRIMARY_OBJECTIVES = [
    ("FOML", "max"),
    ("FOMS", "max"),
    ("Active Area", "min"),
]
M = len(PRIMARY_OBJECTIVES)

# Soft constraints (尽量满足，不满足也可以接受)
# 格式: (key, target, margin, scale, w_viol, w_excess, direction)
# w_viol 设为很小的值，意味着不满足也没什么惩罚
SOFT_CONSTRAINTS = [
    # dcgain (dB): 目标100dB
    ("dcgain", 100.0, 10.0, 20.0, 0.1, 0.01, "max"),
    # setting_time (s): 目标 < 1e-6 (越小越好)
    ("setting_time", 1e-6, 1e-7, 1e-6, 0.1, 0.01, "min"),
    # cmrrdc (dB): 目标-100dB (越小越好)
    ("cmrrdc", -100.0, 10.0, 20.0, 0.05, 0.01, "min"),
    # PSRR (dB): 目标-100dB (越小越好)
    ("PSRR", -100.0, 10.0, 20.0, 0.05, 0.01, "min"),
    # GBW (Hz): 目标1MHz (越大越好)
    ("GBW", 1e6, 1e5, 1e6, 0.1, 0.01, "max"),
    # sr: 目标0.4 (越大越好)
    ("sr", 0.4, 0.1, 0.2, 0.1, 0.01, "max"),
]

# 向后兼容别名
SATISFICING_CONSTRAINTS = SOFT_CONSTRAINTS

# Hard constraints (必须满足)
# 只有 PM 是硬约束
HARD_CONSTRAINTS = [
    # phase_margin: 必须在 [45, 90] 之间
    ("phase_margin (deg)", ">=", 45.0, 45.0, 5.0),  # 权重较大
    ("phase_margin (deg)", "<=", 90.0, 45.0, 5.0),  # 权重较大
]


def extract_metrics(perf_info: Optional[Dict]) -> Dict[str, float]:
    """Extract relevant metrics from performance info."""
    if perf_info is None:
        return {}
    
    keys = [p[0] for p in PRIMARY_OBJECTIVES]
    keys += [s[0] for s in SATISFICING_CONSTRAINTS]
    keys += [h[0] for h in HARD_CONSTRAINTS]
    
    result = {}
    for key in set(keys):
        val = perf_info.get(key)
        if val is not None:
            result[key] = float(val)
    
    return result


def build_objectives(metrics: Dict[str, float]) -> np.ndarray:
    """Build objective vector (minimization form)."""
    f = np.zeros(M, dtype=np.float64)
    
    for i, (key, direction) in enumerate(PRIMARY_OBJECTIVES):
        val = metrics.get(key, np.nan)
        if not np.isfinite(val):
            val = 1e9
        else:
            if direction == "max":
                val = -val  # Convert to minimization
        f[i] = val
    return f

def unpack_reset(reset_ret) -> np.ndarray:
    """Safely unpack env.reset() return."""
    if isinstance(reset_ret, tuple):
        return reset_ret[0]
    return reset_ret

def unpack_step(step_ret):
    """Safely unpack env.step() return (4 or 5 tuple)."""
    # gymnasium: (obs, reward, terminated, truncated, info)
    # gym: (obs, reward, done, info)
    if len(step_ret) == 5:
        return step_ret
    elif len(step_ret) == 4:
        obs, reward, done, info = step_ret
        return obs, reward, done, False, info
    else:
        raise ValueError(f"Unexpected env.step return length: {len(step_ret)}")



def compute_violation(metrics: Dict[str, float]) -> Tuple[float, float]:
    """
    Compute total violation V and excess cost C.
    
    Returns:
        (V, C) where V = hard constraint violation, C = satisficing excess
    """
    V = 0.0  # Hard constraint violation
    C = 0.0  # Excess cost (auxiliary signal; does NOT define feasibility)
    
    # Hard constraints
    for key, op, threshold, scale, weight in HARD_CONSTRAINTS:
        val = metrics.get(key)
        if val is None or not np.isfinite(val):
            V += weight * 10.0  # Missing = severe violation
            continue
        
        if op == ">=":
            delta = max(0.0, threshold - val) / scale
        else:  # "<="
            delta = max(0.0, val - threshold) / scale
        
        V += weight * delta
    
    # Satisficing constraints: track excess beyond target+margin as an auxiliary signal.
    # Only HARD constraints contribute to "Violation" and define feasibility.
    for key, target, margin, scale, w_viol, w_excess, direction in SATISFICING_CONSTRAINTS:
        val = metrics.get(key)
        if val is not None and np.isfinite(val):
            if direction == "max":
                above = max(0.0, val - (target + margin)) / scale
            else:
                above = max(0.0, (target - margin) - val) / scale
            C += w_excess * above
    
    return float(V), float(C)


def compute_utility(objectives: np.ndarray, violation: float, excess: float,
                    ideal: np.ndarray, nadir: np.ndarray,
                    constraint_penalty: float = 10.0) -> float:
    """
    Compute expected utility with adaptive constraint penalty.
    
    U(x) = -max_k(w_k * f̃_k) - ρ*Σf̃_k - κ*V - λ*C
    
    Args:
        objectives: 目标向量 (最小化形式)
        violation: 约束违反程度 V
        excess: 超额成本 C
        ideal: 理想点
        nadir: 最差点
        constraint_penalty: 约束惩罚系数 κ (课程学习: 从小到大)
    """
    if objectives is None:
        return -1e9
    
    # Normalize objectives
    range_vec = nadir - ideal + 1e-9
    f_norm = (objectives - ideal) / range_vec
    f_norm = np.clip(f_norm, 0.0, 2.0)
    
    # Weighted Chebyshev (uniform weights for simplicity)
    w = np.ones(M) / M
    # 性能分数: 越小越好 (负值表示好)
    asf = -np.max(w * f_norm) - 1e-3 * np.sum(w * f_norm)
    
    # 约束惩罚：把约束退火罚项真正加回 utility
    # U = asf - κ·V - λ·C
    kappa = float(constraint_penalty)
    lam = 0.1 * kappa
    U = asf - kappa * float(violation) - lam * float(excess)
    
    # Scale utility by 10x to make values more readable
    return float(U * 10.0)


# =============================================================================
# Main Optimizer
# =============================================================================

class CircuitOptimizer:
    """
    Simplified Circuit Optimizer using Contrastive Preference PPO.
    
    Core flow:
    1. Rollout: Sample designs using policy
    2. Compute objectives and utility
    3. Compute contrastive advantages
    4. Generate DPO pairs
    5. Update policy (PPO + DPO)
    6. Update Pareto archive
    """
    
    def __init__(self,
                 env,
                 CktGraph,
                 policy_network: nn.Module,
                 config: Optional[OptimizerConfig] = None):
        """
        Initialize CircuitOptimizer.
        
        Args:
            env: Circuit simulation environment
            CktGraph: Circuit graph instance
            policy_network: Policy neural network
            config: Optimizer configuration
        """
        self.env = env
        self.CktGraph = CktGraph
        self.policy = policy_network
        self.config = config or OptimizerConfig()
        
        self.device = torch.device(self.config.device)
        self.policy.to(self.device)
        
        # Move graph tensors to device
        if hasattr(CktGraph, "edge_index"):
            CktGraph.edge_index = CktGraph.edge_index.to(self.device)
        if hasattr(CktGraph, "edge_type"):
            CktGraph.edge_type = CktGraph.edge_type.long().to(self.device)
        
        # Infer action dimension
        if hasattr(env, "action_space") and hasattr(env.action_space, "shape"):
            self.action_dim = int(env.action_space.shape[0])
        elif hasattr(env, "action_space_low"):
            self.action_dim = len(env.action_space_low)
        else:
            self.action_dim = 24
        
        # Get action normalizer
        self._normalizer = get_action_normalizer(env)
        
        # Pareto存档
        self.archive = ParetoArchive(
            capacity=self.config.archive_capacity,
            epsilon=self.config.archive_epsilon,
            objective_dim=M
        )
        
        # 算法选择
        common_kwargs = dict(
            policy=self.policy,
            objective_dim=M,
            device=self.config.device,
            feature_dim=32,
            hidden_dim=64,
            temperature=1.0,
            comparison_lr=1e-3,
            constraint_penalty_init=self.config.constraint_penalty_init,
            constraint_penalty_max=self.config.constraint_penalty_max,
            dual_lr=self.config.dual_lr,
            dual_ema_beta=self.config.dual_ema_beta,
            mean_clip=self.config.mean_clip,
            hv_ref_point=self.config.hv_ref_point,  # 传递手动设置的参考点
        )
        
        if self.config.algorithm == "CANPG":
            # 自然梯度版本 (CANPG)
            self.paps = CANPG(
                **common_kwargs,
                natural_lr=self.config.learning_rate,
            )
            print(f"[INFO] Using CANPG (Natural Policy Gradient)")
        elif self.config.algorithm == "DC_CAPS":
            # 双对比版本 (DC_CAPS)
            self.paps = DC_CAPS(
                **common_kwargs,
                policy_lr=self.config.learning_rate,
                clip_epsilon=self.config.clip_epsilon,
                ppo_epochs=self.config.ppo_epochs,
                entropy_coef=self.config.entropy_coef,
                target_kl=self.config.target_kl,
                max_grad_norm=self.config.max_grad_norm,
                # 对比学习 (可消融)
                use_feature_contrastive=self.config.use_feature_contrastive,
                use_action_contrastive=self.config.use_action_contrastive,
                act_contrastive_weight=self.config.act_contrastive_weight,
                contrastive_temperature=self.config.contrastive_temperature,
                contrastive_margin=self.config.contrastive_margin,
                memory_capacity=self.config.memory_capacity,
            )
            feat_str = "ON" if self.config.use_feature_contrastive else "OFF"
            act_str = "ON" if self.config.use_action_contrastive else "OFF"
            print(f"[INFO] Using DC_CAPS (FeatContrast:{feat_str}, ActContrast:{act_str})")
        elif self.config.algorithm == "CoPro":
            # CoPro: Moment-Projection E-step/M-step (Eq.11-13)
            self.paps = CAPS(
                **common_kwargs,
                policy_lr=self.config.learning_rate,
                ppo_epochs=self.config.ppo_epochs,
                entropy_coef=self.config.entropy_coef,
                target_kl=self.config.target_kl,
                max_grad_norm=self.config.max_grad_norm,
                # CoPro params
                copro_violation_tol=getattr(self.config, "copro_violation_tol", 0.0),
                copro_eta=getattr(self.config, "copro_eta", 0.5),
                copro_rho=getattr(self.config, "copro_rho", 0.5),
                copro_beta=getattr(self.config, "copro_beta", 0.0),
                copro_dual_lr=getattr(self.config, "copro_dual_lr", 0.2),
                copro_dual_iters=getattr(self.config, "copro_dual_iters", 50),
                copro_dual_tol=getattr(self.config, "copro_dual_tol", 1e-4),
                copro_delta0=getattr(self.config, "copro_delta0", 0.0),
                copro_deltaT=getattr(self.config, "copro_deltaT", 2000.0),
                copro_s_temp=getattr(self.config, "copro_s_temp", 1.0),
                copro_h_max=getattr(self.config, "copro_h_max", 1.0),
                copro_h_temp=getattr(self.config, "copro_h_temp", 0.2),
                copro_lambda_excess=getattr(self.config, "copro_lambda_excess", 0.0),
                copro_excess_temp=getattr(self.config, "copro_excess_temp", 1.0),
                copro_use_kl_early_stop=getattr(self.config, "copro_use_kl_early_stop", False),
                copro_kl_mult=getattr(self.config, "copro_kl_mult", 5.0),
            )
            print("[INFO] Using CoPro (Eq.11-13) E-step/M-step; rollout=policy")
        else:
            # 默认 CAPS
            self.paps = CAPS(
                **common_kwargs,
                policy_lr=self.config.learning_rate,
                clip_epsilon=self.config.clip_epsilon,
                ppo_epochs=self.config.ppo_epochs,
                entropy_coef=self.config.entropy_coef,
                target_kl=self.config.target_kl,
                max_grad_norm=self.config.max_grad_norm,
            )
            print(f"[INFO] Using CAPS (PPO-Clip)")
        
        # 8. Assert Action Dim consistency
        if hasattr(self.paps, "action_dim"):
            assert self.paps.action_dim == self.action_dim, \
                f"Action dim mismatch: CAPS={self.paps.action_dim}, Env={self.action_dim}"

        
        # Counters
        self.total_steps = 0
        
        # Best tracking
        self.best_step: Optional[int] = None
        self.best_feasible_reward: float = -float("inf")
        self.best_violation: float = float("inf")
        self.best_utility: float = -float("inf")
        self.best_record: Optional[Dict] = None
        
        # Top 5 best records (sorted by utility, descending)
        self.top5_records: List[Dict] = []
        
        # Best FOML & FOMS tracking
        self.best_foml: float = -float("inf")
        self.best_foml_record: Optional[Dict] = None
        self.best_foms: float = -float("inf")
        self.best_foms_record: Optional[Dict] = None
        
        # Running bounds for normalization
        self.ideal = np.full(M, np.inf)
        self.nadir = np.full(M, -np.inf)
        
        # Constraint annealing state
        self.constraint_penalty = self.config.constraint_penalty_init
        self.constraint_penalty_history: List[float] = []
        
        # Histories for diagnostics
        self.reward_history: List[float] = []  # Utility (penalized) history
        self.env_reward_history: List[float] = [] # Raw env reward history
        self.violation_history: List[float] = []
        self.loss_history: List[float] = []
        self.success_rate_history: List[float] = []
        self.archive_size_history: List[int] = []
        self.U_mean_history: List[float] = []
        self.U_std_history: List[float] = []
        self.preference_score_history: List[float] = []
        
        # Per-step stats
        self.reward_std_history: List[float] = []
        self.group_reward_min_history: List[float] = []
        self.group_reward_max_history: List[float] = []
        self.grad_norm_history: List[float] = []
        self.noise_history: List[float] = []
        self.advantage_min_history: List[float] = []
        self.advantage_max_history: List[float] = []
        
        # Action stats
        self.sent_action_min_history: List[float] = []
        self.sent_action_max_history: List[float] = []
        self.sent_action_mean_history: List[float] = []
        self.sent_action_std_history: List[float] = []
        
        # Compatibility with draw.py
        self._details_buffer: List[str] = []
        self._details_buffer_start_step: Optional[int] = None
        self._extra_details_buffer: List[str] = []
        self._extra_details_buffer_start_step: Optional[int] = None
        self.per_step_design_rewards: List[List[float]] = []
        self.per_step_extra_corner_rewards: List[List[float]] = []
        self.real_action_first5_history: List[Optional[np.ndarray]] = []
        self.use_kan = False
        self.kan_total_history: List[float] = []
        self.kan_recon_history: List[float] = []
        self.kan_pred_worst_history: List[float] = []
        self.kan_actual_worst_history: List[float] = []
        self._kan_pred_records: List = []
        self.wandb = None
        
        # NEW: Key diagnostic histories for training analysis
        self.feas_ratio_history: List[float] = []      # Feasibility ratio (should increase)
        self.mean_g_history: List[float] = []          # Mean constraint residual
        self.mean_score_history: List[float] = []      # Mean Lagrangian score (training target)
        self.frac_hv_positive_history: List[float] = [] # Fraction with ΔHV > 0 (should become > 0)
        
        # ========== ADAPTIVE CONTROLLERS ==========
        # PPO adaptive controller state
        self.current_lr = self.config.learning_rate
        self.ema_kl = self.config.target_kl  # Initialize at target
        self.ema_clip = self.config.clip_target
        self.lr_history: List[float] = []
        self.clip_eps_history: List[float] = []
        self.ppo_epochs_history: List[int] = []
        
        # Exploration adaptive controller state
        self.log_alpha = float(np.log(self.config.entropy_coef))  # For entropy adaptation
        self.noise_scale = self.config.noise_scale
        self.ema_feas_ratio = 0.1
        self.ema_frac_hv_pos = 0.1
        self.noise_scale_history: List[float] = []
        self.entropy_coef_history: List[float] = []
    
    # =========================================================================
    # Environment Interaction
    # =========================================================================
    
    def _reset_env(self) -> Tuple[np.ndarray, Dict]:
        """Reset environment."""
        for fn_name in ("fast_reset", "reset_fast", "reset_to_initial"):
            if hasattr(self.env, fn_name) and callable(getattr(self.env, fn_name)):
                return getattr(self.env, fn_name)()
        return self.env.reset()
    
    def _make_state_id(self, state: np.ndarray) -> str:
        """Create stable state identifier."""
        x = np.nan_to_num(np.asarray(state, dtype=np.float32), nan=0.0)
        return str(hash(np.round(x, 6).tobytes()))
    
    # =========================================================================
    # Rollout
    # =========================================================================
    

    
    def rollout(self, verbose: bool = False) -> List[Trajectory]:
        """Collect trajectories using parallel LHS sampling."""
        trajectories = []
        circuit_spec = "circuit_0"
        batch_objectives = []  # For batch-consistent normalization
        n_designs = self.config.num_designs_per_circuit
        
        # Step 1: Get initial state and compute SHARED state_id for the entire batch
        # FIX: state_id must be shared for action contrastive learning to work
        reset_ret = self._reset_env()
        state = unpack_reset(reset_ret)
        state = np.asarray(state, dtype=np.float32)
        state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        shared_state_id = self._make_state_id(state)  # SHARED across all designs
        shared_state = state.copy()  # Store initial state for trajectories
        
        if verbose:
            print(f"[DBG] Shared state_id: {shared_state_id}")
        
        # Step 2: Sample a group.
        # Paper alignment: for CoPro, sample from the old policy π_old; for other algorithms keep LHS for coverage.
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            if self.config.algorithm == "CoPro":
                actions_t, log_probs_t = self.paps.batch_sample_actions_policy(
                    state_t, n_samples=n_designs, noise_scale=self.noise_scale
                )
            else:
                actions_t, log_probs_t = self.paps.batch_sample_actions_lhs(
                    state_t, n_samples=n_designs, noise_scale=self.noise_scale
                )
            actions_np = actions_t.cpu().numpy()  # (n_designs, action_dim)
            log_probs_np = log_probs_t.cpu().numpy()  # (n_designs,)
        
        # DIAGNOSTIC: Print normalized action range
        if verbose:
            print(f"[DBG] noise_scale={self.noise_scale:.2f}")
            print(f"[DBG] Normalized actions range: [{actions_np.min():.4f}, {actions_np.max():.4f}]")
            print(f"[DBG] Action std across designs: {actions_np.std(axis=0).mean():.4f}")
        
        # Step 3: Evaluate each action - RESET before each step for one-step episode envs
        # BUT keep shared_state_id for action contrastive learning
        # IMPORTANT: Actions/log_probs were sampled from shared_state, so we MUST verify
        # that reset returns the same state, otherwise PPO math is broken
        for design_idx in range(n_designs):
            try:
                action = actions_np[design_idx]
                log_prob = float(log_probs_np[design_idx])
                
                # Reset environment before each action evaluation (one-step episode)
                reset_ret = self._reset_env()
                reset_state = unpack_reset(reset_ret)
                reset_state = np.asarray(reset_state, dtype=np.float32)
                reset_state = np.nan_to_num(reset_state, nan=0.0, posinf=0.0, neginf=0.0)
                
                # SAFETY CHECK: Verify reset state matches the state we sampled actions from
                # If they differ significantly, log_prob is invalid for PPO
                state_diff = float(np.abs(reset_state - shared_state).max())
                if state_diff > 1e-4 and design_idx == 0:
                    print(f"[WARN] Reset state differs from sample state (max diff={state_diff:.6f})")
                    print(f"       This may cause PPO math to be incorrect. Consider per-state sampling.")
                
                # Send NORMALIZED action directly to env (env handles mapping internally)
                step_ret = self.env.step(action)
                
                # For trajectory storage, compute mapped_real for logging only
                mapped_real = self._normalizer.action(action.copy())
                _, reward, done, _, info_raw = unpack_step(step_ret)
                reward = float(reward) if np.isfinite(reward) else -1e6
                
                if verbose and design_idx == 0:  # Only print first design to reduce noise
                    print(f"[DBG] Design {design_idx} reward={reward:.4f}, done={done}")

                # FIX 1: Handle nested perf_info structures
                info = info_raw if isinstance(info_raw, dict) else {}
                # Unwrap common nesting patterns introduced by env wrappers
                for _ in range(4):
                    if isinstance(info, dict) and "perf_info" in info and isinstance(info["perf_info"], dict):
                        info = info["perf_info"]
                        continue
                    if isinstance(info, dict) and "perf" in info and isinstance(info["perf"], dict):
                        info = info["perf"]
                        continue
                    break

                # Extract metrics and build trajectory
                metrics = extract_metrics(info)
                
                # Build objectives (primary objectives only; constraints handled separately)
                objectives = build_objectives(metrics)
                
                # Collect bounds for BATCH-CONSISTENT utility (Fix 5)
                batch_objectives.append(objectives)
                
                # Compute violation (Hard Only) and Excess (Soft Excess)
                violation, excess = compute_violation(metrics)
                
                # Create trajectory (utility will be computed post-batch)
                # FIX: Use shared_state and shared_state_id for action contrastive learning
                traj = Trajectory(
                    state=shared_state.copy(),
                    action=action.copy(),
                    objectives=objectives,
                    violation=violation,
                    excess_cost=excess,
                    utility=0.0,  # Placeholder, computed below
                    log_prob=log_prob,
                    old_log_prob=log_prob,
                    circuit_spec=circuit_spec,
                    design_idx=design_idx,
                    metrics=metrics,
                    state_id=shared_state_id,  # SHARED state_id
                    mapped_real_action=mapped_real,
                    env_reward=reward,  # Store raw environment reward
                )
                trajectories.append(traj)
                
            except Exception as e:
                print(f"Error in design {design_idx}: {e}")
                import traceback
                traceback.print_exc()
        
        # FIX 5: Compute batch-consistent bounds AFTER collecting all objectives
        if batch_objectives:
            batch_arr = np.array(batch_objectives)
            valid_mask = np.all(np.isfinite(batch_arr), axis=1)
            if np.any(valid_mask):
                valid_obj = batch_arr[valid_mask]
                batch_ideal = np.min(valid_obj, axis=0)
                batch_nadir = np.max(valid_obj, axis=0)
                # Update running bounds
                self.ideal = np.minimum(self.ideal, batch_ideal)
                self.nadir = np.maximum(self.nadir, batch_nadir)
            else:
                batch_ideal = self.ideal
                batch_nadir = self.nadir
        else:
            batch_ideal = self.ideal
            batch_nadir = self.nadir
        
        # Compute utility for all trajectories using SAME bounds
        for traj in trajectories:
            traj.utility = compute_utility(
                traj.objectives, traj.violation, traj.excess_cost,
                batch_ideal, batch_nadir,
                constraint_penalty=self.constraint_penalty,
            )
        
        # FIX 4: Diagnostic for state_id uniqueness
        unique_sids = len(set(t.state_id for t in trajectories))
        if unique_sids == len(trajectories) and len(trajectories) > 1:
            print(f"[WARN] All {len(trajectories)} state_ids unique - action contrastive may not work")
        
        return trajectories
    
    # =========================================================================
    # Adaptive Controllers
    # =========================================================================
    
    def _adapt_ppo_controllers(self, kl: float, clip_frac: float):
        """
        Adapt PPO hyperparameters based on KL and clip_fraction (closed-loop control).
        
        Rules:
        - lr: keep KL near target_kl
        - clip_epsilon: keep clip_fraction in [0.10, 0.25]
        - ppo_epochs: scale with KL deficit
        """
        beta = 0.9  # EMA decay
        
        # Update EMAs
        self.ema_kl = beta * self.ema_kl + (1 - beta) * kl
        self.ema_clip = beta * self.ema_clip + (1 - beta) * clip_frac
        
        # --- Adapt learning rate ---
        if self.ema_kl > 1.5 * self.config.target_kl:
            self.current_lr *= 0.5  # KL too high, reduce lr
        elif self.ema_kl < 0.5 * self.config.target_kl and self.ema_clip < 0.10:
            self.current_lr *= 1.05  # KL too low and not clipping much, increase lr
        
        self.current_lr = float(np.clip(self.current_lr, self.config.lr_min, self.config.lr_max))
        
        # Apply to optimizer
        for g in self.paps.policy_optimizer.param_groups:
            g["lr"] = self.current_lr
        
        # --- Adapt clip_epsilon ---
        eta = 0.10
        new_clip = self.paps.clip_epsilon * np.exp(eta * (self.config.clip_target - self.ema_clip))
        self.paps.clip_epsilon = float(np.clip(new_clip, self.config.clip_min, self.config.clip_max))
        
        # --- Adapt ppo_epochs ---
        base_epochs = 4
        epochs = round(base_epochs * self.config.target_kl / (self.ema_kl + 1e-6))
        self.paps.ppo_epochs = int(np.clip(epochs, 1, base_epochs))
        
        # Record history
        self.lr_history.append(self.current_lr)
        self.clip_eps_history.append(self.paps.clip_epsilon)
        self.ppo_epochs_history.append(self.paps.ppo_epochs)
    
    def _adapt_exploration_controllers(self, std_mean: float, action_std: float, 
                                        sat_frac: float, feas_ratio: float, 
                                        frac_hv_pos: float):
        """
        Adapt exploration hyperparameters based on training signals.
        
        Rules:
        - entropy_coef: pull std_mean toward std_target
        - noise_scale: adjust based on diversity and training progress
        """
        beta = 0.9
        
        # Update EMAs for exploration metrics
        self.ema_feas_ratio = beta * self.ema_feas_ratio + (1 - beta) * feas_ratio
        self.ema_frac_hv_pos = beta * self.ema_frac_hv_pos + (1 - beta) * frac_hv_pos
        
        # --- Adapt entropy_coef (like SAC alpha) ---
        alpha_lr = 0.05
        self.log_alpha += alpha_lr * (self.config.std_target - std_mean)
        alpha = float(np.exp(self.log_alpha))
        self.paps.entropy_coef = float(np.clip(alpha, 1e-4, 0.05))
        
        # --- Adapt noise_scale ---
        # Low diversity, not saturated: increase noise
        if action_std < 0.12 and sat_frac < 0.25:
            self.noise_scale *= 1.07
        # Too saturated: decrease noise
        if sat_frac > 0.35:
            self.noise_scale *= 0.93
        # Stuck (low feas, low HV signal): increase exploration
        if self.ema_frac_hv_pos < 0.10 and self.ema_feas_ratio < 0.20:
            self.noise_scale *= 1.05
        # Making progress (high feas, good HV signal): exploit more
        if self.ema_feas_ratio > 0.6 and self.ema_frac_hv_pos > 0.4:
            self.noise_scale *= 0.97
        
        self.noise_scale = float(np.clip(self.noise_scale, 
                                         self.config.noise_scale_min, 
                                         self.config.noise_scale_max))
        
        # Record history
        self.noise_scale_history.append(self.noise_scale)
        self.entropy_coef_history.append(self.paps.entropy_coef)
    
    # =========================================================================
    # Training
    # =========================================================================
    
    def train_step(self) -> Dict[str, float]:
        """
        Execute one training step.
        
        Returns:
            Dictionary of step metrics
        """
        step = self.total_steps + 1
        
        # FIX: Do NOT call update_constraint_penalty here!
        # κ update is handled by paps.train_step() using real mean_g (primal-dual).
        # Calling it here with mean_g=0 would corrupt the dual EMA.
        # Just read current κ for use in rollout utility calculation:
        self.constraint_penalty = float(self.paps.constraint_penalty)

        # 1. Rollout
        trajectories = self.rollout(verbose=True)
        
        # 2. CAPS训练步骤 (比较学习 + Pareto Rank PPO)
        update_metrics = self.paps.train_step(trajectories, step, verbose=True)
        
        # 同步约束惩罚 (CAPS内部已更新)
        self.constraint_penalty = self.paps.constraint_penalty
        self.constraint_penalty_history.append(float(self.constraint_penalty))
        
        # 6. Update archive
        for traj in trajectories:
            self.archive.add(traj)
        
        # 7. Track best
        self._update_best(trajectories, step)
        
        # 8. Collect step metrics
        utilities = [t.utility for t in trajectories]
        # rewards = [t.utility for t in trajectories]  # REMOVED: Don't use utility as reward
        env_rewards = [t.env_reward for t in trajectories] # Use raw env reward
        violations = [t.violation for t in trajectories]
        advs = [t.advantage for t in trajectories]
        pref_scores = [t.preference_score for t in trajectories]
        
        mean_utility = float(np.mean(utilities))
        mean_env_reward = float(np.mean(env_rewards))
        mean_violation = float(np.mean(violations))
        std_utility = float(np.std(utilities))
        
        # Track specific objectives
        obj_stats = {}
        for key in ["FOML", "FOMS", "Active Area", "Power"]:
            vals = [t.metrics.get(key, 0.0) for t in trajectories]
            obj_stats[f"mean_{key}"] = float(np.mean(vals))
            obj_stats[f"best_{key}"] = float(np.max(vals)) if key.startswith("FOM") else float(np.min(vals))
        
        success_mask = np.array([t.is_feasible for t in trajectories])
        success_rate = float(np.mean(success_mask)) if len(success_mask) > 0 else 0.0
        
        # Update histories
        self.total_steps = step
        self.reward_history.append(mean_utility) # Keep legacy name but store utility
        self.env_reward_history.append(mean_env_reward) # Store raw reward
        self.violation_history.append(mean_violation)
        self.loss_history.append(update_metrics.get("loss", 0.0))
        self.success_rate_history.append(success_rate)
        self.archive_size_history.append(len(self.archive))
        self.U_mean_history.append(mean_utility)
        self.U_std_history.append(std_utility)
        self.preference_score_history.append(float(np.mean(pref_scores)))
        self.advantage_min_history.append(float(np.min(advs)))
        self.advantage_max_history.append(float(np.max(advs)))
        
        # Current std - get from policy output (log_std no longer a separate parameter)
        with torch.no_grad():
            sample_state = torch.FloatTensor(trajectories[0].state).unsqueeze(0).to(self.config.device)
            _, log_std = self.paps._get_mean_logstd(sample_state)
            std_mean = float(torch.exp(log_std).mean().item())
        self.noise_history.append(std_mean)
        
        # NEW: Collect key diagnostic metrics from paps.train_step
        self.feas_ratio_history.append(update_metrics.get("feas_ratio", 0.0))
        self.mean_g_history.append(update_metrics.get("mean_g", 0.0))
        self.mean_score_history.append(update_metrics.get("mean_score", 0.0))
        self.frac_hv_positive_history.append(update_metrics.get("frac_hv_positive", 0.0))
        
        # ========== ADAPTIVE CONTROLLERS ==========
        # Compute action stats for exploration controller
        sent_vals = np.concatenate([t.action.ravel() for t in trajectories])
        action_std = float(np.std(sent_vals))
        sat_frac = float(np.mean(np.abs(sent_vals) > 0.95))
        
        # PPO adaptive controllers (lr, clip, epochs)
        kl = update_metrics.get("kl", self.config.target_kl)
        clip_frac = update_metrics.get("clip_fraction", self.config.clip_target)
        self._adapt_ppo_controllers(kl, clip_frac)
        
        # Exploration adaptive controllers (entropy, noise_scale)
        feas_ratio = update_metrics.get("feas_ratio", 0.0)
        frac_hv_pos = update_metrics.get("frac_hv_positive", 0.0)
        self._adapt_exploration_controllers(std_mean, action_std, sat_frac, feas_ratio, frac_hv_pos)
        
        # Action stats
        sent_vals = np.concatenate([t.action.ravel() for t in trajectories])
        self.sent_action_min_history.append(float(np.min(sent_vals)))
        self.sent_action_max_history.append(float(np.max(sent_vals)))
        self.sent_action_mean_history.append(float(np.mean(sent_vals)))
        self.sent_action_std_history.append(float(np.std(sent_vals)))
        
        # draw.py compatibility
        self.per_step_design_rewards.append(env_rewards)
        
        # FIX: Use batch MEAN for real action, not just trajectories[0]
        # This gives a proper view of whether actions are converging
        if trajectories:
            real_actions = [t.mapped_real_action for t in trajectories 
                           if t.mapped_real_action is not None and len(t.mapped_real_action) >= 5]
            if real_actions:
                real5 = np.stack([a[:5] for a in real_actions], axis=0)  # [N, 5]
                self.real_action_first5_history.append(real5.mean(axis=0).copy())
            else:
                self.real_action_first5_history.append(None)
        else:
            self.real_action_first5_history.append(None)
        
        # Pareto前沿占比 (rank=1的设计比例)
        from core.paps import compute_pareto_ranks
        ranks = compute_pareto_ranks(trajectories)
        pareto_front_frac = float(np.mean([r == 1 for r in ranks])) if ranks else 0.0
        
        # Diagnostics
        if step % self.config.diagnostics_every == 0:
            sat_frac = float(np.mean(np.abs(sent_vals) > 0.95))
            diag = {
                "step": step,
                "constraint_penalty": self.constraint_penalty,
                "comparison_loss": update_metrics.get("comparison_loss", 0.0),
                "feat_contrastive": update_metrics.get("feat_contrastive_loss", 0.0),
                "act_contrastive": update_metrics.get("act_contrastive_loss", 0.0),
                "utility_mean": mean_utility,
                "env_reward_mean": mean_env_reward,
                "violation_mean": mean_violation,
                "pareto_front_frac": pareto_front_frac,
                "action_saturation": sat_frac,
                "entropy": update_metrics.get("entropy", 0.0),
                "kl": update_metrics.get("kl", 0.0),
                "clip_fraction": update_metrics.get("clip_fraction", 0.0),
                "std_mean": std_mean,
                "archive_size": len(self.archive),
                **obj_stats,  # Add objective stats to diag
            }
            print(f"[DIAG] {json.dumps(diag)}")
        
        return {
            "step": step,
            "loss": update_metrics.get("loss", 0.0),
            "mean_utility": mean_utility,
            "mean_env_reward": mean_env_reward,
            "mean_violation": mean_violation,
            "pareto_front_frac": pareto_front_frac,
            "feat_contrastive_loss": update_metrics.get("feat_contrastive_loss", 0.0),
            "act_contrastive_loss": update_metrics.get("act_contrastive_loss", 0.0),
            "archive_size": len(self.archive),
            "trajectories": trajectories, # Return for checkpointing
            **obj_stats, # Return objectives
        }
    
    def _update_best(self, trajectories: List[Trajectory], step: int):
        """Update best record based on Feasibility > Reward > Violation."""
        for traj in trajectories:
            is_feasible = traj.is_feasible
            reward = traj.env_reward
            violation = traj.violation
            
            updated = False
            
            # 1. New feasible, old infeasible -> Update
            if is_feasible and self.best_feasible_reward == -float("inf"):
                updated = True
            
            # 2. Both feasible -> Better reward -> Update
            elif is_feasible and reward > self.best_feasible_reward:
                updated = True
                
            # 3. Both infeasible -> Lower violation -> Update (only if no feasible found yet)
            elif not is_feasible and self.best_feasible_reward == -float("inf"):
                if violation < self.best_violation:
                    self.best_violation = violation
                    # We track best RECORD even if infeasible, but keep best_feasible_reward as -inf
                    # to indicate we haven't found a feasible one yet.
                    # Ideally we want to save the "least bad" design if no feasible one exists.
                    updated = True
            
            if updated:
                if is_feasible:
                    self.best_feasible_reward = reward
                    
                self.best_step = step
                self.best_utility = float(traj.utility)
                self.best_record = {
                    "utility": float(traj.utility),
                    "env_reward": float(traj.env_reward),
                    "violation": float(traj.violation),
                    "is_feasible": bool(is_feasible),
                    "step": step,
                    "circuit_spec": traj.circuit_spec,
                    "design_idx": traj.design_idx,
                    "metrics": traj.metrics,
                }
            
            # Update best FOML (maximize) - only if feasible
            if is_feasible:
                foml = traj.metrics.get("FOML")
                if foml is not None and np.isfinite(foml):
                    if foml > self.best_foml:
                        self.best_foml = foml
                        self.best_foml_record = {
                            "utility": float(traj.utility),
                            "env_reward": float(traj.env_reward),
                            "violation": float(traj.violation),
                            "is_feasible": bool(is_feasible),
                            "step": step,
                            "circuit_spec": traj.circuit_spec,
                            "design_idx": traj.design_idx,
                            "metrics": traj.metrics,
                        }
            
                # Update best FOMS (maximize) - only if feasible
                foms = traj.metrics.get("FOMS")
                if foms is not None and np.isfinite(foms):
                    if foms > self.best_foms:
                        self.best_foms = foms
                        self.best_foms_record = {
                            "utility": float(traj.utility),
                            "env_reward": float(traj.env_reward),
                            "violation": float(traj.violation),
                            "is_feasible": bool(is_feasible),
                            "step": step,
                            "circuit_spec": traj.circuit_spec,
                            "design_idx": traj.design_idx,
                            "metrics": traj.metrics,
                        }
            
            # Update top5_records: keep top 5 by (is_feasible DESC, env_reward DESC)
            new_record = {
                "utility": float(traj.utility),
                "env_reward": float(traj.env_reward),
                "violation": float(traj.violation),
                "is_feasible": bool(is_feasible),
                "step": step,
                "circuit_spec": traj.circuit_spec,
                "design_idx": traj.design_idx,
                "metrics": traj.metrics.copy() if traj.metrics else {},
            }
            self.top5_records.append(new_record)
            # Sort by (is_feasible DESC, env_reward DESC) and keep top 5
            self.top5_records.sort(key=lambda r: (r["is_feasible"], r["env_reward"]), reverse=True)
            self.top5_records = self.top5_records[:5]
    
    def train(self,
              num_steps: int,
              eval_interval: int = 50,
              save_interval: int = 100,
              save_dir: str = "./saved_weights"):
        """
        Main training loop.
        
        Args:
            num_steps: Total training steps
            eval_interval: Evaluate every N steps
            save_interval: Save model every N steps
            save_dir: Directory for saved models
        """
        print("=" * 60)
        print("Starting Circuit Optimization Training")
        print("=" * 60)
        print(f"Steps: {num_steps}, Designs/step: {self.config.num_designs_per_circuit}")
        print(f"Algorithm: {self.config.algorithm}, Archive: {self.config.archive_capacity}")
        if self.config.algorithm == "DC_CAPS":
            print(f"Feature Contrastive: {self.config.use_feature_contrastive}")
            print(f"Action Contrastive: {self.config.use_action_contrastive}")
        print("=" * 60)
        
        os.makedirs("./logs", exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)
        
        for step in range(1, num_steps + 1):
            print(f"\n{'='*60}")
            print(f"Step {step}/{num_steps}")
            print(f"{'='*60}")
            
            metrics = self.train_step()
            trajectories = metrics.pop("trajectories") # Extract for saving
            
            # Summary
            print(f"\n{'='*60}")
            print(f"Step {step} Summary:")
            print(f"  Env Reward: {metrics.get('mean_env_reward', 0):.4f} (Raw)")
            print(f"  Violation: {metrics.get('mean_violation', 0):.4f}")
            print(f"  Utility: {metrics['mean_utility']:.4f} (Penalized)")
            print(f"  Pareto Front: {metrics['pareto_front_frac']:.2%}")
            print(f"  FeatC: {metrics.get('feat_contrastive_loss', 0):.4f}, ActC: {metrics.get('act_contrastive_loss', 0):.4f}")
            print(f"  Archive Size: {metrics['archive_size']}")
            if self.best_record:
                # Show Best Feasible Reward or Best Violation
                if self.best_feasible_reward > -float("inf"):
                    print(f"  Best Feasible Reward: {self.best_feasible_reward:.4f} (step {self.best_step})")
                else:
                    print(f"  Best Violation: {self.best_violation:.4f} (step {self.best_step})")
            print(f"{'='*60}")
            
            # Visualization
            # Use MEAN UTILITY for plot to show real progress
            draw_log_step(self, step, [], metrics['loss'], 0.0, 
                         metrics.get('mean_utility', 0.0), 0.0, 0.0)
            
            # Save
            if step % save_interval == 0:
                self._save_model(save_dir, step)
            
            # Detailed logging every 5 steps (and also on first step)
            if step % 5 == 0 or step == 1:
                # Save checkpoint data (detailed metrics & trajectories)
                self._save_checkpoint_data("./logs", step, trajectories, metrics)
                
                # Save best record (pickle)
                if self.best_record:
                    with open(os.path.join("./logs", "best_record.pkl"), "wb") as f:
                        pickle.dump(self.best_record, f)
                
                # Plot
                self._plot_progress()
        
        print("\n" + "=" * 60)
        print("Training Complete!")
        print("=" * 60)
        
        self._save_model(save_dir, num_steps)
    
    def _save_model(self, save_dir: str, step: int):
        """Save model checkpoint."""
        path = os.path.join(save_dir, f"policy_step_{step}.pth")
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            # NOTE: log_std is now part of policy output, not a separate parameter
            "step": step,
            "best_feasible_reward": self.best_feasible_reward,
        }, path)
        print(f"Model saved: {path}")
    
    def _save_checkpoint_data(self, log_dir: str, step: int, 
                              trajectories: List[Trajectory], metrics: Dict):
        """Save detailed checkpoint data (pickle)."""
        path = os.path.join(log_dir, f"checkpoint_data_step_{step}.pkl")
        
        # Select best 5 trajectories for detailed saving
        # Sort by: Feasibility (desc), then Utility (desc) -> Pure Performance
        sorted_trajs = sorted(trajectories, key=lambda t: (t.is_feasible, t.utility), reverse=True)
        top_trajs = []
        for t in sorted_trajs[:5]:
            top_trajs.append({
                "utility": t.utility,
                "env_reward": t.env_reward,
                "violation": t.violation,
                "metrics": t.metrics,
                "action": t.action,
                "real_action": t.mapped_real_action,
                "spec": t.circuit_spec,
                # Explicit optimization targets for easy analysis
                "FOML": t.metrics.get("FOML"),
                "FOMS": t.metrics.get("FOMS"),
                "Area": t.metrics.get("Active Area"),
                "Power": t.metrics.get("Power"),
            })
            
        data = {
            "step": step,
            "metrics": metrics,
            "top_trajectories": top_trajs,
            "best_feasible_reward": self.best_feasible_reward,
            "archive_size": len(self.archive),
            "timestamp": datetime.now().isoformat(),
        }
        
        with open(path, "wb") as f:
            pickle.dump(data, f)
        
        # Also save as human-readable .txt log
        txt_path = os.path.join(log_dir, f"checkpoint_step_{step}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"=== Checkpoint Step {step} ===\n")
            f.write(f"Timestamp: {data['timestamp']}\n")
            f.write(f"Best Feasible Reward: {self.best_feasible_reward:.6f}\n")
            f.write(f"Archive Size: {len(self.archive)}\n\n")
            
            f.write("--- Training Metrics ---\n")
            for k, v in metrics.items():
                f.write(f"  {k}: {v}\n")
            
            f.write("\n--- Top 5 Trajectories (Current Step) ---\n")
            for i, t in enumerate(top_trajs):
                f.write("\n" + "=" * 70 + "\n")
                f.write(f"RANK {i+1}\n")
                f.write("=" * 70 + "\n")
                
                # Basic information
                f.write("--- Basic Information ---\n")
                f.write(f"Circuit Spec: {t.get('spec', 'N/A')}\n\n")
                
                # Reward and constraint information
                f.write("--- Reward & Feasibility ---\n")
                f.write(f"Environment Reward (env_reward): {t.get('env_reward', 0.0):.6f}\n")
                f.write(f"Utility (Penalized): {t.get('utility', 'N/A'):.6f}\n")
                f.write(f"Violation (Hard Constraints): {t.get('violation', 'N/A'):.6f}\n\n")
                
                # Performance metrics (complete)
                metrics_dict = t.get('metrics', {})
                if metrics_dict:
                    f.write("--- Complete Performance Metrics ---\n\n")
                    
                    # Optimization targets
                    optimization_targets = ['FOML', 'FOMS', 'Active Area', 'Power']
                    f.write("Optimization Targets (Primary Objectives):\n")
                    for target in optimization_targets:
                        if target in metrics_dict:
                            f.write(f"  {target}: {metrics_dict[target]}\n")
                    
                    # Hard constraints
                    f.write("\nHard Constraints (Must Satisfy):\n")
                    hard_constraint_keys = ['phase_margin (deg)']
                    for key in hard_constraint_keys:
                        if key in metrics_dict:
                            val = metrics_dict[key]
                            status = "✓ PASS" if 45.0 <= val <= 90.0 else "✗ FAIL"
                            f.write(f"  {key}: {val} {status}\n")
                    
                    # Soft constraints
                    soft_constraint_keys = ['dcgain', 'setting_time', 'cmrrdc', 'PSRR',
                                           'GBW', 'sr', 'vos', 'TC', 'PSRP', 'PSRN']
                    f.write("\nSoft Constraints & Specifications (Try to Satisfy):\n")
                    for key in soft_constraint_keys:
                        if key in metrics_dict:
                            f.write(f"  {key}: {metrics_dict[key]}\n")
                    
                    # Debug: Write ALL metrics
                    f.write("\n--- DEBUG: All Available Metrics ---\n")
                    for k, v in sorted(metrics_dict.items()):
                        f.write(f"  {k}: {v}\n")
                    
                    # Other metrics
                    categorized_keys = set(optimization_targets) | set(hard_constraint_keys) | set(soft_constraint_keys)
                    other_keys = [k for k in metrics_dict.keys() 
                                 if k not in categorized_keys]
                    if other_keys:
                        f.write("\nOther Metrics:\n")
                        for key in sorted(other_keys):
                            f.write(f"  {key}: {metrics_dict[key]}\n")
                    
                    f.write("\n")
                
                # Action information
                if t.get('real_action') is not None:
                    f.write("--- Action ---\n")
                    f.write(f"Real Action (first 10): {t.get('real_action')[:10]}\n")
                    f.write(f"Action Shape: {t.get('real_action').shape}\n\n")
            
            f.write("=" * 70 + "\n")
        
        # Save best reward with complete information to a separate file
        self._save_best_reward(log_dir, step)
        
        # Save global top5 trajectories from archive
        self._save_global_top5(log_dir, step)
        # print(f"Checkpoint data saved: {path}")
    
    def _write_best_trajectory_detail(self, f, title: str, record: Dict):
        """Helper method to write trajectory details to file."""
        f.write("=" * 70 + "\n")
        f.write(title + "\n")
        f.write("=" * 70 + "\n\n")
        
        # Basic information
        f.write("--- Basic Information ---\n")
        f.write(f"Updated at Step: {record.get('step', 'N/A')}\n")
        f.write(f"Circuit Spec: {record.get('circuit_spec', 'N/A')}\n")
        f.write(f"Design Index: {record.get('design_idx', 'N/A')}\n\n")
        
        # Reward and constraint information
        f.write("--- Reward & Feasibility ---\n")
        f.write(f"Environment Reward (env_reward): {record.get('env_reward', 'N/A'):.6f}\n")
        f.write(f"Utility (Penalized): {record.get('utility', 'N/A'):.6f}\n")
        f.write(f"Violation (Hard Constraints): {record.get('violation', 'N/A'):.6f}\n")
        f.write(f"Is Feasible: {record.get('is_feasible', 'N/A')}\n\n")
        
        # Performance metrics
        metrics = record.get('metrics', {})
        if metrics:
            f.write("--- Complete Performance Metrics ---\n\n")
            
            # Categorize metrics
            optimization_targets = ['FOML', 'FOMS', 'Active Area', 'Power']
            hard_constraint_keys = ['phase_margin (deg)']
            soft_constraint_keys = ['dcgain', 'setting_time', 'cmrrdc', 'PSRR',
                                   'GBW', 'sr', 'vos', 'TC', 'PSRP', 'PSRN']
            
            # Optimization targets
            f.write("Optimization Targets (Primary Objectives):\n")
            for target in optimization_targets:
                if target in metrics:
                    f.write(f"  {target}: {metrics[target]}\n")
            
            # Hard constraints
            f.write("\nHard Constraints (Must Satisfy):\n")
            for key in hard_constraint_keys:
                if key in metrics:
                    val = metrics[key]
                    status = "✓ PASS" if 45.0 <= val <= 90.0 else "✗ FAIL"
                    f.write(f"  {key}: {val} {status}\n")
            
            # Soft constraints
            f.write("\nSoft Constraints & Specifications (Try to Satisfy):\n")
            for key in soft_constraint_keys:
                if key in metrics:
                    f.write(f"  {key}: {metrics[key]}\n")
            
            # Debug: Write ALL metrics to see what's available
            f.write("\n--- DEBUG: All Available Metrics ---\n")
            for k, v in sorted(metrics.items()):
                f.write(f"  {k}: {v}\n")
            
            # Other metrics not yet categorized
            categorized_keys = set(optimization_targets) | set(hard_constraint_keys) | set(soft_constraint_keys)
            other_keys = [k for k in metrics.keys() if k not in categorized_keys]
            if other_keys:
                f.write("\nOther Metrics:\n")
                for key in sorted(other_keys):
                    f.write(f"  {key}: {metrics[key]}\n")
            
            f.write("\n")
    
    def _save_best_reward(self, log_dir: str, step: int):
        """Save top 5 best reward trajectories with complete performance details to a separate file."""
        if not self.top5_records and not self.best_record:
            return
        
        best_file = os.path.join(log_dir, f"best_reward_step_{step}.txt")
        with open(best_file, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("TOP 5 BEST REWARD SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Current Step: {step}\n\n")
            
            # Top 5 Best Reward trajectories
            if self.top5_records:
                for rank, record in enumerate(self.top5_records, 1):
                    f.write("-" * 70 + "\n")
                    f.write(f"RANK {rank} - Best Reward Trajectory\n")
                    f.write("-" * 70 + "\n")
                    self._write_best_trajectory_detail(f, f"RANK {rank}", record)
                    f.write("\n")
            elif self.best_record:
                # Fallback to single best_record if top5_records not available
                self._write_best_trajectory_detail(f, "BEST REWARD TRAJECTORY", self.best_record)
                f.write("\n")
            
            f.write("=" * 70 + "\n")
            f.write("SPECIAL RECORDS (BEST FOML / FOMS)\n")
            f.write("=" * 70 + "\n\n")
            
            # Best FOML trajectory
            if self.best_foml_record and self.best_foml > -float("inf"):
                f.write(f"Best FOML: {self.best_foml:.6f}\n")
                self._write_best_trajectory_detail(f, "BEST FOML TRAJECTORY", self.best_foml_record)
                f.write("\n")
            
            # Best FOMS trajectory
            if self.best_foms_record and self.best_foms > -float("inf"):
                f.write(f"Best FOMS: {self.best_foms:.6f}\n")
                self._write_best_trajectory_detail(f, "BEST FOMS TRAJECTORY", self.best_foms_record)
                f.write("\n")
            
            f.write("=" * 70 + "\n")
    
    def _save_global_top5(self, log_dir: str, step: int):
        """Save global top5 trajectories from archive with complete performance details."""
        if not self.archive or len(self.archive) == 0:
            return
        
        # Get all trajectories from archive and sort by (feasibility, utility)
        all_trajs = self.archive.trajectories
        sorted_trajs = sorted(all_trajs, key=lambda t: (t.is_feasible, t.utility), reverse=True)
        top5_trajs = sorted_trajs[:5]
        
        global_top5_file = os.path.join(log_dir, f"global_top5_step_{step}.txt")
        with open(global_top5_file, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("GLOBAL TOP 5 TRAJECTORIES (FROM ARCHIVE)\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Total Archive Size: {len(self.archive)}\n")
            f.write(f"Updated at Step: {step}\n\n")
            
            for rank, traj in enumerate(top5_trajs, 1):
                f.write("=" * 70 + "\n")
                f.write(f"RANK {rank}\n")
                f.write("=" * 70 + "\n\n")
                
                # Basic information
                f.write("--- Basic Information ---\n")
                f.write(f"Circuit Spec: {traj.circuit_spec}\n")
                f.write(f"Design Index: {traj.design_idx}\n\n")
                
                # Reward and constraint information
                f.write("--- Reward & Feasibility ---\n")
                f.write(f"Environment Reward (env_reward): {traj.env_reward:.6f}\n")
                f.write(f"Utility (Penalized): {traj.utility:.6f}\n")
                f.write(f"Violation (Hard Constraints): {traj.violation:.6f}\n")
                f.write(f"Is Feasible: {traj.is_feasible}\n")
                f.write(f"Preference Score: {traj.preference_score:.6f}\n")
                f.write(f"Advantage: {traj.advantage:.6f}\n\n")
                
                # Performance metrics (complete)
                metrics = traj.metrics
                if metrics:
                    f.write("--- Complete Performance Metrics ---\n\n")
                    
                    # Optimization targets
                    optimization_targets = ['FOML', 'FOMS', 'Active Area', 'Power']
                    f.write("Optimization Targets (Primary Objectives):\n")
                    for target in optimization_targets:
                        if target in metrics:
                            f.write(f"  {target}: {metrics[target]}\n")
                    
                    # Hard constraints
                    f.write("\nHard Constraints (Must Satisfy):\n")
                    hard_constraint_keys = ['phase_margin (deg)']
                    for key in hard_constraint_keys:
                        if key in metrics:
                            val = metrics[key]
                            status = "✓ PASS" if 45.0 <= val <= 90.0 else "✗ FAIL"
                            f.write(f"  {key}: {val} {status}\n")
                    
                    # Soft constraints
                    soft_constraint_keys = ['dcgain', 'setting_time', 'cmrrdc', 'PSRR',
                                           'GBW', 'sr', 'vos', 'TC', 'PSRP', 'PSRN']
                    f.write("\nSoft Constraints & Specifications (Try to Satisfy):\n")
                    for key in soft_constraint_keys:
                        if key in metrics:
                            f.write(f"  {key}: {metrics[key]}\n")
                    
                    # Debug: Write ALL metrics
                    f.write("\n--- DEBUG: All Available Metrics ---\n")
                    for k, v in sorted(metrics.items()):
                        f.write(f"  {k}: {v}\n")
                    
                    # Other metrics
                    categorized_keys = set(optimization_targets) | set(hard_constraint_keys) | set(soft_constraint_keys)
                    other_keys = [k for k in metrics.keys() 
                                 if k not in categorized_keys]
                    if other_keys:
                        f.write("\nOther Metrics:\n")
                        for key in sorted(other_keys):
                            f.write(f"  {key}: {metrics[key]}\n")
                    
                    f.write("\n")
                
                # Action information
                if traj.mapped_real_action is not None:
                    f.write("--- Action ---\n")
                    f.write(f"Real Action (first 10): {traj.mapped_real_action[:10]}\n")
                    f.write(f"Action Shape: {traj.mapped_real_action.shape}\n\n")
            
            f.write("=" * 70 + "\n")
    
    def _plot_progress(self):

        """Plot training progress."""
        try:
            draw_plot_progress(self)
        except Exception:
            pass
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Select action for inference."""
        return self.paps.select_action(state, deterministic)


# =============================================================================
# Backward Compatibility Aliases
# =============================================================================

# For backward compatibility with existing code
GRPOAgent = CircuitOptimizer

# Episode alias for backward compatibility  
Episode = Trajectory
