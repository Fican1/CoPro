"""
CoPro (Constrained Projection Policy Optimization) for AnalogGym-style black-box optimization.

This module implements the paper's CoPro update:
  - Sample a group under the old policy for each context.
  - E-step: solve a KL-regularized, moment-constrained projection to obtain nonnegative weights q* over the group.
  - M-step: project the policy toward q* via weighted maximum likelihood (optionally with a trust-region KL term).

Notes:
  - Objectives are assumed to be in *minimization* form.
  - Feasibility is encoded by a nonnegative violation v(x) where v=0 is feasible.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .trajectory import Trajectory


def pareto_nondominated(points: np.ndarray) -> np.ndarray:
    """Return the nondominated subset for minimization objectives."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return pts
    n = pts.shape[0]
    keep = np.ones((n,), dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        # A point is dominated if another point is <= in all dims and < in at least one.
        p = pts[i]
        dom = np.all(pts <= p[None, :], axis=1) & np.any(pts < p[None, :], axis=1)
        dom[i] = False
        keep[dom] = False
    return pts[keep]


def hypervolume_2d(points: np.ndarray, ref: np.ndarray) -> float:
    """Exact 2D hypervolume for minimization."""
    if points is None or len(points) == 0:
        return 0.0
    pts = pareto_nondominated(points)
    if pts.size == 0:
        return 0.0
    pts = pts[np.argsort(pts[:, 0])]
    hv = 0.0
    prev_y = float(ref[1])
    for x, y in pts:
        if x >= ref[0] or y >= ref[1]:
            continue
        height = max(0.0, prev_y - float(y))
        width = max(0.0, float(ref[0]) - float(x))
        hv += width * height
        prev_y = min(prev_y, float(y))
    return float(hv)


def _hv_mc_samples(dim: int, base: int) -> int:
    dim = max(2, int(dim))
    base = max(1024, int(base))
    scaled = int(base * (4.0 / dim))
    return int(np.clip(scaled, 1024, base))


def hv_improvement_per_point_mc_shared(
    candidates: np.ndarray,
    archive: Optional[np.ndarray],
    ref: np.ndarray,
    base_mc_samples: int = 8192,
    seed: int = 0,
) -> np.ndarray:
    """
    Per-point feasible HV improvement:
        ΔHV(x_i) = HV(archive ∪ {x_i}) - HV(archive)
    Uses shared Monte Carlo samples for dim >= 3.
    """
    if candidates is None or len(candidates) == 0:
        return np.array([], dtype=np.float32)

    cand = np.asarray(candidates, dtype=np.float32)
    dim = cand.shape[1]
    ref = np.asarray(ref, dtype=np.float32)

    if archive is None or len(archive) == 0:
        gains = np.zeros((len(cand),), dtype=np.float32)
        for i in range(len(cand)):
            p = cand[i]
            ideal = p
            box = ref - ideal
            if np.any(box <= 1e-12):
                gains[i] = 0.0
                continue
            gains[i] = float(np.prod(np.maximum(ref - p, 0.0)))
        return gains

    arch = pareto_nondominated(np.asarray(archive, dtype=np.float32))
    if arch.size == 0:
        return hv_improvement_per_point_mc_shared(cand, None, ref, base_mc_samples, seed)

    if dim == 2:
        base = hypervolume_2d(arch, ref)
        gains = np.zeros((len(cand),), dtype=np.float32)
        for i in range(len(cand)):
            new_set = pareto_nondominated(np.vstack([arch, cand[i : i + 1]]))
            gains[i] = float(hypervolume_2d(new_set, ref) - base)
        return gains

    n_mc = _hv_mc_samples(dim, base_mc_samples)
    rng = np.random.RandomState(seed)

    ideal_arch = np.min(arch, axis=0)
    ideal_cand = np.min(cand, axis=0)
    ideal = np.minimum(ideal_arch, ideal_cand)

    box = ref - ideal
    if np.any(box <= 1e-12):
        return np.zeros((len(cand),), dtype=np.float32)

    samples = ideal + rng.rand(n_mc, dim).astype(np.float32) * box.astype(np.float32)
    dom_arch = np.any(np.all(arch[:, None, :] <= samples[None, :, :], axis=2), axis=0)
    base_cnt = int(dom_arch.sum())
    vol = float(np.prod(box))

    gains = np.zeros((len(cand),), dtype=np.float32)
    for i in range(len(cand)):
        p = cand[i]
        dom_p = np.all(p[None, :] <= samples, axis=1)
        dom_new = dom_arch | dom_p
        gains[i] = float((int(dom_new.sum()) - base_cnt) / float(n_mc) * vol)
    return gains


def robust_tanh_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Robust normalize (median/MAD) then tanh to roughly [-1, 1]."""
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) + eps
    z = (x - med) / (1.4826 * mad + eps)
    return np.tanh(z).astype(np.float32)


def tanh_normalize(x: np.ndarray, temp: float = 1.0, eps: float = 1e-8) -> np.ndarray:
    """Standardize within-group using mean/std then apply a temperature-scaled tanh."""
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    mean = float(np.mean(x))
    std = float(np.std(x)) + eps
    z = (x - mean) / std
    t = max(eps, float(temp))
    return np.tanh(z / t).astype(np.float32)


@dataclass
class CoProConfig:
    # Rollout / optimization
    group_size: int = 8
    learning_rate: float = 1e-4
    ppo_epochs: int = 4
    entropy_coef: float = 0.01
    max_grad_norm: float = 2.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # CoPro (paper notation)
    tau_kl: float = 0.5  # τ_KL in the paper (called eta in some code)
    rho: float = 0.5  # τ_c = rho * max(h)
    beta: float = 0.0  # M-step trust region weight on KL(pi || pi_ref)

    dual_lr: float = 0.2
    dual_iters: int = 50
    dual_tol: float = 1e-4

    # Relaxed feasibility moment (only used when no feasible anchor exists)
    delta0: float = 0.0
    deltaT: float = 2000.0

    # s/h shaping
    s_temp: float = 1.0
    h_max: float = 1.0
    h_temp: float = 0.2

    # Feasibility residual g(x)
    violation_tol: float = 0.0
    feasibility_slack: float = 0.1  # eps_feas in the paper
    v_scale_beta: float = 0.95
    v_clip: float = 1e6

    # HV settings
    hv_ref_point: Optional[np.ndarray] = None  # minimization-space reference; optional
    hv_mc_samples: int = 8192
    hv_norm_beta: float = 0.95
    hv_ref_value: float = 1.1  # fallback reference in normalized space
    max_archive_size: int = 512

    # Weight bank for objective utility (dense fallback)
    weight_bank_size: int = 32


class CoPro(nn.Module):
    def __init__(self, policy: nn.Module, objective_dim: int, config: CoProConfig):
        super().__init__()
        self.policy = policy
        self.objective_dim = int(objective_dim)
        self.config = config

        self.device = torch.device(self.config.device)
        self.policy.to(self.device)

        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=float(self.config.learning_rate))

        # Policy distribution limits (continuous tanh-squashed Gaussian)
        self.mean_clip = 1.5
        self.log_std_min = -20.0
        self.log_std_max = 2.0

        # Violation compression (scale_g in the appendix)
        self.v_scale_ema = 1.0

        # HV normalization state
        self.hv_obj_min: Optional[np.ndarray] = None
        self.hv_obj_max: Optional[np.ndarray] = None

        # Feasible PF archive in minimization-space objectives (only stores objective vectors)
        self._archive_objs: List[np.ndarray] = []

        # Step-consistent Tchebycheff weight bank
        self._weight_bank: Optional[np.ndarray] = None
        self._current_step_w: Optional[np.ndarray] = None
        self._current_step_id: int = -1

        # EMA used to adaptively mix sparse ΔHV and dense objective utility in s_raw
        self._ema_frac_hv_pos = 0.1

        # Cached feasible anchors for injection (per context / global)
        self._anchor_by_state_id: Dict[str, Trajectory] = {}
        self._global_anchor: Optional[Trajectory] = None

    # -------------------------------------------------------------------------
    # Policy distribution helpers
    # -------------------------------------------------------------------------

    def _get_mean_logstd(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.policy(state)
        if not (isinstance(out, (tuple, list)) and len(out) >= 2 and out[1] is not None):
            raise RuntimeError("Policy must return (mean, log_std) for a tanh-squashed Gaussian policy.")

        mean, log_std = out[0], out[1]
        if self.mean_clip > 0:
            mean = torch.clamp(mean, -self.mean_clip, self.mean_clip)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def _tanh_gaussian_log_prob(self, mean: torch.Tensor, log_std: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        action = torch.clamp(action, -1.0 + eps, 1.0 - eps)
        u = 0.5 * (torch.log1p(action) - torch.log1p(-action))  # atanh
        std = torch.exp(log_std)

        logp_u = -0.5 * (((u - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        logp_u = logp_u.sum(dim=-1)
        log_det = torch.log(1.0 - action * action + eps).sum(dim=-1)
        return logp_u - log_det

    def batch_sample_actions_policy(self, state: torch.Tensor, n_samples: int, noise_scale: float = 1.0):
        """
        Sample i.i.d. actions under the current policy for one context.

        This matches the paper's "sample a group from π_old" assumption (up to an std multiplier).
        """
        mean, log_std = self._get_mean_logstd(state)

        scale = max(1e-6, float(noise_scale))
        log_std_eff = (log_std + math.log(scale)).clamp(self.log_std_min, self.log_std_max)
        std = torch.exp(log_std_eff)

        mean = mean.expand(n_samples, -1)
        log_std_eff = log_std_eff.expand(n_samples, -1)
        std = std.expand(n_samples, -1)

        u = mean + std * torch.randn_like(mean)
        actions = torch.tanh(u)
        log_probs = self._tanh_gaussian_log_prob(mean, log_std_eff, actions)
        return actions, log_probs

    # -------------------------------------------------------------------------
    # Archive and normalization utilities
    # -------------------------------------------------------------------------

    def _update_v_scale(self, trajectories: List[Trajectory]):
        v_tol = float(self.config.violation_tol)
        vs = [float(getattr(t, "violation", 0.0)) for t in trajectories if float(getattr(t, "violation", 0.0)) > v_tol]
        if len(vs) == 0:
            return
        v_med = float(np.median(vs))
        b = float(self.config.v_scale_beta)
        self.v_scale_ema = b * self.v_scale_ema + (1.0 - b) * max(1e-6, v_med)

    def _v_tilde(self, v: float) -> float:
        v = min(float(v), float(self.config.v_clip))
        s = max(1e-6, float(self.v_scale_ema))
        return float(np.log1p(v / s))

    def _update_hv_normalizer(self, feas_objs: np.ndarray):
        if feas_objs is None or feas_objs.size == 0:
            return
        cur_min = feas_objs.min(axis=0)
        cur_max = feas_objs.max(axis=0)
        if self.hv_obj_min is None:
            self.hv_obj_min = cur_min.astype(np.float32)
            self.hv_obj_max = cur_max.astype(np.float32)
        else:
            b = float(self.config.hv_norm_beta)
            self.hv_obj_min = (b * self.hv_obj_min + (1.0 - b) * cur_min).astype(np.float32)
            self.hv_obj_max = (b * self.hv_obj_max + (1.0 - b) * cur_max).astype(np.float32)

    def _hv_transform(self, objs: np.ndarray) -> np.ndarray:
        if self.hv_obj_min is None or self.hv_obj_max is None:
            return np.asarray(objs, dtype=np.float32)
        eps = 1e-6
        denom = (self.hv_obj_max - self.hv_obj_min) + eps
        z = (np.asarray(objs, dtype=np.float32) - self.hv_obj_min) / denom
        return np.clip(z, 0.0, 1.0).astype(np.float32)

    def _hv_ref_normalized(self, m: int) -> np.ndarray:
        if self.config.hv_ref_point is None:
            return np.ones((m,), dtype=np.float32) * float(self.config.hv_ref_value)

        ref = np.asarray(self.config.hv_ref_point, dtype=np.float32)
        if ref.shape[0] != int(m):
            return np.ones((m,), dtype=np.float32) * float(self.config.hv_ref_value)
        if self.hv_obj_min is None or self.hv_obj_max is None:
            return np.ones((m,), dtype=np.float32) * float(self.config.hv_ref_value)

        eps = 1e-6
        denom = (self.hv_obj_max - self.hv_obj_min) + eps
        z = (ref - self.hv_obj_min) / denom
        return np.maximum(z, 0.0).astype(np.float32)

    def _archive_array(self) -> Optional[np.ndarray]:
        if len(self._archive_objs) == 0:
            return None
        return np.vstack(self._archive_objs).astype(np.float32)

    def _update_archive(self, trajectories: List[Trajectory]):
        v_tol = float(self.config.violation_tol)
        feas_list = [np.asarray(t.objectives, dtype=np.float32) for t in trajectories if float(getattr(t, "violation", 0.0)) <= v_tol and t.objectives is not None]
        if len(feas_list) == 0:
            return
        feas_arr = np.vstack(feas_list)
        all_arr = feas_arr if len(self._archive_objs) == 0 else np.vstack(self._archive_objs + [feas_arr[i] for i in range(feas_arr.shape[0])])
        nd = pareto_nondominated(all_arr)
        if nd.shape[0] > int(self.config.max_archive_size):
            # Keep a diverse subset by farthest-point sampling in z-scored space.
            z = (nd - nd.mean(axis=0, keepdims=True)) / (nd.std(axis=0, keepdims=True) + 1e-6)
            keep = [int(np.argmin(z.sum(axis=1)))]
            while len(keep) < int(self.config.max_archive_size):
                d2 = np.min([np.sum((z - z[k]) ** 2, axis=1) for k in keep], axis=0)
                nxt = int(np.argmax(d2))
                if nxt in keep:
                    break
                keep.append(nxt)
            nd = nd[np.array(keep, dtype=int)]
        self._archive_objs = [nd[i] for i in range(nd.shape[0])]

    def _lam_mix(self, step: int) -> Tuple[float, float]:
        lam_hv = float(np.clip(0.1 + 0.8 * self._ema_frac_hv_pos, 0.1, 0.9))
        lam_u = float(np.clip(1.0 - lam_hv, 0.1, 0.9))
        s = max(1e-8, lam_hv + lam_u)
        return lam_hv / s, lam_u / s

    # -------------------------------------------------------------------------
    # CoPro statistics (s, g, h)
    # -------------------------------------------------------------------------

    def _get_or_sample_w(self, m: int, step: int) -> np.ndarray:
        if self._current_step_id == step and self._current_step_w is not None and len(self._current_step_w) == m:
            return self._current_step_w
        if self._weight_bank is None or self._weight_bank.shape[1] != m:
            self._weight_bank = np.zeros((int(self.config.weight_bank_size), m), dtype=np.float32)
            for i in range(self._weight_bank.shape[0]):
                self._weight_bank[i] = np.random.dirichlet(np.ones(m)).astype(np.float32)
        idx = int(step) % int(self.config.weight_bank_size)
        w = self._weight_bank[idx].copy()
        self._current_step_id = int(step)
        self._current_step_w = w
        return w

    def _compute_objective_utility(self, trajectories: List[Trajectory], w: np.ndarray) -> np.ndarray:
        n = len(trajectories)
        u = np.zeros((n,), dtype=np.float32)
        valid = [i for i, t in enumerate(trajectories) if t.objectives is not None]
        if not valid:
            return u
        objs = np.array([trajectories[i].objectives for i in valid], dtype=np.float32)
        objs_n = self._hv_transform(objs)
        z = objs_n.min(axis=0)
        tche = np.max(w[None, :] * (objs_n - z[None, :]), axis=1)
        util = (-tche).astype(np.float32)
        for k, i in enumerate(valid):
            u[i] = util[k]
        return u

    def _compute_constraint_residual(self, trajectories: List[Trajectory]) -> np.ndarray:
        n = len(trajectories)
        g = np.zeros((n,), dtype=np.float32)
        eps_feas = float(self.config.feasibility_slack)
        v_tol = float(self.config.violation_tol)
        for i, t in enumerate(trajectories):
            v = float(getattr(t, "violation", 0.0))
            if v <= v_tol:
                g[i] = -eps_feas
            else:
                g[i] = self._v_tilde(v)
        return g

    def _compute_delta_hv_only(self, trajectories: List[Trajectory]) -> np.ndarray:
        n = len(trajectories)
        delta_hv = np.zeros((n,), dtype=np.float32)
        arch = self._archive_array()

        feas_idx = []
        feas_objs = []
        v_tol = float(self.config.violation_tol)
        for i, t in enumerate(trajectories):
            if float(getattr(t, "violation", 0.0)) <= v_tol and t.objectives is not None:
                feas_idx.append(i)
                feas_objs.append(np.asarray(t.objectives, dtype=np.float32))

        if len(feas_objs) == 0:
            return delta_hv

        cand = np.vstack(feas_objs).astype(np.float32)
        m = cand.shape[1]
        cand_norm = self._hv_transform(cand)
        arch_norm = None if arch is None or arch.size == 0 else self._hv_transform(arch)
        ref_norm = self._hv_ref_normalized(m)
        gains = hv_improvement_per_point_mc_shared(
            candidates=cand_norm,
            archive=arch_norm,
            ref=ref_norm,
            base_mc_samples=int(self.config.hv_mc_samples),
            seed=0,
        )
        for k, i in enumerate(feas_idx):
            delta_hv[i] = float(gains[k])
        return delta_hv

    def _copro_build_sgh_from_group(self, group: List[Trajectory], step: int):
        g = self._compute_constraint_residual(group).astype(np.float32)
        delta_hv = self._compute_delta_hv_only(group).astype(np.float32)

        valid_objs = [t.objectives for t in group if t.objectives is not None]
        m = len(valid_objs[0]) if len(valid_objs) > 0 else int(self.objective_dim)
        w = self._get_or_sample_w(m, step)
        u_obj = self._compute_objective_utility(group, w=w).astype(np.float32)

        lam_hv, lam_u = self._lam_mix(step)
        s_raw = (float(lam_hv) * delta_hv + float(lam_u) * u_obj).astype(np.float32)

        s = tanh_normalize(s_raw, temp=float(self.config.s_temp)).astype(np.float32)

        med = float(np.median(s))
        gap = np.abs(s - med).astype(np.float32)
        h = (float(self.config.h_max) * (1.0 - np.exp(-gap / (float(self.config.h_temp) + 1e-8)))).astype(np.float32)

        # Logging-only fields.
        for i, t in enumerate(group):
            t.score = float(s_raw[i])

        return s, g, h, s_raw, delta_hv

    # -------------------------------------------------------------------------
    # E-step / M-step
    # -------------------------------------------------------------------------

    def _copro_e_step_solve_q(self, s: np.ndarray, g: np.ndarray, h: np.ndarray, step: int):
        G = int(s.shape[0])
        assert g.shape[0] == G and h.shape[0] == G

        tau_kl = float(self.config.tau_kl)
        rho = float(self.config.rho)
        u = np.full((G,), 1.0 / max(1, G), dtype=np.float32)

        tau_c = float(rho * float(np.max(h)))

        # Relaxed feasibility threshold (only needed if all samples are infeasible and no anchor was injected).
        if np.all(g > 0):
            min_g = float(np.min(g))
            if len(self._archive_objs) == 0:
                delta0 = float(self.config.delta0)
                deltaT = float(self.config.deltaT)
                if np.isfinite(delta0) and delta0 > 0.0:
                    delta_sched = delta0 if deltaT <= 0.0 else delta0 * float(np.exp(-float(step) / deltaT))
                    delta_t = max(delta_sched, min_g)
                else:
                    delta_t = float("inf")
            else:
                delta_t = min_g
        else:
            delta_t = 0.0

        kappa = 0.0
        mu = 0.0
        lr = float(self.config.dual_lr)
        iters = int(self.config.dual_iters)
        tol = float(self.config.dual_tol)

        Eg = 0.0
        Eh = 0.0
        relax_inf = bool(np.isinf(delta_t) or delta_t > 1e20)

        for _ in range(iters):
            logits = (s - kappa * g + mu * h) / max(1e-6, tau_kl)
            logits = logits - float(np.max(logits))
            q_unnorm = u * np.exp(logits).astype(np.float32)
            q = q_unnorm / float(np.sum(q_unnorm) + 1e-12)

            Eg = float(np.sum(q * g))
            Eh = float(np.sum(q * h))

            if not relax_inf:
                kappa = max(0.0, kappa + lr * (Eg - delta_t))  # enforce Eg <= delta_t
            mu = max(0.0, mu - lr * (Eh - tau_c))  # enforce Eh >= tau_c

            if relax_inf:
                if (Eh + 1e-6) >= tau_c:
                    break
            elif abs(Eg - delta_t) < tol and (Eh + 1e-6) >= tau_c:
                break

        info = {"tau_c": tau_c, "delta_t": delta_t, "kappa_e": kappa, "mu_e": mu, "Eg": Eg, "Eh": Eh}
        return q.astype(np.float32), info

    def _update_policy_weighted_mle(self, states_np, actions_np, weights_np):
        states = torch.as_tensor(np.asarray(states_np, dtype=np.float32), device=self.device)
        actions = torch.as_tensor(np.asarray(actions_np, dtype=np.float32), device=self.device)
        weights = torch.as_tensor(np.asarray(weights_np, dtype=np.float32), device=self.device)
        weights = weights / torch.clamp(weights.sum(), min=1e-12)

        beta = float(self.config.beta)
        ref_mean = None
        ref_log_std = None
        if beta > 0.0:
            ref_policy = copy.deepcopy(self.policy).to(self.device)
            ref_policy.eval()
            with torch.no_grad():
                ref_mean, ref_log_std = self._get_mean_logstd(states)

        total_loss = 0.0
        total_ent = 0.0
        num_updates = 0

        for _ in range(int(self.config.ppo_epochs)):
            self.policy_optimizer.zero_grad()

            mean, log_std = self._get_mean_logstd(states)
            new_logp = self._tanh_gaussian_log_prob(mean, log_std, actions)
            loss = -(weights * new_logp).sum()

            if beta > 0.0 and ref_mean is not None and ref_log_std is not None:
                var_new = torch.exp(2.0 * log_std)
                var_ref = torch.exp(2.0 * ref_log_std)
                kl_per_dim = (ref_log_std - log_std) + (var_new + (mean - ref_mean) ** 2) / (2.0 * var_ref) - 0.5
                kl = kl_per_dim.sum(dim=-1).mean()
                loss = loss + beta * kl

            # Entropy regularization (optional)
            with torch.no_grad():
                std = torch.exp(log_std)
                ent = (log_std + 0.5 * math.log(2.0 * math.pi * math.e)).sum(dim=-1).mean()
                _ = std  # silence lint in minimal environments
            loss = loss - float(self.config.entropy_coef) * ent

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.policy.parameters()), float(self.config.max_grad_norm))
            self.policy_optimizer.step()

            num_updates += 1
            total_loss += float(loss.item())
            total_ent += float(ent.item())

        n = max(1, num_updates)
        return {"loss": total_loss / n, "entropy": total_ent / n, "num_epochs": n}

    # -------------------------------------------------------------------------
    # Public training entry
    # -------------------------------------------------------------------------

    def train_step(self, trajectories: List[Trajectory], step: int, verbose: bool = True) -> Dict[str, float]:
        n = len(trajectories)

        # Update violation scale and HV normalizer.
        self._update_v_scale(trajectories)
        v_tol = float(self.config.violation_tol)
        feas_objs = [np.asarray(t.objectives, dtype=np.float32) for t in trajectories if float(getattr(t, "violation", 0.0)) <= v_tol and t.objectives is not None]
        if len(feas_objs) > 0:
            self._update_hv_normalizer(np.vstack(feas_objs))

        # Group by context.
        groups = defaultdict(list)
        for t in trajectories:
            sid = getattr(t, "state_id", None) or "NO_STATE_ID"
            groups[sid].append(t)
            if float(getattr(t, "violation", 0.0)) <= v_tol:
                self._anchor_by_state_id[sid] = copy.deepcopy(t)
                self._global_anchor = copy.deepcopy(t)

        all_states, all_actions, all_weights = [], [], []
        group_infos = []
        all_delta_hv = []
        all_s_raw = []
        all_g = []

        for sid, group in groups.items():
            group_eff = group
            injected_anchor = False
            if all(float(getattr(t, "violation", 0.0)) > v_tol for t in group):
                anchor = self._anchor_by_state_id.get(sid) or self._global_anchor
                if anchor is not None:
                    group_eff = group + [copy.deepcopy(anchor)]
                    injected_anchor = True

            s, g, h, s_raw, delta_hv = self._copro_build_sgh_from_group(group_eff, step)
            q, info = self._copro_e_step_solve_q(s, g, h, step)
            group_infos.append(info)

            for i, t in enumerate(group_eff):
                t.advantage = float(q[i])  # store q for logging
                if injected_anchor and i == (len(group_eff) - 1):
                    with torch.no_grad():
                        st = torch.as_tensor(np.asarray(t.state, dtype=np.float32), device=self.device).unsqueeze(0)
                        at = torch.as_tensor(np.asarray(t.action, dtype=np.float32), device=self.device).unsqueeze(0)
                        mean_t, log_std_t = self._get_mean_logstd(st)
                        t.old_log_prob = float(self._tanh_gaussian_log_prob(mean_t, log_std_t, at).item())

                all_states.append(np.asarray(t.state, dtype=np.float32))
                all_actions.append(np.asarray(t.action, dtype=np.float32))
                all_weights.append(float(q[i]))

            all_delta_hv.append(delta_hv)
            all_s_raw.append(s_raw)
            all_g.append(g)

        mle_metrics = self._update_policy_weighted_mle(all_states, all_actions, all_weights)
        self._update_archive(trajectories)

        delta_hv_all = np.concatenate(all_delta_hv) if len(all_delta_hv) else np.zeros((0,), dtype=np.float32)
        s_raw_all = np.concatenate(all_s_raw) if len(all_s_raw) else np.zeros((0,), dtype=np.float32)
        g_all = np.concatenate(all_g) if len(all_g) else np.zeros((0,), dtype=np.float32)

        mean_delta_hv = float(np.mean(delta_hv_all)) if delta_hv_all.size > 0 else 0.0
        mean_score = float(np.mean(s_raw_all)) if s_raw_all.size > 0 else 0.0
        mean_g = float(np.mean(g_all)) if g_all.size > 0 else 0.0
        feas_ratio = float(np.mean([float(getattr(t, "violation", 0.0)) <= v_tol for t in trajectories])) if n > 0 else 0.0
        frac_hv_positive = float(np.mean(delta_hv_all > 0)) if delta_hv_all.size > 0 else 0.0

        self._ema_frac_hv_pos = 0.9 * self._ema_frac_hv_pos + 0.1 * frac_hv_positive
        lam_hv, lam_u = self._lam_mix(step)

        if verbose:
            mean_tau_c = float(np.mean([x["tau_c"] for x in group_infos])) if group_infos else 0.0
            mean_Eg = float(np.mean([x["Eg"] for x in group_infos])) if group_infos else 0.0
            mean_Eh = float(np.mean([x["Eh"] for x in group_infos])) if group_infos else 0.0
            print(
                f"[CoPro] step={int(step)} archive={len(self._archive_objs)} "
                f"lambda_hv={lam_hv:.2f} lambda_u={lam_u:.2f} "
                f"delta_hv={mean_delta_hv:.3e} score={mean_score:.4f} "
                f"feasible={feas_ratio:.2%} frac(delta_hv>0)={frac_hv_positive:.2%} "
                f"Eg={mean_Eg:.4f} Eh={mean_Eh:.4f} tau_c={mean_tau_c:.4f}"
            )

        return {
            "step": int(step),
            "archive_size": int(len(self._archive_objs)),
            "lam_hv": float(lam_hv),
            "lam_u": float(lam_u),
            "mean_delta_hv": float(mean_delta_hv),
            "mean_score": float(mean_score),
            "mean_g": float(mean_g),
            "feas_ratio": float(feas_ratio),
            "frac_hv_positive": float(frac_hv_positive),
            **mle_metrics,
        }

