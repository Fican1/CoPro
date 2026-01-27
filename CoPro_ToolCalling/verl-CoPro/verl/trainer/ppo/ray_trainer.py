# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import os
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Type, Dict

import numpy as np
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayResourcePool, RayWorkerGroup, RayClassWithInitArgs
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.utils.model import compute_position_id_with_mask
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance

WorkerType = Type[Worker]


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """
    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    Mapping
    """
    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1 that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes,
                                            use_gpu=True,
                                            max_colocate_count=1,
                                            name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]


import torch
from verl.utils.torch_functional import masked_mean, masked_whiten



def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty='kl'):
    responses = data.batch['responses']
    response_length = responses.size(1)
    token_level_scores = data.batch['token_level_scores']
    batch_size = data.batch.batch_size[0]
    attention_mask = data.batch['attention_mask']
    response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    if 'ref_log_prob' in data.batch.keys():
        kld = core_algos.kl_penalty(data.batch['old_log_probs'], data.batch['ref_log_prob'],
                                    kl_penalty=kl_penalty)  # (batch_size, response_length)
        kld = kld * response_mask
        beta = kl_ctrl.value
    else:
        beta = 0
        kld = torch.zeros_like(response_mask, dtype=torch.float32)

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch['token_level_rewards'] = token_level_rewards

    metrics = {'critic/kl': current_kl, 'critic/kl_coeff': beta}

    return data, metrics


def compute_advantage(data: DataProto, reward_dict, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1):
    # Expose the selected estimator to worker-side logic (e.g., actor loss selection).
    if getattr(data, "meta_info", None) is None:
        data.meta_info = {}
    data.meta_info["adv_estimator"] = adv_estimator
    data.meta_info["group_size"] = num_repeat

    if adv_estimator != "copro":
        raise NotImplementedError("This open-source release keeps only CoPro. Set `algorithm.adv_estimator=copro`.")

    # CoPro: correctness + format -> PF-progress
    # length -> feasibility residual g(x), soft constraint
    if True:
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        
        correctness_scores = data.batch['token_level_scores_correctness']
        format_scores = data.batch['token_level_scores_format']
        length_scores = data.batch['token_level_scores_length']

        # Paper-aligned CoPro E-step: compute nonnegative weights q* per prompt-group via KL-regularized
        # moment-constrained projection, then store q* for the actor to consume as a projection loss.
        def _is_dominated(p, q):
            return (q[0] >= p[0] and q[1] >= p[1]) and (q[0] > p[0] or q[1] > p[1])

        def _pareto_nondominated(points):
            if not points:
                return []
            uniq = list({(float(a), float(b)) for (a, b) in points})
            nondom = []
            for p in uniq:
                if any(_is_dominated(p, q) for q in uniq if q != p):
                    continue
                nondom.append(p)
            return nondom

        def _hv_2d(points, ref=(0.0, 0.0)):
            pts = [(max(ref[0], min(1.0, float(x))), max(ref[1], min(1.0, float(y)))) for (x, y) in points]
            pts = _pareto_nondominated(pts)
            if not pts:
                return 0.0
            pts.sort(key=lambda t: t[0])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            suffix_max_y = [0.0] * len(ys)
            m = 0.0
            for i in range(len(ys) - 1, -1, -1):
                m = max(m, ys[i])
                suffix_max_y[i] = m
            hv = 0.0
            prev_x = ref[0]
            for x, y in zip(xs, suffix_max_y):
                hv += max(0.0, x - prev_x) * y
                prev_x = x
            return float(hv)

        def _tanh_normalize(x, eps=1e-6, temp=1.0):
            x = torch.as_tensor(x, dtype=torch.float32)
            mean = torch.mean(x)
            std = torch.std(x, unbiased=False)
            z = (x - mean) / (std + eps)
            return torch.tanh(z / temp)

        def _stable_softmax(logits):
            logits = logits - torch.max(logits)
            return torch.softmax(logits, dim=0)

        def _copro_solve_q(s, g, h, tau_kl, tau_c, g_target, kappa0=0.0, mu0=0.0,
                           max_iter=25, tol=1e-5, damping=1e-3):
            s = s.to(dtype=torch.float64)
            g = g.to(dtype=torch.float64)
            h = h.to(dtype=torch.float64)
            tau_kl = float(tau_kl)
            tau_c = float(tau_c)
            g_target = float(g_target)

            kappa = torch.tensor(float(kappa0), dtype=torch.float64, device=s.device).clamp_min(0.0)
            mu = torch.tensor(float(mu0), dtype=torch.float64, device=s.device).clamp_min(0.0)

            def dual_obj(k, m):
                logits = (s - k * g + m * h) / tau_kl
                return tau_kl * torch.logsumexp(logits, dim=0) - m * tau_c + k * g_target

            prev_obj = dual_obj(kappa, mu)
            for _ in range(max_iter):
                logits = (s - kappa * g + mu * h) / tau_kl
                q = _stable_softmax(logits)

                Eg = torch.sum(q * g)
                Eh = torch.sum(q * h)

                grad_k = -(Eg - g_target)
                grad_m = (Eh - tau_c)
                if max(abs(grad_k.item()), abs(grad_m.item())) < tol:
                    break

                g_center = g - Eg
                h_center = h - Eh
                var_g = torch.sum(q * g_center * g_center)
                var_h = torch.sum(q * h_center * h_center)
                cov_gh = torch.sum(q * g_center * h_center)

                Hkk = (var_g / tau_kl) + damping
                Hmm = (var_h / tau_kl) + damping
                Hkm = -(cov_gh / tau_kl)
                det = Hkk * Hmm - Hkm * Hkm

                if det.abs().item() < 1e-12:
                    step = 0.1
                    kappa = torch.clamp(kappa - step * grad_k, min=0.0)
                    mu = torch.clamp(mu - step * grad_m, min=0.0)
                    prev_obj = dual_obj(kappa, mu)
                    continue

                delta_k = (Hmm * grad_k - Hkm * grad_m) / det
                delta_m = (-Hkm * grad_k + Hkk * grad_m) / det

                step = 1.0
                for _ls in range(10):
                    k_new = torch.clamp(kappa - step * delta_k, min=0.0)
                    m_new = torch.clamp(mu - step * delta_m, min=0.0)
                    obj = dual_obj(k_new, m_new)
                    if obj <= prev_obj + 1e-12:
                        kappa, mu, prev_obj = k_new, m_new, obj
                        break
                    step *= 0.5
                else:
                    step = 0.05
                    kappa = torch.clamp(kappa - step * grad_k, min=0.0)
                    mu = torch.clamp(mu - step * grad_m, min=0.0)
                    prev_obj = dual_obj(kappa, mu)

            logits = (s - kappa * g + mu * h) / tau_kl
            q = _stable_softmax(logits).to(dtype=torch.float32)
            return q, float(kappa.item()), float(mu.item())

        eps_feas = float(os.getenv("COPRO_EPS_FEAS", "0.1"))
        g_scale = float(os.getenv("COPRO_G_SCALE", "1.0"))
        tau_kl = float(os.getenv("COPRO_TAU_KL", "1.0"))
        rho = float(os.getenv("COPRO_RHO", "0.5"))
        h_max = float(os.getenv("COPRO_H_MAX", "1.0"))
        h_temp = float(os.getenv("COPRO_H_TEMP", "0.25"))
        lambda_hv = float(os.getenv("COPRO_LAMBDA_HV", "1.0"))
        lambda_u = float(os.getenv("COPRO_LAMBDA_U", "0.25"))
        lambda_obj = float(os.getenv("COPRO_LAMBDA_OBJ", "1.0"))
        w_format = float(os.getenv("COPRO_W_FORMAT", "1.0"))
        w_corr = float(os.getenv("COPRO_W_CORR", "1.0"))
        group_size = float(max(1, int(num_repeat)))
        format_as_constraint = os.getenv("COPRO_FORMAT_AS_CONSTRAINT", "1") == "1"
        fmt_violation_scale = float(os.getenv("COPRO_FMT_VIOLATION_SCALE", "1.0"))
        enable_anchor_injection = os.getenv("COPRO_ANCHOR_INJECTION", "1") == "1"

        bsz = responses.shape[0]
        device = responses.device
        copro_q_scalar = torch.zeros((bsz,), dtype=torch.float32, device=device)
        copro_anchor_mass = torch.zeros((bsz,), dtype=torch.float32, device=device)
        copro_ess = torch.zeros((bsz,), dtype=torch.float32, device=device)
        copro_entropy = torch.zeros((bsz,), dtype=torch.float32, device=device)

        uid2idx = {}
        for i, uid in enumerate(index):
            uid2idx.setdefault(uid, []).append(i)

        for uid, idxs in uid2idx.items():
            state = reward_dict.get(uid)
            if not isinstance(state, dict):
                state = {}
            archive = state.get("pf_archive", [])  # feasible PF archive in (format, correctness) space
            kappa0 = state.get("kappa", 0.0)
            mu0 = state.get("mu", 0.0)
            anchor = state.get("anchor", None)  # stored feasible anchor response for this prompt

            fmt = []
            corr = []
            len_score = []
            for i in idxs:
                fmt.append(torch.sum(format_scores[i] * response_mask[i]).item())
                corr.append(torch.sum(correctness_scores[i] * response_mask[i]).item())
                len_score.append(torch.sum(length_scores[i] * response_mask[i]).item())

            fmt01 = [float(max(0.0, min(1.0, x))) for x in fmt]
            corr01 = [float(max(0.0, min(1.0, (x + 3.0) / 6.0))) for x in corr]

            # Length as feasibility:
            # - If the reward function returns a residual (<=0), use violation=max(0, -residual).
            # - If it returns a raw positive violation (>1), use violation=max(0, violation).
            if max(len_score) > 1.0:
                len_violations = [max(0.0, float(x)) for x in len_score]
            else:
                len_violations = [max(0.0, -float(x)) for x in len_score]

            fmt_violations = [(1.0 - f) * fmt_violation_scale for f in fmt01] if format_as_constraint else [0.0] * len(fmt01)
            violations = [lv + fv for lv, fv in zip(len_violations, fmt_violations)]
            feasible_flags = [v <= 0.0 for v in violations]

            # Anchor injection: if the current group contains no feasible anchors, replace one sample with a cached feasible anchor.
            injected = False
            if enable_anchor_injection and (not any(feasible_flags)) and isinstance(anchor, dict) and "response_ids" in anchor:
                # Choose a slot to replace: pick the one with worst correctness (tie-break by format).
                replace_local = int(min(range(len(idxs)), key=lambda t: (corr01[t], fmt01[t])))
                replace_global = idxs[replace_local]

                # Replace response tokens in-place to make the injected anchor participate in the M-step update.
                pad_token_id = int(data.meta_info.get("pad_token_id", 0))
                anchor_resp = torch.as_tensor(anchor["response_ids"], dtype=responses.dtype, device=device).view(-1)
                if anchor_resp.numel() < response_length:
                    pad = torch.full((response_length - anchor_resp.numel(),), pad_token_id, dtype=responses.dtype, device=device)
                    anchor_resp = torch.cat([anchor_resp, pad], dim=0)
                elif anchor_resp.numel() > response_length:
                    anchor_resp = anchor_resp[:response_length]
                anchor_resp_valid_len = int(anchor.get("response_valid_len", int(response_mask[replace_global].sum().item())))
                anchor_resp_valid_len = max(0, min(anchor_resp_valid_len, response_length))

                # Update batch tensors for this sample (responses, input_ids tail, attention mask tail, position ids).
                data.batch["responses"][replace_global] = anchor_resp
                data.batch["input_ids"][replace_global, -response_length:] = anchor_resp
                attn = data.batch["attention_mask"][replace_global].clone()
                attn[-response_length:] = 0
                if anchor_resp_valid_len > 0:
                    attn[-response_length:][:anchor_resp_valid_len] = 1
                data.batch["attention_mask"][replace_global] = attn
                data.batch["position_ids"][replace_global] = compute_position_id_with_mask(attn.unsqueeze(0))[0]
                response_mask[replace_global] = attn[-response_length:]

                # Override local scalar stats for the replaced slot.
                fmt01[replace_local] = float(anchor.get("fmt01", 1.0))
                corr01[replace_local] = float(anchor.get("corr01", 0.0))
                len_violations[replace_local] = float(anchor.get("len_violation", 0.0))
                fmt_violations[replace_local] = 0.0 if format_as_constraint else 0.0
                violations[replace_local] = 0.0
                feasible_flags[replace_local] = True
                injected = True

            g_list = []
            for v in violations:
                if v <= 0.0:
                    g_list.append(-eps_feas)
                else:
                    g_list.append(float(np.log1p(v / max(g_scale, 1e-12))))
            g = torch.tensor(g_list, dtype=torch.float32, device=device)

            hv_before = _hv_2d(archive) if archive else 0.0
            delta_hv = []
            for i in range(len(idxs)):
                if feasible_flags[i]:
                    hv_after = _hv_2d(archive + [(fmt01[i], corr01[i])])
                    delta_hv.append(hv_after - hv_before)
                else:
                    delta_hv.append(0.0)

            dom_margin = []
            for i in range(len(idxs)):
                di = 0
                dj = 0
                for j in range(len(idxs)):
                    if i == j:
                        continue
                    p = (fmt01[i], corr01[i])
                    q2 = (fmt01[j], corr01[j])
                    if _is_dominated(q2, p):
                        di += 1
                    if _is_dominated(p, q2):
                        dj += 1
                denom = max(1, len(idxs) - 1)
                dom_margin.append((di - dj) / denom)

            # Dense objective surrogate (task-aligned, non-linear): distance to (1,1) in (format, correctness) space.
            # This encourages jointly good format+correctness without a brittle linear scalarization.
            denom = float(np.sqrt(w_format * w_format + w_corr * w_corr))
            if denom <= 0:
                denom = 1.0
            u_obj = []
            for f, c in zip(fmt01, corr01):
                dx = w_format * (1.0 - f)
                dy = w_corr * (1.0 - c)
                dist = float(np.sqrt(dx * dx + dy * dy)) / denom
                u_obj.append(float(max(0.0, min(1.0, 1.0 - dist))))

            s_raw = torch.tensor(
                [lambda_hv * dh + lambda_u * dm + lambda_obj * u for dh, dm, u in zip(delta_hv, dom_margin, u_obj)],
                dtype=torch.float32,
                device=device,
            )
            s = _tanh_normalize(s_raw)

            med = torch.median(s).item()
            h = torch.tensor([h_max * (1.0 - np.exp(-abs(float(si) - med) / max(h_temp, 1e-12))) for si in s],
                             dtype=torch.float32, device=device)
            h_max_val = float(torch.max(h).item())
            tau_c = rho * h_max_val if h_max_val > 0.0 else 0.0

            g_target = 0.0 if any(feasible_flags) else float(torch.min(g).item())
            q, kappa, mu = _copro_solve_q(s=s, g=g, h=h, tau_kl=tau_kl, tau_c=tau_c, g_target=g_target,
                                          kappa0=kappa0, mu0=mu0)
            kappa0, mu0 = kappa, mu

            feasible_mask = (g <= 0.0).to(dtype=torch.float32)
            anchor_mass = float(torch.sum(q * feasible_mask).item())
            ess = float(1.0 / torch.sum(q * q).clamp_min(1e-12).item())
            ent = float(-(q * torch.log(q.clamp_min(1e-12))).sum().item())

            for local_i, global_i in enumerate(idxs):
                # Scale by group size so that the DP-averaged loss matches per-prompt averaging:
                # mean_over_samples((G*q_i) * logp_i) == mean_over_prompts(sum_i q_i logp_i).
                copro_q_scalar[global_i] = q[local_i] * group_size
                copro_anchor_mass[global_i] = anchor_mass
                copro_ess[global_i] = ess
                copro_entropy[global_i] = ent

            for i in range(len(idxs)):
                if feasible_flags[i]:
                    archive.append((fmt01[i], corr01[i]))
            archive = _pareto_nondominated(archive)

            # Update cached feasible anchor for future injection.
            if any(feasible_flags):
                # choose best feasible by u_obj, tie-break by correctness
                best_local = max([i for i, ok in enumerate(feasible_flags) if ok], key=lambda t: (u_obj[t], corr01[t]))
                best_global = idxs[best_local]
                best_resp = data.batch["responses"][best_global].detach().to("cpu").tolist()
                best_valid_len = int(data.batch["attention_mask"][best_global, -response_length:].sum().item())
                state["anchor"] = {
                    "response_ids": best_resp,
                    "response_valid_len": best_valid_len,
                    "fmt01": float(fmt01[best_local]),
                    "corr01": float(corr01[best_local]),
                    "len_violation": float(len_violations[best_local]),
                }

            state["pf_archive"] = archive
            state["kappa"] = kappa0
            state["mu"] = mu0
            reward_dict[uid] = state

        data.batch["copro_q"] = copro_q_scalar
        data.batch["copro_anchor_mass"] = copro_anchor_mass
        data.batch["copro_ess"] = copro_ess
        data.batch["copro_entropy"] = copro_entropy
        data.batch["advantages"] = copro_q_scalar.unsqueeze(1).expand_as(responses) * response_mask
        data.batch["returns"] = data.batch["advantages"]
    return data



def reduce_metrics(metrics: dict):
    for key, val in metrics.items():
        metrics[key] = np.mean(val)
    return metrics


def _compute_response_info(batch):
    response_length = batch.batch['responses'].shape[-1]

    prompt_mask = batch.batch['attention_mask'][:, :-response_length]
    response_mask = batch.batch['attention_mask'][:, -response_length:]

    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
    )


def compute_data_metrics(batch, use_critic=True):
    # TODO: add response length
    sequence_score = batch.batch['token_level_scores'].sum(-1)
    sequence_reward = batch.batch['token_level_rewards'].sum(-1)
    
    sequence_score_format = batch.batch['token_level_scores_format'].sum(-1)
    sequence_score_correctness = batch.batch['token_level_scores_correctness'].sum(-1)
    sequence_score_length = batch.batch['token_level_scores_length'].sum(-1)

    advantages = batch.batch['advantages']
    returns = batch.batch['returns']

    max_response_length = batch.batch['responses'].shape[-1]

    prompt_mask = batch.batch['attention_mask'][:, :-max_response_length].bool()
    response_mask = batch.batch['attention_mask'][:, -max_response_length:].bool()

    max_prompt_length = prompt_mask.size(-1)

    response_info = _compute_response_info(batch)
    prompt_length = response_info['prompt_length']
    response_length = response_info['response_length']

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    if use_critic:
        values = batch.batch['values']
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)

    metrics = {
        # score
        'critic/score/mean':
            torch.mean(sequence_score).detach().item(),
        'critic/score/max':
            torch.max(sequence_score).detach().item(),
        'critic/score/min':
            torch.min(sequence_score).detach().item(),
        # format score
        'critic/format_score/mean':
            torch.mean(sequence_score_format).detach().item(),
        'critic/format_score/max':
            torch.max(sequence_score_format).detach().item(),
        'critic/format_score/min':
            torch.min(sequence_score_format).detach().item(),
        # correctness score
        'critic/correctness_score/mean':
            torch.mean(sequence_score_correctness).detach().item(),
        'critic/correctness_score/max':
            torch.max(sequence_score_correctness).detach().item(),
        'critic/correctness_score/min':
            torch.min(sequence_score_correctness).detach().item(),
        # length score
        'critic/length_score/mean':
            torch.mean(sequence_score_length).detach().item(),
        'critic/length_score/max':
            torch.max(sequence_score_length).detach().item(),
        'critic/length_score/min':
            torch.min(sequence_score_length).detach().item(),
        # reward
        'critic/rewards/mean':
            torch.mean(sequence_reward).detach().item(),
        'critic/rewards/max':
            torch.max(sequence_reward).detach().item(),
        'critic/rewards/min':
            torch.min(sequence_reward).detach().item(),
        # adv
        'critic/advantages/mean':
            torch.mean(valid_adv).detach().item(),
        'critic/advantages/var':
            torch.var(valid_adv).detach().item(),
        'critic/advantages/max':
            torch.max(valid_adv).detach().item(),
        'critic/advantages/min':
            torch.min(valid_adv).detach().item(),
        # returns
        'critic/returns/mean':
            torch.mean(valid_returns).detach().item(),
        'critic/returns/max':
            torch.max(valid_returns).detach().item(),
        'critic/returns/min':
            torch.min(valid_returns).detach().item(),
        **({
            # values
            'critic/values/mean': torch.mean(valid_values).detach().item(),
            'critic/values/max': torch.max(valid_values).detach().item(),
            'critic/values/min': torch.min(valid_values).detach().item(),
            # vf explained var
            'critic/vf_explained_var': (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
        } if use_critic else {}),

        # response length
        'response_length/mean':
            torch.mean(response_length).detach().item(),
        'response_length/max':
            torch.max(response_length).detach().item(),
        'response_length/min':
            torch.min(response_length).detach().item(),
        'response_length/clip_ratio':
            torch.mean(torch.eq(response_length, max_response_length).float()).detach().item(),
        # prompt length
        'prompt_length/mean':
            torch.mean(prompt_length).detach().item(),
        'prompt_length/max':
            torch.max(prompt_length).detach().item(),
        'prompt_length/min':
            torch.min(prompt_length).detach().item(),
        'prompt_length/clip_ratio':
            torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }

    # CoPro diagnostics (available when adv_estimator == 'copro').
    if 'copro_anchor_mass' in batch.batch:
        metrics.update({
            'copro/anchor_mass/mean': torch.mean(batch.batch['copro_anchor_mass']).detach().item(),
            'copro/ess/mean': torch.mean(batch.batch['copro_ess']).detach().item(),
            'copro/entropy/mean': torch.mean(batch.batch['copro_entropy']).detach().item(),
        })
    return metrics


def compute_timing_metrics(batch, timing_raw):
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info['prompt_length']).item()
    num_response_tokens = torch.sum(response_info['response_length']).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        'gen': num_response_tokens,
        **{
            name: num_overall_tokens for name in ['ref', 'values', 'adv', 'update_critic', 'update_actor']
        },
    }

    return {
        **{
            f'timing_s/{name}': value for name, value in timing_raw.items()
        },
        **{
            f'timing_per_token_ms/{name}': timing_raw[name] * 1000 / num_tokens_of_section[name] for name in set(num_tokens_of_section.keys(
            )) & set(timing_raw.keys())
        },
    }


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timer.last


class RayPPOTrainer(object):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(self,
                 config,
                 tokenizer,
                 role_worker_mapping: dict[Role, WorkerType],
                 resource_pool_manager: ResourcePoolManager,
                 ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
                 reward_fn=None,
                 val_reward_fn=None):

        # assert torch.cuda.is_available(), 'cuda must be available on driver'

        self.tokenizer = tokenizer
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, 'Currently, only support hybrid engine'

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f'{role_worker_mapping.keys()=}'

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls

        # define KL control
        if self.use_reference_policy:
            if config.algorithm.kl_ctrl.type == 'fixed':
                self.kl_ctrl = core_algos.FixedKLController(kl_coef=config.algorithm.kl_ctrl.kl_coef)
            elif config.algorithm.kl_ctrl.type == 'adaptive':
                assert config.algorithm.kl_ctrl.horizon > 0, f'horizon must be larger than 0. Got {config.critic.kl_ctrl.horizon}'
                self.kl_ctrl = core_algos.AdaptiveKLController(init_kl_coef=config.algorithm.kl_ctrl.kl_coef,
                                                               target_kl=config.algorithm.kl_ctrl.target_kl,
                                                               horizon=config.algorithm.kl_ctrl.horizon)
            else:
                raise NotImplementedError
        else:
            self.kl_ctrl = core_algos.FixedKLController(kl_coef=0.)

        self._create_dataloader()

        self.reward_dict={}
    def _create_dataloader(self):
        from torch.utils.data import DataLoader
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
        self.train_dataset = RLHFDataset(parquet_files=self.config.data.train_files,
                                         tokenizer=self.tokenizer,
                                         prompt_key=self.config.data.prompt_key,
                                         max_prompt_length=self.config.data.max_prompt_length,
                                         # use_chat_template=self.config.data.use_chat_template,
                                         filter_prompts=True,
                                         return_raw_chat=self.config.data.get('return_raw_chat', False),
                                         truncation='left')
        self.train_dataloader = DataLoader(dataset=self.train_dataset,
                                           batch_size=self.config.data.train_batch_size,
                                           shuffle=True,
                                           drop_last=True,
                                           collate_fn=collate_fn)

        self.val_dataset = RLHFDataset(parquet_files=self.config.data.val_files,
                                       tokenizer=self.tokenizer,
                                       prompt_key=self.config.data.prompt_key,
                                       max_prompt_length=self.config.data.max_prompt_length,
                                       # use_chat_template=self.config.data.use_chat_template,
                                       filter_prompts=True,
                                       return_raw_chat=self.config.data.get('return_raw_chat', False),
                                       truncation='left')
        self.val_dataloader = DataLoader(dataset=self.val_dataset,
                                         batch_size=len(self.val_dataset),
                                         shuffle=True,
                                         drop_last=True,
                                         collate_fn=collate_fn)

        assert len(self.train_dataloader) >= 1
        assert len(self.val_dataloader) >= 1

        print(f'Size of train dataloader: {len(self.train_dataloader)}')
        print(f'Size of val dataloader: {len(self.val_dataloader)}')

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f'Total training steps: {self.total_training_steps}')

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def _validate(self):
        reward_tensor_lst = []
        format_tensor_lst = []
        correctness_tensor_lst = []
        length_tensor_lst = []
        
        data_source_lst = []
        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)
            # test_batch = test_batch.to('cuda')

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch['reward_model']['style'] == 'model':
                return {}

            test_gen_batch = test_batch.pop(['input_ids', 'attention_mask', 'position_ids'])
            test_gen_batch.meta_info = {
                'eos_token_id': self.tokenizer.eos_token_id,
                'pad_token_id': self.tokenizer.pad_token_id,
                'recompute_log_prob': False,
                'do_sample': False,
                'validate': True,
            }

            # pad to be divisible by dp_size
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            print('validation generation end')

            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            # for certain reward function (e.g. sandbox), the generation can overlap with reward
            reward_tensor, format_tensor, correctness_tensor, length_tensor = self.val_reward_fn(test_batch, self.global_steps)

            reward_tensor_lst.append(reward_tensor)
            format_tensor_lst.append(format_tensor)
            correctness_tensor_lst.append(correctness_tensor)
            length_tensor_lst.append(length_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        format_tensor = torch.cat(format_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        correctness_tensor = torch.cat(correctness_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        length_tensor = torch.cat(length_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        
        # evaluate test_score based on data source
        data_source_reward = {}
        data_source_format = {}
        data_source_correctness = {}
        data_source_length = {}
        
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
                data_source_format[data_source] = []
                data_source_correctness[data_source] = []
                data_source_length[data_source] = []
            
            data_source_reward[data_source].append(reward_tensor[i].item())
            data_source_format[data_source].append(format_tensor[i].item())
            data_source_correctness[data_source].append(correctness_tensor[i].item())
            data_source_length[data_source].append(length_tensor[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/test_score/{data_source}'] = np.mean(rewards)
            metric_dict[f'val/test_format/{data_source}'] = np.mean(data_source_format[data_source])
            metric_dict[f'val/test_correctness/{data_source}'] = np.mean(data_source_correctness[data_source])
            metric_dict[f'val/test_length/{data_source}'] = np.mean(data_source_length[data_source])

        return metric_dict

    
    def init_workers(self):
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.ActorRollout],
                                                     config=self.config.actor_rollout_ref,
                                                     role='actor_rollout')
            self.resource_pool_to_cls[resource_pool]['actor_rollout'] = actor_rollout_cls
        else:
            raise NotImplementedError

        # CoPro is critic-free in this tool-calling setup.
        if self.config.algorithm.adv_estimator != 'copro':
            raise NotImplementedError(
                "This open-source release keeps only CoPro. Set `algorithm.adv_estimator=copro`."
            )
        self.use_critic = False

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy],
                                                  config=self.config.actor_rollout_ref,
                                                  role='ref')
            self.resource_pool_to_cls[resource_pool]['ref'] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]['rm'] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`. Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg['critic']
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg['ref']
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg['rm']
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg['actor_rollout']
        self.actor_rollout_wg.init_model()

    def _save_checkpoint(self):
        actor_local_path = os.path.join(self.config.trainer.default_local_dir, 'actor',
                                        f'global_step_{self.global_steps}')
        actor_remote_path = None # if self.config.trainer.default_hdfs_dir is None else os.path.join(
            # self.config.trainer.default_hdfs_dir, 'actor')
        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path)

        if self.use_critic:
            critic_local_path = os.path.join(self.config.trainer.default_local_dir, 'critic',
                                             f'global_step_{self.global_steps}')
            critic_remote_path = None # if self.config.trainer.default_hdfs_dir is None else os.path.join(
                # self.config.trainer.default_hdfs_dir, 'critic')
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path)

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix='global_seqlen'):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch['attention_mask']
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch['attention_mask'].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst,
                                                              k_partitions=world_size,
                                                              equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst,
                                                    partitions=global_partition_lst,
                                                    prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from verl.utils.tracking import Tracking
        from omegaconf import OmegaConf

        logger = Tracking(project_name=self.config.trainer.project_name,
                          experiment_name=self.config.trainer.experiment_name,
                          default_backend=self.config.trainer.logger,
                          config=OmegaConf.to_container(self.config, resolve=True))

        self.global_steps = 0

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get('val_before_train', True):
            val_metrics = self._validate()
            pprint(f'Initial validation metrics: {val_metrics}')
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get('val_only', False):
                return

        # we start from step 1
        self.global_steps += 1

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                print(f'epoch {epoch}, step {self.global_steps}')
                metrics = {}
                timing_raw = {}

                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                gen_batch = batch.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'])

                with _timer('step', timing_raw):
                    # generate a batch
                    with _timer('gen', timing_raw):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)

                    # Stable per-prompt uid is required by group-based estimators (e.g., CoPro) to persist
                    # per-prompt state across training steps. Prefer dataset-provided uid/index if present.
                    batch_size = len(batch.batch)
                    if 'uid' in batch.non_tensor_batch:
                        uid_source = batch.non_tensor_batch['uid']
                        uid_list = [str(x) for x in uid_source.tolist()]
                    elif 'index' in batch.non_tensor_batch:
                        idx_source = batch.non_tensor_batch['index']
                        uid_list = [str(x) for x in idx_source.tolist()]
                    else:
                        uid_list = [str(uuid.uuid4()) for _ in range(batch_size)]
                    batch.non_tensor_batch['uid'] = np.array(uid_list, dtype=object)
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Note: repeating + balancing can change within-batch ordering.
                    self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info['global_token_num'] = torch.sum(batch.batch['attention_mask'], dim=-1).tolist()

                    adv_estimator = self.config.algorithm.adv_estimator
                    if self.use_reference_policy and adv_estimator != 'copro':
                        # compute reference log_prob
                        with _timer('ref', timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer('values', timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer('adv', timing_raw):
                        # compute scores. Support both model and function-based.
                        # We first compute the scores using reward model. Then, we call reward_fn to combine
                        # the results from reward model and rule-based results.
                        if self.use_rm:
                            # we first compute reward model score
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        # we combine with rule-based rm
                        reward_tensor, format_tensor, correctness_tensor, length_tensor = self.reward_fn(batch, self.global_steps)
                        ## reward_tensor = format_tensor + correctness_tensor + length_tensor

                        batch.batch['token_level_scores'] = reward_tensor
                        batch.batch['token_level_scores_format'] = format_tensor
                        batch.batch['token_level_scores_correctness'] = correctness_tensor
                        batch.batch['token_level_scores_length'] = length_tensor

                        # compute rewards. apply_kl_penalty if available
                        if adv_estimator == 'copro':
                            # CoPro uses an explicit M-step trust region; avoid penalizing the E-step reward with KL here.
                            batch.batch['token_level_rewards'] = batch.batch['token_level_scores']
                        elif not self.config.actor_rollout_ref.actor.use_kl_loss:
                            batch, kl_metrics = apply_kl_penalty(batch,
                                                                 kl_ctrl=self.kl_ctrl,
                                                                 kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch['token_level_rewards'] = batch.batch['token_level_scores']

                        # compute advantages, executed on the driver process
                        batch = compute_advantage(batch,
                                                  reward_dict=self.reward_dict,
                                                  adv_estimator=self.config.algorithm.adv_estimator,
                                                  gamma=self.config.algorithm.gamma,
                                                  lam=self.config.algorithm.lam,
                                                  num_repeat=self.config.actor_rollout_ref.rollout.n)

                    # update critic
                    if self.use_critic:
                        with _timer('update_critic', timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info['metrics'])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        if self.use_reference_policy and adv_estimator == 'copro':
                            copro_beta = float(os.getenv('COPRO_BETA', '0.0'))
                            need_ref = (copro_beta > 0.0) or bool(self.config.actor_rollout_ref.actor.use_kl_loss)
                            if need_ref and 'ref_log_prob' not in batch.batch:
                                with _timer('ref', timing_raw):
                                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                    batch = batch.union(ref_log_prob)
                        with _timer('update_actor', timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info['metrics'])
                        metrics.update(actor_output_metrics)

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and \
                        self.global_steps % self.config.trainer.test_freq == 0:
                        with _timer('testing', timing_raw):
                            val_metrics: dict = self._validate()
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and \
                            self.global_steps % self.config.trainer.save_freq == 0:
                        with _timer('save_checkpoint', timing_raw):
                            self._save_checkpoint()

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                self.global_steps += 1

                if self.global_steps >= self.total_training_steps:

                    # perform validation after training
                    if self.val_reward_fn is not None:
                        val_metrics = self._validate()
                        pprint(f'Final validation metrics: {val_metrics}')
                        logger.log(data=val_metrics, step=self.global_steps)
                    return
