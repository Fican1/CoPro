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

import json
import os
import re
from collections import Counter


def match_score(list1, list2):
    """Compute a similarity score considering element frequency, ignoring order."""
    if list1 == list2:
        return 1.0

    if os.getenv("REFINEDREWARD", "0") == "1":
        if list1 != list2:
            return 0.0

    if not list1 or not list2:
        return 0.0

    count1 = Counter(list1)
    count2 = Counter(list2)

    intersection = sum(min(count1[k], count2[k]) for k in count1.keys() & count2.keys())
    max_possible = len(list1) + len(list2) - intersection
    return intersection / max_possible if max_possible > 0 else 0.0


def customize_format_reward_func(completions, answer, step, max_possible_reward, min_possible_reward, **kwargs):
    if str(os.getenv("MAX1STEP30MAX3", "0")) == "1":
        if step >= 30:
            max_possible_reward = max_possible_reward / 2
            min_possible_reward = min_possible_reward / 2

    if str(os.getenv("SCHEDULEREWARD", "0")) == "1":
        max_possible_reward = 2 - (2 - max_possible_reward) * step / 150
        min_possible_reward = -2 + (2 + min_possible_reward) * step / 150
        max_possible_reward = max(1.0, max_possible_reward)
        min_possible_reward = min(-1.0, min_possible_reward)

    rewards = []
    responses = [completion[0]["content"] for completion in completions]

    print("\n======= Answer ======= ")
    print(answer[0])
    print("\n======= Responses ======= ")
    for idx, response in enumerate(responses):
        print(f"*** Response {idx+1}***\n{response}")

    for response, ans in zip(responses, answer):
        reward = min_possible_reward
        if "<response>" in ans and "<tool_call>" not in ans:
            pattern = r"^<think>.*?</think>\n<response>.*?</response>$"
            if (
                re.search(pattern, response, re.DOTALL)
                and response.count("<response>") == 1
                and response.count("</response>") == 1
            ):
                reward = max_possible_reward
        elif "<response>" not in ans and "<tool_call>" in ans:
            pattern = r"^<think>.*?</think>\n<tool_call>\n.*?\n</tool_call>$"
            if (
                re.search(pattern, response, re.DOTALL)
                and response.count("<tool_call>") == 1
                and response.count("</tool_call>") == 1
            ):
                reward = max_possible_reward
        elif "<response>" in ans and "<tool_call>" in ans:
            pattern = r"^<think>.*?</think>\n<tool_call>\n.*?\n</tool_call>\n<response>.*?</response>$"
            if (
                re.search(pattern, response, re.DOTALL)
                and response.count("<tool_call>") == 1
                and response.count("</tool_call>") == 1
                and response.count("<response>") == 1
                and response.count("</response>") == 1
            ):
                reward = max_possible_reward
        else:
            pattern = r"^<think>.*?</think>$"
            if re.search(pattern, response, re.DOTALL):
                reward = max_possible_reward

        rewards.append(reward)

    print("\n======= Reward for <format> =======")
    print("Reward function for <format> is called ...")
    print(rewards)
    return rewards


def _extract_think_word_count(response: str):
    if "<think>" not in response or "</think>" not in response:
        return None
    think = response.split("<think>", 1)[-1].split("</think>", 1)[0].strip()
    return len(think.split())


def customize_length_reward_func(completions, answer, step, max_possible_reward, min_possible_reward, **kwargs):
    """Length score.

    Modes:
    - LENGTH_AS_LIMIT=1 and COPRO=1: return a (non-positive) residual r = -max(0, L-Lmax), to be treated as constraint.
    - LENGTH_AS_LIMIT=1 and COPRO=0: return a reward in [min_possible_reward, max_possible_reward] that penalizes overflow.
    - Otherwise: return an increasing length reward (scaled by max length), optionally scheduled.
    """
    responses = [completion[0]["content"] for completion in completions]

    if os.getenv("LENGTH_AS_LIMIT", "0") == "1":
        max_reward_len = 200

        if os.getenv("COPRO", "0") == "1":
            residuals = []
            for response, _ans in zip(responses, answer):
                length = _extract_think_word_count(response)
                if length is None:
                    # Missing <think> treated as a hard violation.
                    violation = max_reward_len
                else:
                    violation = max(0, length - max_reward_len)
                residuals.append(-float(violation))

            print("\n======= Residual for <length> =======")
            print("Constraint residual function for <length> is called ...")
            print(residuals)
            return residuals

        rewards = []
        for response, _ans in zip(responses, answer):
            length = _extract_think_word_count(response)
            if length is None:
                rewards.append(min_possible_reward)
                continue
            if length <= max_reward_len:
                reward_ratio = 1.0
            else:
                reward_ratio = max(0.0, 1.0 - (length - max_reward_len) / max_reward_len)
            final_reward = reward_ratio * (max_possible_reward - min_possible_reward) + min_possible_reward
            rewards.append(final_reward)

        print("\n======= Reward for <length> =======")
        print("Reward function for <length> is called ...")
        print(rewards)
        return rewards

    if os.getenv("SCHEDULELENGTH", "0") == "1":
        max_reward_len = (640 - 384) * step / 105 + 384
    else:
        max_reward_len = 512

    rewards = []
    for response, _ans in zip(responses, answer):
        length = _extract_think_word_count(response)
        if length is None:
            rewards.append(min_possible_reward)
            continue
        reward_ratio = round(length / max_reward_len, 2)
        reward_ratio = min(1.0, reward_ratio)
        final_reward = reward_ratio * (max_possible_reward - min_possible_reward) + min_possible_reward
        rewards.append(final_reward)

    print("\n======= Reward for <length> =======")
    print("Reward function for <length> is called ...")
    print(rewards)
    return rewards


def compute_tool_call_reward(gt_tools, pd_tools, max_possible_reward, min_possible_reward):
    if gt_tools == pd_tools:
        print("Max possible score:", "Exact Match!")
        print("Score:", max_possible_reward)
        return max_possible_reward

    if os.getenv("COARSEREWARD", "0") == "1":
        if gt_tools != pd_tools:
            return min_possible_reward

    gt_names = [tool["name"] for tool in gt_tools]
    pd_names = [tool["name"] for tool in pd_tools]
    score = match_score(list(gt_names), list(pd_names))

    local_max_possible = 1.0
    used_pd_indices = set()

    for gt_tool in gt_tools:
        gt_name = gt_tool["name"]
        gt_params = gt_tool["parameters"]

        if str(os.getenv("INTERMEDIATEREWARD", "0")) == "1":
            local_max_possible += 1.0
        else:
            local_max_possible += 1.0 + len(gt_params)

        best_match = None
        best_match_score = 0.0
        best_match_index = -1

        for i, pd_tool in enumerate(pd_tools):
            if i in used_pd_indices or pd_tool.get("name") != gt_name:
                continue

            if str(os.getenv("INTERMEDIATEREWARD", "0")) == "1":
                if gt_tool == pd_tool:
                    best_match = pd_tool
                    best_match_index = i
                    best_match_score = 1.0
                    break
                continue

            pd_params = pd_tool.get("parameters", {})
            param_score = match_score(list(gt_params.keys()), list(pd_params.keys()))
            correctness_score = sum(1.0 for k, v in gt_params.items() if k in pd_params and pd_params[k] == v)
            total_score = param_score + correctness_score

            if total_score > best_match_score:
                best_match_score = total_score
                best_match = pd_tool
                best_match_index = i

        if best_match is not None:
            used_pd_indices.add(best_match_index)
            score += best_match_score

    print()
    print("Max possible score:", local_max_possible)
    print("Score:", score)

    return (max_possible_reward - min_possible_reward) * score / local_max_possible + min_possible_reward


def customize_correctness_reward_tool(completions, answer, step, max_possible_reward, min_possible_reward, **kwargs):
    if str(os.getenv("MAX1STEP30MAX3", "0")) == "1":
        if step < 30:
            max_possible_reward = max_possible_reward / 3
            min_possible_reward = min_possible_reward / 3

    if str(os.getenv("SCHEDULEREWARD", "0")) == "1":
        max_possible_reward = (max_possible_reward - 2) * step / 150 + 2
        min_possible_reward = (min_possible_reward + 2) * step / 150 - 2
        max_possible_reward = min(3.0, max_possible_reward)
        min_possible_reward = max(-3.0, min_possible_reward)

    responses = [completion[0]["content"] for completion in completions]
    rewards = []

    for response, ans in zip(responses, answer):
        reward = 0.0

        if "<tool_call>" not in ans:
            rewards.append(reward)
            continue

        gt_tool_call = ans.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
        gt_tools = [json.loads(tool) for tool in gt_tool_call.split("\n") if tool.strip()]

        try:
            assert "<tool_call>" in response
            assert "</tool_call>" in response
            pd_tool_call = response.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
            pd_tools = [json.loads(tool) for tool in pd_tool_call.split("\n") if tool.strip()]
            reward = compute_tool_call_reward(gt_tools, pd_tools, max_possible_reward, min_possible_reward)
        except Exception:
            reward = min_possible_reward

        rewards.append(reward)

    print("\n======= Reward for <tool call> =======")
    print("Reward function for <tool call> correctness is called ...")
    print(rewards)
    return rewards


def compute_score(solution_str, ground_truth, step=0):
    exp_name = str(os.getenv("EXPERIMENT_NAME", ""))
    if "llama" in exp_name:
        predict_str = (
            solution_str.split("<|start_header_id|>assistant<|end_header_id|>")[-1]
            .split("<|eot_id|>")[0]
            .strip()
        )
    elif "qwen" in exp_name:
        predict_str = solution_str.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].strip()
    else:
        raise NotImplementedError(f"Unknown model name: {exp_name}")

    if str(os.getenv("CORRECTMAX1", "0")) == "1":
        tool_max_possible = 1.0
        tool_min_possible = -1.0
    else:
        tool_max_possible = 3.0
        tool_min_possible = -3.0

    format_max_possible = 1.0
    format_min_possible = 0.0
    length_max_possible = 1.0
    length_min_possible = 0.0

    completions = [[{"role": "assistant", "content": predict_str}]]
    answer = [ground_truth]

    fomrat_score = customize_format_reward_func(completions, answer, step, format_max_possible, format_min_possible)[0]
    correctness_score = customize_correctness_reward_tool(completions, answer, step, tool_max_possible, tool_min_possible)[0]

    if str(os.getenv("WITHLENGTH", "0")) == "1":
        length_score = customize_length_reward_func(completions, answer, step, length_max_possible, length_min_possible)[0]
    else:
        length_score = 0.0

    # In CoPro, length is treated as a (soft) feasibility constraint, not part of the objective.
    # Keep returning `length_score` for constraint handling/logging, but exclude it from the main score by default.
    exclude_length_from_score = (os.getenv("COPRO", "0") == "1") and (os.getenv("LENGTH_AS_LIMIT", "0") == "1")
    if exclude_length_from_score:
        score = fomrat_score + correctness_score
    else:
        score = fomrat_score + correctness_score + length_score
    return score, fomrat_score, correctness_score, length_score
