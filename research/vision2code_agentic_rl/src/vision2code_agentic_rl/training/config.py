# SPDX-License-Identifier: Apache-2.0
"""Fail-closed validation for Vision2Code SingleController, Score Centering, and async rules."""

import argparse
import json
from pathlib import Path
from typing import Any


def validate_learner_alignment(policy: dict, statuses: list[dict]) -> None:
    """Check actual workers against the precision mode selected by the recipe."""
    mode = (
        policy["megatron_cfg"]
        .get("env_vars", {})
        .get("SVG_LOGPROB_ALIGNMENT", "legacy")
    )
    expected = {"legacy": "float32", "bf16_v1": "float64"}
    if mode not in expected or not statuses:
        raise ValueError(f"Invalid learner alignment mode or empty workers: {mode}")
    for status in statuses:
        if (
            status.get("logprob_alignment", "legacy") != mode
            or status["tp_reduce_dtype"] != expected[mode]
            or not status["optimizer_present"]
        ):
            raise ValueError(f"Learner does not match {mode}: {status}")


def validate_async_settings(config: dict[str, Any]) -> None:
    from nemo_rl.algorithms.single_controller_utils import MasterConfig
    from nemo_rl.algorithms.single_controller_utils.config import (
        validate_single_controller_config,
    )

    if config["grpo"]["async_grpo"] is not None:
        raise ValueError("SingleController requires legacy async_grpo=null")
    if not config["data_plane"]["enabled"]:
        raise ValueError("SingleController requires the native TransferQueue")
    async_cfg = config["async_rl"]
    dynamic_sampling = bool(config["grpo"].get("use_dynamic_sampling", False))
    sampler_name = async_cfg["sampler"]["name"]
    if dynamic_sampling:
        if sampler_name != "windowed":
            raise ValueError(
                "Dynamic sampling requires async_rl.sampler.name='windowed'"
            )
    elif sampler_name != "ready_first":
        raise ValueError("Standard async RL requires native ready_first sampler")

    prompts = config["grpo"]["num_prompts_per_step"]
    allowed_prompts = (
        (4,) if config.get("vision2code_rl", {}).get("external_reward") else (32, 64)
    )
    if prompts not in allowed_prompts:
        raise ValueError(f"num_prompts_per_step must be one of {allowed_prompts}")
    min_stream = async_cfg["min_groups_for_streaming_train"]
    if not (1 <= min_stream <= prompts):
        raise ValueError(
            "min_groups_for_streaming_train must lie in [1, num_prompts_per_step]"
        )
    if not async_cfg["recompute_kv_cache_after_weight_updates"]:
        raise ValueError("In-flight refit must recompute caches under new weights")

    loss = config["loss_fn"]
    if (
        not loss["use_importance_sampling_correction"]
        or loss["force_on_policy_ratio"]
        or (loss["sequence_level_importance_ratios"] and loss["token_level_loss"])
        or loss["truncated_importance_sampling_type"] != "tis"
        or loss["truncated_importance_sampling_ratio"] != 2.0
    ):
        raise ValueError("Use native TIS cap 2.0 with valid token/sequence reduction")

    if loss.get("score_centering", False):
        gen = config["policy"]["generation"]
        if not config.get("token_capture", {}).get("enabled", False):
            raise ValueError("score_centering requires token_capture.enabled=true")
        if gen.get("top_logprobs", 0) <= 0:
            raise ValueError(
                "score_centering requires policy.generation.top_logprobs > 0"
            )
        if gen.get("top_p") != 1.0 or gen.get("top_k") is not None:
            raise ValueError(
                "score_centering requires unfiltered sampling (top_p=1.0, top_k=null)"
            )
        if not loss["token_level_loss"] or loss["sequence_level_importance_ratios"]:
            raise ValueError(
                "score_centering requires token-level policy gradient loss"
            )
        packing = config["policy"]["sequence_packing"]
        if packing.get("enabled") and not packing.get("fuse_loss", False):
            raise ValueError(
                "Packed score_centering requires sequence_packing.fuse_loss=true"
            )

    if config["policy"]["generation"]["vllm_cfg"]["enforce_eager"]:
        raise ValueError("Eager inference is forbidden; keep compiled CUDA graphs")
    validate_single_controller_config(MasterConfig(**config))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a prepared Vision2Code RL config"
    )
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    validate_async_settings(json.loads(args.config.read_text()))
    print(f"SingleController configuration validated: {args.config}")


if __name__ == "__main__":
    main()
