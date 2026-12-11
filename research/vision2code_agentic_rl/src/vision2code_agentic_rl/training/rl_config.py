# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configure Vision2Code RL (Harness v1, default 160k context, v2.1 data, Score Centering)."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from nemo_rl_runtime.trajectory_retention import configure_trajectory_retention
from vision2code_agentic_rl.harness.vision2code_harness_v1.config import (
    Vision2CodeConfig,
    load_config,
)
from vision2code_agentic_rl.paths import PROJECT_ROOT, REPO_ROOT, dependency_root
from vision2code_agentic_rl.rewards.dino import DinoServiceConfig
from vision2code_agentic_rl.training.recipe import build_base_rl_config
from vision2code_agentic_rl.training.rl_media import validate_media_snapshot
from vision2code_agentic_rl.training.rl_reward_config import VisionRewardConfig
from vision2code_agentic_rl.training.three_d_code_reward import ExternalRewardConfig

DEFAULT_MODEL_PATH = Path("./models/Qwen3.5-27B")
DEFAULT_V21_DATA_ROOT = Path("./data/rl/vision2code_v2.1")
DEFAULT_DINOV2_MODEL = Path("./models/dinov2-large")
DEFAULT_RUNTIME_ROOT = Path("./runtime/learner")
DEFAULT_AGENT_RUNTIME = Path("./runtime/agent")
DEFAULT_FFMPEG_BIN = Path("/usr/bin")


class RLSettings(BaseModel, extra="forbid"):
    model: Path = DEFAULT_MODEL_PATH
    initialization_mode: Literal["base_qwen27b", "sft_checkpoint"] = "base_qwen27b"
    data: Path = DEFAULT_V21_DATA_ROOT / "train"
    evaluation_data: Path = DEFAULT_V21_DATA_ROOT / "validation"
    runtime: Path = DEFAULT_RUNTIME_ROOT
    agent_runtime: Path = DEFAULT_AGENT_RUNTIME
    dino_model: Path = DEFAULT_DINOV2_MODEL
    reward_config: VisionRewardConfig = Field(default_factory=VisionRewardConfig)
    external_reward: ExternalRewardConfig | None = None
    ffmpeg_bin: Path = DEFAULT_FFMPEG_BIN
    harness: Path = PROJECT_ROOT / "configs/harness/vision2code_harness_v1.yaml"
    runtime_reuse_manifest: Path | None = None
    input_media_root: Path | None = None
    resume_checkpoint: Path | None = None
    best_warm_start_manifest: Path | None = None
    pretrained_checkpoint_path: Path | None = None

    # Default 160k context (20 x 8192 fixed attention partitions)
    context_tokens: int = Field(default=163840, ge=1024, le=204800)
    max_turn_tokens: int = Field(default=16384, ge=1)
    # Default medium thinking (both 'none' and 'medium' supported)
    thinking: Literal["none", "medium"] = "medium"
    thinking_budget_tokens: int = Field(default=4096, ge=1)
    context_budget_source: Literal["local_bound", "vllm"] = "local_bound"

    # Score Centering (SC) enabled by default
    score_centering: bool = True
    score_centering_top_logprobs: int = Field(default=32, ge=1, le=128)
    flat_logprobs: bool = True

    # Acceleration options
    enable_dynamic_sampling: bool = False
    streaming_subchunk_groups: int | None = Field(default=None, ge=1)
    max_inflight_prompts: int | None = Field(default=None, ge=1)
    vllm_max_num_seqs: int = Field(default=16, ge=1)
    gym_concurrency: int = Field(default=32, ge=1)
    dino_ranks_count: int = Field(default=8, ge=2)
    num_nodes: int = Field(default=16, ge=1)
    gpus_per_node: int = Field(default=8, ge=1)

    retain_best_and_latest: bool = True
    prompts_per_step: int = Field(default=32, ge=1)
    rollouts_per_prompt: int = Field(default=8, ge=2)
    max_steps: int = Field(default=100, ge=1)
    max_epochs: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=1e-6, gt=0)
    learning_rate_warmup_steps: int | None = Field(default=None, ge=0)
    logprob_chunk_size: int = Field(default=1024, ge=64)
    seed: int = 20261115
    validation_period: int = Field(default=5, ge=1)
    validation_temperature: float | None = Field(default=None, ge=0)
    checkpoint_period: int | None = Field(default=None, ge=1)
    checkpoints_to_keep: int | None = Field(default=None, ge=1)
    reference_policy_kl_penalty: float | None = Field(default=None, ge=0)
    learner_context_parallel_size: int | None = Field(default=None, ge=1)
    rollout_gpu_memory_utilization: float | None = Field(default=None, gt=0, le=1)
    optimizer_cpu_offload: bool | None = None
    same_version_rollouts: bool = False
    use_leave_one_out_baseline: bool | None = None


def prepare_rl(settings: RLSettings, campaign: Path) -> dict[str, Any]:
    """Resolve a complete Vision2Code RL recipe with SC, 160k context, and v2.1 dataset audit."""

    # Ray and Gym workers may start in another working directory.
    def absolute_paths(value: Any) -> Any:
        if isinstance(value, Path):
            return value.absolute()
        if isinstance(value, dict):
            return {key: absolute_paths(item) for key, item in value.items()}
        return value

    settings = RLSettings.model_validate(absolute_paths(settings.model_dump()))
    campaign = campaign.absolute()
    manifest = json.loads((settings.data / "manifest.json").read_text())
    dataset = settings.data / "train.jsonl"
    train_sha = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if train_sha != manifest["train_sha256"]:
        raise ValueError("RL training data changed after its media audit")

    evaluation_manifest = json.loads(
        (settings.evaluation_data / "manifest.json").read_text()
    )
    validation = settings.evaluation_data / "validation.jsonl"
    val_sha = hashlib.sha256(validation.read_bytes()).hexdigest()
    if (
        val_sha != evaluation_manifest["validation_sha256"]
        or evaluation_manifest["records"] < 1
    ):
        raise ValueError("Validation manifest SHA256 or record count is invalid")
    # v2.1 validation128 may track training_sha256 directly or via parent_training_sha256
    if "training_sha256" in evaluation_manifest and evaluation_manifest[
        "training_sha256"
    ] not in {train_sha, evaluation_manifest.get("parent_training_sha256")}:
        # Verify explicitly no sample_id overlap if validation128 came from an earlier split audit
        train_ids = {
            json.loads(line)["sample_id"]
            for line in dataset.read_text().splitlines()
            if line
        }
        val_ids = {
            json.loads(line)["sample_id"]
            for line in validation.read_text().splitlines()
            if line
        }
        if train_ids & val_ids:
            raise ValueError("Training and validation sets overlap")

    configs = campaign / "configs"
    configs.mkdir(parents=True, exist_ok=False)
    run = campaign / "run"
    thinking = settings.thinking != "none"

    config = build_base_rl_config(
        run,
        configs,
        context_tokens=settings.context_tokens,
        num_nodes=settings.num_nodes,
        gpus_per_node=settings.gpus_per_node,
    )
    harness: Vision2CodeConfig = load_config(settings.harness)
    harness = harness.model_copy(
        update=dict(
            harness_version="vision2code_harness_v1",
            context_tokens=settings.context_tokens,
            max_output_tokens=settings.context_tokens,
            thinking=thinking,
            context_budget_source=settings.context_budget_source,
            max_turn_tokens=settings.max_turn_tokens,
            context_tokenizer=settings.model,
            qwen_reasoning_effort=settings.thinking if thinking else None,
            thinking_budget_tokens=(
                settings.thinking_budget_tokens
                if thinking
                else harness.thinking_budget_tokens
            ),
        )
    )

    dino = None
    if settings.external_reward is None:
        # Scale colocated GPU reward sidecars across up to dino_ranks_count GPUs (even=DINOv2-L, odd=DINOv3-L)
        has_dinov3 = settings.reward_config.encoder != "dinov2_l"
        has_depth = settings.reward_config.depth is not None
        total_gpus = settings.num_nodes * settings.gpus_per_node
        max_dino_ranks = min(
            settings.dino_ranks_count, total_gpus - (1 if has_depth else 0)
        )
        if has_dinov3:
            max_dino_ranks = max(2, (max_dino_ranks // 2) * 2)
        dino_ranks = tuple(range(max_dino_ranks))
        dino = DinoServiceConfig(
            run_dir=run,
            dino_model=settings.dino_model,
            dino_preprocessor=PROJECT_ROOT
            / "configs/rewards/dino_preprocessor_448.json",
            dino_ranks=dino_ranks,
            depth_ranks=(max_dino_ranks,) if has_depth else (),
            depth=settings.reward_config.depth,
            dino_memory_bytes=4 * 1024**3,
            rank_models=(
                {
                    r: (
                        settings.dino_model
                        if idx % 2 == 0
                        else settings.reward_config.require_dinov3_model()
                    )
                    for idx, r in enumerate(dino_ranks)
                }
                if has_dinov3
                else None
            ),
        )
        from vision2code_agentic_rl.training.rl_reward import validate_reward_config

        validate_reward_config(dino, settings.reward_config)
        (configs / "dino_service.json").write_text(
            dino.model_dump_json(indent=2) + "\n"
        )
    (configs / "harness.json").write_text(harness.model_dump_json(indent=2) + "\n")

    policy = config["policy"]
    policy["model_name"] = str(settings.model)
    policy["reference_model_name"] = str(settings.model)
    policy["tokenizer"]["name"] = str(settings.model)
    if settings.pretrained_checkpoint_path is not None:
        policy["pretrained_checkpoint"] = {
            "format": "megatron_bridge",
            "path": str(settings.pretrained_checkpoint_path),
        }
    policy["max_total_sequence_length"] = settings.context_tokens
    policy["logprob_chunk_size"] = settings.logprob_chunk_size
    policy["train_global_batch_size"] = (
        settings.prompts_per_step * settings.rollouts_per_prompt
    )
    policy["sequence_packing"].update(
        enabled=True,
        fuse_loss=settings.score_centering,
        train_mb_tokens=settings.context_tokens,
        logprob_mb_tokens=settings.context_tokens,
    )
    policy["megatron_cfg"]["optimizer"].update(
        lr=settings.learning_rate, min_lr=settings.learning_rate / 10
    )

    learner = policy["megatron_cfg"]
    if settings.learning_rate_warmup_steps is not None:
        learner["scheduler"]["lr_warmup_iters"] = settings.learning_rate_warmup_steps
        if settings.learning_rate_warmup_steps == 0:
            learner["scheduler"]["lr_warmup_init"] = settings.learning_rate
    if settings.learner_context_parallel_size is not None:
        learner["context_parallel_size"] = settings.learner_context_parallel_size
    if settings.optimizer_cpu_offload is not None:
        learner["optimizer"].update(
            optimizer_cpu_offload=settings.optimizer_cpu_offload,
            optimizer_offload_fraction=float(settings.optimizer_cpu_offload),
        )

    generation = policy["generation"]
    generation["max_new_tokens"] = settings.max_turn_tokens
    if settings.rollout_gpu_memory_utilization is not None:
        generation["vllm_cfg"]["gpu_memory_utilization"] = (
            settings.rollout_gpu_memory_utilization
        )
    if settings.validation_temperature is not None:
        generation.update(
            val_temperature=settings.validation_temperature,
            val_top_p=1.0,
            val_top_k=None,
        )
    generation["vllm_cfg"]["max_model_len"] = settings.context_tokens
    generation["vllm_kwargs"]["max_num_seqs"] = settings.vllm_max_num_seqs
    generation["vllm_kwargs"]["mm_processor_cache_gb"] = 0
    generation["vllm_kwargs"]["limit_mm_per_prompt"]["image"] = 2048
    index_path = settings.model / "model.safetensors.index.json"
    mtp = False
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        mtp = any("mtp" in key or "nextn" in key for key in index["weight_map"])
    if not mtp:
        generation["vllm_kwargs"].pop("speculative_config", None)

    warm_start_step = 0
    if settings.best_warm_start_manifest is not None:
        warm_raw = json.loads(settings.best_warm_start_manifest.read_text())
        if not warm_raw.get("reset_progress", False):
            warm_start_step = int(warm_raw["source_step"])

    config["grpo"].update(
        num_prompts_per_step=settings.prompts_per_step,
        num_generations_per_prompt=settings.rollouts_per_prompt,
        max_num_steps=settings.max_steps,
        max_num_epochs=settings.max_epochs,
        seed=settings.seed,
        val_at_start=settings.resume_checkpoint is None and warm_start_step == 0,
        val_at_end=True,
        val_period=settings.validation_period,
        max_val_samples=evaluation_manifest["records"],
        val_batch_size=evaluation_manifest["records"],
        val_num_generations_per_prompt=1,
    )

    min_stream = (
        settings.streaming_subchunk_groups
        if settings.streaming_subchunk_groups is not None
        else settings.prompts_per_step
    )
    inflight = (
        settings.max_inflight_prompts
        if settings.max_inflight_prompts is not None
        else 2 * settings.prompts_per_step
    )
    config["async_rl"].update(
        min_groups_for_streaming_train=min_stream,
        max_inflight_prompts=inflight,
        max_buffered_rollouts=max(inflight, 2 * settings.prompts_per_step),
    )
    if settings.same_version_rollouts:
        config["async_rl"]["sampler"]["max_staleness_versions"] = 0
        config["async_rl"]["max_inflight_prompts"] = settings.prompts_per_step
    if settings.use_leave_one_out_baseline is not None:
        config["grpo"]["use_leave_one_out_baseline"] = (
            settings.use_leave_one_out_baseline
        )
        config["grpo"]["adv_estimator"]["use_leave_one_out_baseline"] = (
            settings.use_leave_one_out_baseline
        )
    if settings.enable_dynamic_sampling:
        config["grpo"].update(
            use_dynamic_sampling=True,
            dynamic_sampling_max_gen_batches=0,
            batch_multiplier=1,
        )
        config["async_rl"]["sampler"] = {"name": "windowed"}
        config["async_rl"]["dynamic_sampling_budget"] = {
            "min_informative_fraction": 0.5,
            "max_attempt_multiplier": 4,
        }

    # Configure loss + Score Centering (SC)
    config["loss_fn"].update(
        score_centering=settings.score_centering,
        token_level_loss=True,
        sequence_level_importance_ratios=False,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="tis",
        truncated_importance_sampling_ratio_min=0.5,
        truncated_importance_sampling_ratio=2.0,
        force_on_policy_ratio=False,
    )
    if settings.reference_policy_kl_penalty is not None:
        config["loss_fn"]["reference_policy_kl_penalty"] = (
            settings.reference_policy_kl_penalty
        )
    config["svg_training_algorithm"] = "grpo"

    sampling_overrides: dict[str, Any] = {}
    if thinking:
        sampling_overrides["thinking_token_budget"] = settings.thinking_budget_tokens

    if settings.score_centering:
        config["token_capture"] = {"enabled": True}
        generation.update(
            temperature=1.0,
            top_p=1.0,
            top_k=None,
            top_logprobs=settings.score_centering_top_logprobs,
        )
        generation["vllm_cfg"].update(
            logprobs_mode="processed_logprobs",
            flat_logprobs=settings.flat_logprobs,
        )
        sampling_overrides["top_logprobs"] = settings.score_centering_top_logprobs
    else:
        config["token_capture"] = {"enabled": False}
        generation["top_logprobs"] = 0

    config["data"]["train"] = {"data_path": str(dataset)}
    config["data"]["validation"] = {"data_path": str(validation)}
    config["checkpointing"]["checkpoint_dir"] = str(campaign / "checkpoints")
    if settings.retain_best_and_latest:
        config["checkpointing"].update(
            keep_top_k=0,
            ft_keep_latest_k=2,
            metric_name=None,
            save_period=settings.validation_period,
        )
    if settings.checkpoint_period is not None:
        config["checkpointing"]["save_period"] = settings.checkpoint_period
    if settings.checkpoints_to_keep is not None:
        config["checkpointing"]["ft_keep_latest_k"] = settings.checkpoints_to_keep
    config["logger"]["log_dir"] = str(run / "logs")

    gym = config["env"]["nemo_gym"]
    model = gym["policy_model"]["responses_api_models"]["vllm_model"]
    template: dict[str, Any] = {"enable_thinking": thinking, "preserve_thinking": True}
    if thinking:
        template["reasoning_effort"] = settings.thinking
    model.update(
        model=str(settings.model),
        uses_reasoning_parser=thinking,
        chat_template_kwargs=template,
        sampling_overrides=sampling_overrides,
    )
    generation["vllm_cfg"]["http_server_serving_chat_kwargs"][
        "default_chat_template_kwargs"
    ] = template

    agent = dict(
        entrypoint="vision2code_v1_app.py",
        agent_cls="Vision2CodeV1Agent",
        model_server={"type": "responses_api_models", "name": "policy_model"},
        model=str(settings.model),
        workspace_base=str(run / "rollouts"),
        concurrency=settings.gym_concurrency,
        use_capture_ledger=settings.score_centering,
        harness=harness.model_dump(mode="json"),
        dino_reward=dino.model_dump(mode="json") if dino is not None else None,
        external_reward=(
            settings.external_reward.model_dump(mode="json")
            if settings.external_reward is not None
            else None
        ),
        reward_run_id=campaign.name if settings.external_reward is not None else None,
        reward_config=settings.reward_config.model_dump(mode="json"),
        system_prompt_path=str(PROJECT_ROOT / "configs/harness/system_prompt.j2"),
        task_prompts_path=str(PROJECT_ROOT / "configs/harness/task_prompts.yaml"),
        input_media_root=(
            str(settings.input_media_root)
            if settings.input_media_root is not None
            else None
        ),
    )
    gym["vision2code_agent"] = {"responses_api_agents": {"swe_agents": agent}}
    gym_config = configs / "gym.yaml"
    gym_config.write_text(
        json.dumps({"vision2code_agent": gym["vision2code_agent"]}, indent=2) + "\n"
    )
    gym["shards"][0].update(name="vision2code", replicas=settings.num_nodes)
    gym["shards"][0]["config_paths"][1] = str(gym_config)

    depth_desc = (
        "(DINOv2-L + DINOv3-L + relative-depth agreement)/3 on all tasks"
        if settings.reward_config.depth_scope == "all"
        else "threejs/blender: (DINOv2-L + DINOv3-L + relative-depth agreement)/3; other tasks: (DINOv2-L + DINOv3-L)/2"
    )
    config["vision2code_rl"] = settings.model_dump(mode="json")
    if settings.external_reward is not None:
        reward_description = "Remote 3DCodeData reward on the submitted Blender scene"
    else:
        reward_description = {
            "dinov2_l": "DINOv2-L",
            "dinov3_l": "DINOv3-L",
            "mixed_50_50": "0.5 DINOv2-L + 0.5 DINOv3-L",
            "mixed_depth_3d": depth_desc,
        }[settings.reward_config.encoder] + " full 448x448 CLS cosine"
    config["vision2code_rl"].update(
        records=manifest["records"],
        data_sha256=train_sha,
        mtp_available=mtp,
        harness_version="vision2code_harness_v1",
        reward=f"valid explicit finish + full render: {reward_description}; otherwise 0",
        validation=dict(
            records=evaluation_manifest["records"],
            task_counts=evaluation_manifest.get("task_counts", {}),
            sha256=val_sha,
            period=settings.validation_period,
            schedule="before training, every configured optimizer period, and end; fixed one rollout/sample",
        ),
    )
    if settings.external_reward is None:
        config["vision2code_rl"]["video_reward"] = (
            "mean over all matching timestamp frames; FPS 2"
        )
    if settings.input_media_root is not None:
        config["vision2code_rl"]["input_media_manifest_sha256"] = (
            validate_media_snapshot(
                settings.input_media_root,
                train_sha256=train_sha,
                validation_sha256=val_sha,
            )
        )
    configure_trajectory_retention(config, run)
    (configs / "rl.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


def freeze_source(campaign: Path) -> dict[str, Any]:
    """Snapshot controller/agent source and bind configuration to this copy."""
    campaign = campaign.absolute()
    original = REPO_ROOT
    target = campaign / "source/RL"
    if target.exists():
        raise FileExistsError(target)
    for relative in [
        "nemo_rl",
        "nemo_rl_runtime",
        "research/vision2code_agentic_rl/src",
        "research/vision2code_agentic_rl/configs",
        "research/vision2code_agentic_rl/scripts",
    ]:
        shutil.copytree(
            original / relative,
            target / relative,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        )
    for relative in [
        "pyproject.toml",
        "uv.lock",
        "LICENSE",
        "README.md",
        "research/vision2code_agentic_rl/pyproject.toml",
    ]:
        if (original / relative).is_file():
            shutil.copyfile(original / relative, target / relative)
    deps = target / "3rdparty"
    deps.mkdir(parents=True)
    for name in ["Gym-workspace", "Megatron-Bridge-workspace", "Automodel-workspace"]:
        (deps / name).symlink_to(dependency_root() / name, target_is_directory=True)
    frozen = target / "research/vision2code_agentic_rl"

    def bind(value: Any) -> Any:
        if isinstance(value, str) and value.startswith(str(PROJECT_ROOT) + "/"):
            return str(frozen) + value[len(str(PROJECT_ROOT)) :]
        if isinstance(value, list):
            return [bind(v) for v in value]
        if isinstance(value, dict):
            return {k: bind(v) for k, v in value.items()}
        return value

    for name in ["rl.json", "dino_service.json", "harness.json"]:
        path = campaign / "configs" / name
        path.write_text(json.dumps(bind(json.loads(path.read_text())), indent=2) + "\n")
    config = json.loads((campaign / "configs/rl.json").read_text())
    reuse = config["vision2code_rl"]["runtime_reuse_manifest"]
    if reuse is not None:
        copy = campaign / "configs/runtime_reuse.json"
        shutil.copyfile(reuse, copy)
        config["vision2code_rl"]["runtime_reuse_manifest"] = str(copy)
        (campaign / "configs/rl.json").write_text(json.dumps(config, indent=2) + "\n")
    warm_manifest = config["vision2code_rl"].get("best_warm_start_manifest")
    if warm_manifest is not None:
        warm_copy = campaign / "configs/best_warm_start.json"
        if Path(warm_manifest).resolve() != warm_copy.resolve():
            shutil.copyfile(warm_manifest, warm_copy)
        config["vision2code_rl"]["best_warm_start_manifest"] = str(warm_copy)
        (campaign / "configs/rl.json").write_text(json.dumps(config, indent=2) + "\n")
    agent = config["env"]["nemo_gym"]["vision2code_agent"]
    (campaign / "configs/gym.yaml").write_text(
        json.dumps({"vision2code_agent": agent}, indent=2) + "\n"
    )
    manifest = {
        str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in target.rglob("*")
        if p.is_file() and not p.is_symlink()
    }
    proof = {
        "source": str(target),
        "files": manifest,
        "config_sha256": hashlib.sha256(
            (campaign / "configs/rl.json").read_bytes()
        ).hexdigest(),
    }
    (campaign / "source_manifest.json").write_text(json.dumps(proof, indent=2) + "\n")
    return proof


def load_rl_settings(
    settings_path: Path, overrides: list[Path] | None = None
) -> RLSettings:
    """Load RLSettings YAML/JSON and merge optional reward/model override files."""
    merged: dict[str, Any] = yaml.safe_load(settings_path.read_text()) or {}
    # A site can bind the same runtime for preparation, Gym and the learner once.
    for key, env in (
        ("runtime", "V2C_LEARNER_RUNTIME"),
        ("agent_runtime", "V2C_AGENT_RUNTIME"),
    ):
        if os.environ.get(env):
            merged[key] = os.environ[env]
    for extra_path in overrides or []:
        patch = yaml.safe_load(extra_path.read_text()) or {}
        for k, v in patch.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
    return RLSettings.model_validate(merged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument(
        "--override",
        type=Path,
        action="append",
        default=[],
        help="Optional YAML/JSON overlay (e.g., reward preset or model override)",
    )
    parser.add_argument("--model", type=Path, help="Explicit model checkpoint override")
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--freeze-source", action="store_true")
    args = parser.parse_args()
    settings = load_rl_settings(args.settings, args.override)
    if args.model is not None:
        settings = settings.model_copy(update={"model": args.model})
    result = prepare_rl(settings, args.campaign)
    if args.freeze_source:
        freeze_source(args.campaign)
    print(
        json.dumps(
            {
                "nodes": result["cluster"]["num_nodes"],
                "gpus_per_node": result["cluster"]["gpus_per_node"],
                "prompts": result["grpo"]["num_prompts_per_step"],
                "rollouts": result["grpo"]["num_generations_per_prompt"],
                "context": result["policy"]["max_total_sequence_length"],
                "score_centering": result["loss_fn"]["score_centering"],
                "thinking": result["vision2code_rl"]["thinking"],
                "encoder": (
                    "external"
                    if settings.external_reward is not None
                    else result["vision2code_rl"]["reward_config"]["encoder"]
                ),
                "records": result["vision2code_rl"]["records"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
