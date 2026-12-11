# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SingleController GRPO driver for Vision2Code Harness v1 with SC & multi-encoder rewards."""

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from nemo_rl_runtime.trajectory_retention import configure_trajectory_retention
from vision2code_agentic_rl.training.rl_media import validate_media_snapshot
from vision2code_agentic_rl.training.rl_resume import (
    seed_native_resume,
    validate_resume_input,
)
from vision2code_agentic_rl.training.rl_warmstart import (
    load_best_warm_start,
    publish_warm_start_baseline,
    seed_warm_start_state,
)


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--ray-address", required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    run = campaign / "run"

    from vision2code_agentic_rl.runtime.environment import (
        bind_runtime,
        register_adaptive_model_component,
    )
    from vision2code_agentic_rl.training.config import validate_async_settings
    from vision2code_agentic_rl.training.recipe import (
        configure_capture_storage,
        prepare_run_directory,
    )

    configuration = json.loads((campaign / "configs/rl.json").read_text())
    settings = configuration["vision2code_rl"]
    runtime = Path(settings["runtime"])
    dataset = Path(configuration["data"]["train"]["data_path"])
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != settings["data_sha256"]:
        raise ValueError("Frozen RL data changed before launch")
    if settings.get("input_media_root") is not None:
        media_digest = validate_media_snapshot(
            Path(settings["input_media_root"]),
            train_sha256=settings["data_sha256"],
            validation_sha256=settings["validation"]["sha256"],
        )
        if media_digest != settings["input_media_manifest_sha256"]:
            raise ValueError("Frozen input-media manifest changed before launch")
    resume = (
        validate_resume_input(campaign, configuration)
        if settings.get("resume_checkpoint") is not None
        else None
    )
    warm = load_best_warm_start(campaign, configuration)
    validate_async_settings(configuration)
    external_reward = settings.get("external_reward")
    if external_reward is not None:
        from vision2code_agentic_rl.training.three_d_code_reward import (
            ExternalRewardConfig,
            qualify_reward_server,
        )

        asyncio.run(
            qualify_reward_server(ExternalRewardConfig.model_validate(external_reward))
        )
    prepare_run_directory(run)
    seeded_checkpoint = (
        seed_native_resume(resume, campaign) if resume is not None else None
    )
    os.environ.update(
        QWEN27B_MODEL_PATH=str(configuration["policy"]["model_name"]),
        NRL_MEGATRON_CHECKPOINT_DIR=str(campaign / "model_import_cache"),
        NEMO_RL_VENV_DIR=str(run / "venvs"),
        SVG_REFIT_AUDIT_DIR=str(run / "refit_audit"),
        SVG_REFIT_AUDIT_VERSION_OFFSET=str(
            resume.source_step
            if resume is not None
            else warm.training_start_step
            if warm is not None
            else 0
        ),
        V2C_TASK_STORAGE_ROOT=str(campaign),
        SVG_TASK_STORAGE_ROOT=str(campaign),
        NRL_REFIT_BUFFER_SIZE_BYTES="1700577935",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for key in ("V2C_DINO_SERVICE_CONFIG", "SVG_DINO_SERVICE_CONFIG"):
        if external_reward is None:
            os.environ[key] = str(campaign / "configs/dino_service.json")
        else:
            os.environ.pop(key, None)
    gym_root = bind_runtime(
        runtime,
        expected_gpus=configuration["cluster"]["gpus_per_node"],
        component_root=run / "gym_components",
    )
    register_adaptive_model_component(gym_root)
    from nemo_gym import PARENT_DIR

    component = gym_root / "responses_api_agents/swe_agents"
    component.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        PARENT_DIR / "responses_api_agents/swe_agents/requirements.txt",
        component / "requirements.txt",
    )
    (component / "vision2code_v1_app.py").write_text(
        "from vision2code_agentic_rl.gym.vision2code_harness_v1 import Vision2CodeV1GymAgent\n"
        'if __name__ == "__main__":\n    Vision2CodeV1GymAgent.run_webserver()\n'
    )
    agent_runtime = Path(settings["agent_runtime"])
    link = component / ".venv"
    if not link.exists():
        link.symlink_to(agent_runtime / "agent_venv", target_is_directory=True)
    if link.resolve() != (agent_runtime / "agent_venv").resolve():
        raise ValueError("Unexpected Gym agent runtime")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [os.environ.get("PYTHONPATH", ""), str(agent_runtime / "OpenHands")]
    ).strip(os.pathsep)
    os.environ.update(
        OPENHANDS_FORCE_VISION="1",
        DIVERSIFY_TOOL_NAMES="false",
        CAMEL_CASE_TOOL_NAMES="false",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        LOG_LEVEL="INFO",
    )

    configure_trajectory_retention(configuration, run)
    gym = configuration["env"]["nemo_gym"]
    gym.update(
        uv_venv_dir=str(gym_root),
        uv_cache_dir=str(campaign / "dependency_cache"),
        nemo_gym_log_dir=str(run / "logs/gym"),
    )
    configure_capture_storage(gym["token_id_capture"], run)
    if configuration.get("token_capture", {}).get("enabled", False):
        configuration["token_capture"]["capture_dir"] = str(
            run / "canonical_token_capture"
        )
    job_id = os.environ.get("JOB_ID") or os.environ.get("TORCHELASTIC_RUN_ID", "0")
    agent = gym["vision2code_agent"]["responses_api_agents"]["swe_agents"]
    agent["local_harness_path"] = f"/tmp/vision2code-rl-{job_id}/harness.json"
    effective_gym = run / "gym_effective.yaml"
    write(effective_gym, {"vision2code_agent": gym["vision2code_agent"]})
    gym["shards"][0]["config_paths"][1] = str(effective_gym)

    dependencies = Path(
        os.environ.get("V2C_RL_DEPENDENCIES") or os.environ["SVG_RL_DEPENDENCIES"]
    )
    helpers = (
        dependencies
        / "Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/datasets"
    )
    subprocess.run(["make", "-C", str(helpers)], check=True)
    write(run / "effective_config.json", configuration)

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    from torchdata.stateful_dataloader import StatefulDataLoader

    from nemo_rl.algorithms.single_controller import SingleControllerActor
    from nemo_rl.algorithms.single_controller_utils import (
        MasterConfig,
        setup_single_controller,
    )
    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.data.collate_fn import rl_collate_fn
    from nemo_rl.data.utils import setup_response_data
    from nemo_rl.data_plane.factory import maybe_configure_data_plane_env
    from nemo_rl.environments.nemo_gym import setup_nemo_gym_config
    from nemo_rl.environments.utils import shutdown_environments
    from nemo_rl.models.generation import configure_generation_config
    from vision2code_agentic_rl.config import LogprobGuardConfig
    from vision2code_agentic_rl.training.callbacks import AsyncLogprobGuard
    from vision2code_agentic_rl.training.recipe import qualify_reward_services
    from vision2code_agentic_rl.training.rl_validation import Vision2CodeValidation

    config = MasterConfig.model_validate(configuration)
    processor = get_tokenizer(config.policy["tokenizer"], get_processor=True)
    tokenizer = processor.tokenizer
    config.policy["generation"] = configure_generation_config(
        config.policy["generation"], tokenizer
    )
    setup_nemo_gym_config(config, tokenizer)
    validation_path = Path(config.data["validation"]["data_path"])
    if (
        hashlib.sha256(validation_path.read_bytes()).hexdigest()
        != settings["validation"]["sha256"]
    ):
        raise ValueError("Frozen evaluation data changed before launch")
    _, validation_dataset = setup_response_data(
        processor, config.data, env_configs=None
    )
    validation_loader = StatefulDataLoader(
        validation_dataset,
        batch_size=config.grpo.val_batch_size,
        shuffle=False,
        collate_fn=rl_collate_fn,
        drop_last=False,
        num_workers=0,
    )
    validation = Vision2CodeValidation(
        validation_loader, tokenizer, processor, config, run, validation_path
    )
    maybe_configure_data_plane_env(config.data_plane)
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().endswith("_TOKEN")
        and not any(
            part in key.upper()
            for part in ["SECRET", "PASSWORD", "API_KEY", "PRIVATE_KEY", "CREDENTIAL"]
        )
    }
    ray.init(
        address=args.ray_address,
        log_to_driver=True,
        runtime_env={"env_vars": environment},
    )
    expected_nodes = configuration["cluster"]["num_nodes"]
    expected_gpus = configuration["cluster"]["gpus_per_node"]
    node_deadline = time.monotonic() + 180
    nodes = [node for node in ray.nodes() if node["Alive"]]
    while not (
        len(nodes) == expected_nodes
        and all(node["Resources"].get("GPU") == expected_gpus for node in nodes)
    ):
        if time.monotonic() >= node_deadline:
            break
        time.sleep(2)
        nodes = [node for node in ray.nodes() if node["Alive"]]
    assert len(nodes) == expected_nodes and all(
        node["Resources"].get("GPU") == expected_gpus for node in nodes
    ), (
        f"Expected {expected_nodes}x{expected_gpus} Ray GPUs, got {len(nodes)} alive nodes"
    )
    guard = AsyncLogprobGuard(
        run / "logprob_diagnostics",
        LogprobGuardConfig(),
        tokenizer,
        anomaly_policy=configuration["svg_logprob_anomaly_policy"],
        expected_rows=settings["prompts_per_step"] * settings["rollouts_per_prompt"],
    )
    if resume is not None:
        guard.consecutive_anomalous_steps = resume.consecutive_anomalous_steps
    actor_args, timing = setup_single_controller(
        config,
        tokenizer,
        processor=processor,
        logprob_validation_callback=guard,
        step_validation_callback=validation,
    )
    if warm is not None:
        seed_warm_start_state(actor_args, warm, run)
        from vision2code_agentic_rl.training.rl_warmstart_data import (
            restore_warm_start_data,
        )

        restore_warm_start_data(actor_args, warm, configuration, run)
    if resume is None:
        if actor_args.last_checkpoint_path is not None:
            raise ValueError(
                "Fresh RL must not restore an unrelated optimizer checkpoint"
            )
    elif (
        actor_args.last_checkpoint_path is None
        or Path(actor_args.last_checkpoint_path) != seeded_checkpoint
        or actor_args.save_state.current_step != resume.source_step
        or actor_args.save_state.trainer_version != resume.source_step
    ):
        raise ValueError(
            "Native resume did not restore the qualified optimizer checkpoint"
        )
    else:
        write(
            run / "native_resume_restored.json",
            dict(
                checkpoint=str(actor_args.last_checkpoint_path),
                step=actor_args.save_state.current_step,
                trainer_version=actor_args.save_state.trainer_version,
                source_task_id=resume.source_task_id,
            ),
        )
    statuses = actor_args.trainer_handle.run_all_workers_single_data(
        "dino_service_status"
    )
    write(run / "learner_services.json", statuses)
    if external_reward is None:
        qualify_reward_services(
            {
                "v2c_dino_service": json.loads(
                    (campaign / "configs/dino_service.json").read_text()
                )
            }
        )
    write(
        run / "ready.json",
        dict(
            time=time.time(),
            gpus=expected_nodes * expected_gpus,
            context=settings["context_tokens"],
            score_centering=configuration["loss_fn"]["score_centering"],
            prompts_per_step=settings["prompts_per_step"],
            rollouts_per_prompt=settings["rollouts_per_prompt"],
            model=config.policy["model_name"],
            **(
                dict(
                    dino_model=settings["dino_model"],
                    reward_config=settings["reward_config"],
                    reward_resolution=[448, 448],
                )
                if external_reward is None
                else dict(external_reward=external_reward)
            ),
            native_prefix=True,
            restored_step=resume.source_step if resume is not None else None,
            input_media_root=settings.get("input_media_root"),
        ),
    )
    try:
        controller = SingleControllerActor.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(), soft=False
            )
        ).remote(
            master_config=config, actor_args=actor_args, setup_timing_metrics=timing
        )
        if warm is not None and warm.training_start_step > 0:
            report = ray.get(
                controller.validate_restored_step.remote(warm.training_start_step)
            )
            publish_warm_start_baseline(campaign, warm, report)
        if (
            resume is not None
            and config.grpo.val_period
            and resume.source_step % config.grpo.val_period == 0
            and not (
                run / "evaluations" / f"step_{resume.source_step:06d}" / "metrics.json"
            ).is_file()
        ):
            report = ray.get(
                controller.validate_restored_step.remote(resume.source_step)
            )
            if report is None or report["step"] != resume.source_step:
                raise ValueError("Restored checkpoint validation did not complete")
            write(
                run / "resumed_pending_validation.json",
                dict(
                    source_task_id=resume.source_task_id,
                    restored_step=resume.source_step,
                    completed=True,
                    validation_sha256=report["validation_sha256"],
                ),
            )
        result = ray.get(controller.run.remote())
        write(
            campaign / "rl_completed.json",
            dict(
                time=time.time(),
                **result,
                checkpoint_directory=configuration["checkpointing"]["checkpoint_dir"],
            ),
        )
    finally:
        shutdown_environments(actor_args.env_handles)
        actor_args.gen_handle.shutdown()
        actor_args.trainer_handle.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
