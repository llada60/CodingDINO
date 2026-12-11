# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime environment binding and compiler cache isolation for Vision2Code RL."""

import json
import os
import shutil
from pathlib import Path

from vision2code_agentic_rl.config import ExperimentConfig
from vision2code_agentic_rl.paths import PROJECT_ROOT


def register_adaptive_model_component(component_root: Path) -> Path:
    """Register a complete owned Gym model directory with the native install marker."""
    from nemo_gym import PARENT_DIR

    native = PARENT_DIR / "responses_api_models/vllm_model"
    destination = component_root / "responses_api_models/vllm_model"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("app.py", "client.py", "__init__.py", "pyproject.toml"):
        shutil.copyfile(native / name, destination / name)
    shutil.copyfile(
        PROJECT_ROOT / "src/vision2code_agentic_rl/inference/gym_model.py",
        destination / "gym_model.py",
    )
    return destination


def compile_cache_environment(
    root: Path, *, local_task_id: int | None = None
) -> dict[str, str]:
    """Give an owned runtime its own compiler outputs and autotuning caches."""
    allowed = ExperimentConfig().task_storage_root.resolve()
    if local_task_id is not None:
        if local_task_id < 0:
            raise ValueError("Local compilation requires a checked task ID")
        allowed = Path(f"/tmp/v2c-compile-{local_task_id}")
    if not root.resolve().is_relative_to(allowed):
        raise ValueError("Compiler caches must stay inside this task's budget")
    return {
        key: str(root / folder)
        for key, folder in {
            "CUDA_CACHE_PATH": "cuda",
            "TRITON_CACHE_DIR": "triton",
            "VLLM_CACHE_ROOT": "vllm",
            "FLASHINFER_WORKSPACE_BASE": "flashinfer",
            "DG_JIT_CACHE_DIR": "deep_gemm",
            "TORCHINDUCTOR_CACHE_DIR": "inductor",
            "PYTORCH_KERNEL_CACHE_PATH": "torch_kernels",
        }.items()
    }


def bind_runtime(
    root: Path, *, expected_gpus: int, component_root: Path | None = None
) -> Path:
    """Register per-backend interpreters in ACTOR_ENVIRONMENT_REGISTRY without mutating base venv."""
    bootstrap = root.parent / "bootstrap"
    fast_inference = (bootstrap / "fast_runtime_versions.json").is_file()
    inference_environment = root / ("vllm_fast" if fast_inference else "vllm")
    fast_training = (bootstrap / "mcore_fast_runtime_versions.json").is_file()
    training_environment = root / ("mcore_fast" if fast_training else "mcore")
    records = []
    for prefix, filename in (
        (
            "fast_" if fast_inference else "",
            "fast_runtime_versions.json" if fast_inference else "runtime_versions.json",
        ),
        (
            "mcore_fast_" if fast_training else "mcore_",
            "mcore_fast_runtime_versions.json"
            if fast_training
            else "mcore_runtime_versions.json",
        ),
    ):
        before = json.loads((bootstrap / f"base_torch_{prefix}before.json").read_text())
        after = json.loads((bootstrap / f"base_torch_{prefix}after.json").read_text())
        if before != after:
            raise ValueError("Bootstrap changed the existing Torch environment")
        record = json.loads((bootstrap / filename).read_text())
        if record["cuda_kernel_test"] != "passed":
            raise ValueError("Runtime has not passed its allocated H800 kernel test")
        records.append(record)
    if records[0]["visible_gpus"] != expected_gpus:
        raise ValueError(
            f"Inference runtime verified {records[0]['visible_gpus']} GPUs; "
            f"the experiment allocates {expected_gpus} per node"
        )
    for field in ("python", "torch", "cuda"):
        if records[0][field] != records[1][field]:
            raise ValueError(f"Training/inference runtime {field} versions differ")

    base_python_bin = (training_environment / "bin/python").resolve().parent
    if not (base_python_bin / "python3-config").is_file():
        raise FileNotFoundError(base_python_bin / "python3-config")
    os.environ["PATH"] = os.pathsep.join(
        [
            str(training_environment / "bin"),
            str(base_python_bin),
            os.environ["PATH"],
        ]
    )

    cairo_root = (
        Path(os.environ["V2C_CAIRO_ROOT"])
        if "V2C_CAIRO_ROOT" in os.environ
        else root / "cairo"
    )
    if (cairo_root / "lib").is_dir():
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(cairo_root / "lib"), os.environ.get("LD_LIBRARY_PATH", "")]
        ).strip(os.pathsep)
        if (cairo_root / "fonts.conf").is_file():
            os.environ["FONTCONFIG_FILE"] = str(cairo_root / "fonts.conf")
            os.environ["FONTCONFIG_PATH"] = str(cairo_root)

    packages = training_environment / "lib/python3.13/site-packages"
    inference_packages = inference_environment / "lib/python3.13/site-packages"
    os.environ["SVG_LEARNER_PACKAGES"] = str(packages)
    os.environ["V2C_LEARNER_PACKAGES"] = str(packages)
    os.environ["SVG_INFERENCE_PACKAGES"] = str(inference_packages)
    os.environ["V2C_INFERENCE_PACKAGES"] = str(inference_packages)
    cudnn = packages / "nvidia/cudnn"
    if (cudnn / "lib").is_dir():
        os.environ["CUDNN_HOME"] = str(cudnn)
        os.environ["CUDNN_PATH"] = str(cudnn)
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            [
                str(packages / "z3/lib"),
                str(cudnn / "lib"),
                os.environ.get("LD_LIBRARY_PATH", ""),
            ]
        ).strip(os.pathsep)

    from nemo_rl.distributed.actor_environments import ACTOR_ENVIRONMENTS
    from nemo_rl.distributed.ray_actor_environment_registry import (
        ACTOR_ENVIRONMENT_REGISTRY,
    )

    for actor, extras in ACTOR_ENVIRONMENTS.items():
        required = set(extras or ())
        if required <= {"mcore", "nemo_gym"} and "mcore" in required:
            environment = training_environment
        elif required <= {"vllm", "nemo_gym"} and required:
            environment = inference_environment
        else:
            continue
        interpreter = environment / "bin/python"
        if not interpreter.is_file():
            raise FileNotFoundError(interpreter)
        ACTOR_ENVIRONMENT_REGISTRY[actor] = str(interpreter)

    learner_python = str(training_environment / "bin/python")
    vllm_python = str(inference_environment / "bin/python")
    ACTOR_ENVIRONMENT_REGISTRY[
        "vision2code_agentic_rl.training.worker.LearnerWorker"
    ] = learner_python
    ACTOR_ENVIRONMENT_REGISTRY[
        "vision2code_agentic_rl.training.selected_checkpoint_export_worker.SelectedCheckpointExportWorker"
    ] = learner_python
    ACTOR_ENVIRONMENT_REGISTRY[
        "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
    ] = learner_python
    ACTOR_ENVIRONMENT_REGISTRY[
        "nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker"
    ] = vllm_python
    ACTOR_ENVIRONMENT_REGISTRY[
        "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker"
    ] = vllm_python

    gym_root = component_root if component_root is not None else root / "gym_components"
    gym_root.mkdir(parents=True, exist_ok=True)
    extra_roots = [
        str(gym_root.resolve()),
        *filter(None, os.environ.get("NEMO_GYM_EXTRA_ROOTS", "").split(os.pathsep)),
    ]
    os.environ["NEMO_GYM_EXTRA_ROOTS"] = os.pathsep.join(dict.fromkeys(extra_roots))
    vllm_model_link = gym_root / "responses_api_models/vllm_model/.venv"
    vllm_model_link.parent.mkdir(parents=True, exist_ok=True)
    try:
        vllm_model_link.symlink_to(inference_environment, target_is_directory=True)
    except FileExistsError:
        if (
            not vllm_model_link.is_symlink()
            or vllm_model_link.resolve() != inference_environment.resolve()
        ):
            raise ValueError(
                f"Unexpected existing Gym runtime: {vllm_model_link}"
            ) from None
    return gym_root
