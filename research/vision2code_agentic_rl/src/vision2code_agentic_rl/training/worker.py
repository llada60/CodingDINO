# SPDX-License-Identifier: Apache-2.0
"""Native FP32/FP64-TP Megatron learner with colocated DINOv2 / DINOv3 / Depth sidecars."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import ray
import torch

from nemo_rl.models.policy.workers.megatron_policy_worker import (
    MegatronPolicyWorkerImpl,
)
from vision2code_agentic_rl.paths import PROJECT_ROOT, REPO_ROOT
from vision2code_agentic_rl.rewards.dino import DinoServiceConfig
from vision2code_agentic_rl.training.fp32_reduction import install_fp32_tp_reduction


class AlignedMegatronWorkerImpl(MegatronPolicyWorkerImpl):
    """Shared trained math, independent of auxiliary visual reward services."""

    def __init__(self, *args: Any, **kwargs: Any):
        alignment = os.environ.get("SVG_LOGPROB_ALIGNMENT", "legacy")
        if alignment not in {"legacy", "bf16_v1"}:
            raise ValueError(f"Unknown logprob alignment: {alignment}")
        self.logprob_alignment = alignment
        if alignment == "bf16_v1":
            from vision2code_agentic_rl.numerics.learner import install_learner_math

            install_learner_math()
        super().__init__(*args, **kwargs)
        if alignment == "bf16_v1":
            from vision2code_agentic_rl.numerics.learner import configure_learner_model

            configure_learner_model(self.model)
        self.tp_reduce_dtype = (
            torch.float64 if alignment == "bf16_v1" else torch.float32
        )
        install_fp32_tp_reduction(reduction_dtype=self.tp_reduce_dtype)

    def _build_refit_conversion_tasks(self) -> list:
        tasks = super()._build_refit_conversion_tasks()
        if self.logprob_alignment == "bf16_v1":
            from vision2code_agentic_rl.training.refit_norm import (
                preserve_gdn_norm_refit,
            )

            tasks = preserve_gdn_norm_refit(tasks)
        return tasks


@ray.remote
class LearnerWorker(AlignedMegatronWorkerImpl):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.dino_service: subprocess.Popen | None = None
        self.dino_service_log = None
        settings_path = os.environ.get("V2C_DINO_SERVICE_CONFIG") or os.environ.get(
            "SVG_DINO_SERVICE_CONFIG"
        )
        if settings_path is None:
            print(
                "VISUAL_LEARNER " + json.dumps(self.dino_service_status()), flush=True
            )
            return
        settings = DinoServiceConfig.model_validate_json(
            Path(settings_path).read_text()
        )
        if self.rank in settings.all_service_ranks:
            device = torch.cuda.current_device()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(device)
            if free < settings.learner_reserved_bytes:
                raise RuntimeError(
                    "Learner has insufficient space for the reserved visual reward service"
                )
            torch.cuda.set_per_process_memory_fraction(
                (total - settings.learner_reserved_bytes) / total, device
            )
            settings.endpoint_dir.mkdir(parents=True, exist_ok=True)
            self.dino_service_log = (
                settings.endpoint_dir / f"rank_{self.rank}.log"
            ).open("x")
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join(
                [
                    str(PROJECT_ROOT / "src"),
                    str(REPO_ROOT),
                    env.get("PYTHONPATH", ""),
                ]
            )
            python_exe = os.environ.get("V2C_REWARD_PYTHON") or sys.executable
            self.dino_service = subprocess.Popen(
                [
                    python_exe,
                    "-u",
                    "-m",
                    "vision2code_agentic_rl.rewards.serve_reward",
                    "--config",
                    str(settings_path),
                    "--device",
                    f"cuda:{device}",
                    "--rank",
                    str(self.rank),
                    "--parent-pid",
                    str(os.getpid()),
                ],
                stdout=self.dino_service_log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        print("VISUAL_LEARNER " + json.dumps(self.dino_service_status()), flush=True)

    def dino_service_status(self) -> dict:
        return dict(
            rank=self.rank,
            tp_reduce_dtype=str(self.tp_reduce_dtype).removeprefix("torch."),
            logprob_alignment=self.logprob_alignment,
            optimizer_present=self.optimizer is not None,
            head_dtypes=[
                str(layer.weight.dtype).removeprefix("torch.")
                for name, layer in self.model.named_modules()
                if name.endswith("output_layer")
                and type(layer).__name__ == "ColumnParallelLinear"
            ],
            vision_recompute=[
                layer.config.recompute_granularity
                for name, layer in self.model.named_modules()
                if name.endswith("vision_model")
            ],
            dino_pid=self.dino_service.pid if self.dino_service else None,
            dino_exit_code=self.dino_service.poll() if self.dino_service else None,
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),
            device_total=torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).total_memory,
        )
