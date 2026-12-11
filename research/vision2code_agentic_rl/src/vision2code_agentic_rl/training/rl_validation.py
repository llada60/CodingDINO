# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
"""Evaluate the frozen balanced visual cohort through the native Gym path."""

import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nemo_rl.algorithms.grpo import validate
from vision2code_agentic_rl.harness.common.workspace import atomic_write
from vision2code_agentic_rl.training.callbacks import exclusive_validation
from vision2code_agentic_rl.gym.metrics import read_episode_metrics


def summarize(rows):
    valid = [row["score"] for row in rows if row["score"]["execution_success"]]
    dino = [score["dino"] for score in valid if "dino" in score]
    summary = dict(
        samples=len(rows),
        valid_submissions=len(valid),
        finish_rate=len(valid) / len(rows),
        reward_mean=statistics.mean(row["score"]["reward"] for row in rows),
        dino_valid_mean=statistics.mean(dino) if dino else None,
        model_calls_mean=statistics.mean(row["model_calls"] for row in rows),
        tool_calls_mean=statistics.mean(
            sum(row["tool_counts"].values()) for row in rows
        ),
    )
    if any("dinov3" in row["score"] for row in rows):
        if any(
            row["score"]["execution_success"] and "dinov3" not in row["score"]
            for row in rows
        ):
            raise ValueError(
                "Every valid mixed-encoder sample requires a DINOv3 measurement"
            )
        measured = [
            row["score"]["dinov3"] for row in rows if row["score"]["execution_success"]
        ]
        if any(value is None or not math.isfinite(value) for value in measured):
            raise ValueError(
                "Every valid mixed-encoder sample requires a DINOv3 measurement"
            )
        summary["dinov3_valid_mean"] = statistics.mean(measured) if measured else None
    for metric in ("chamfer", "uni3d", "uni3d_image"):
        values = [score[metric] for score in valid if score.get(metric) is not None]
        if values:
            summary[f"{metric}_valid_mean"] = statistics.mean(values)
    if any("depth_applied" in row["score"] for row in rows):
        depths = []
        for row in rows:
            score = row["score"]
            if not score["execution_success"]:
                continue
            expected = score["reward_task_type"] in {"threejs", "blender"}
            if score["depth_applied"] != expected:
                raise ValueError(
                    "Depth must be applied exactly to threejs/blender tasks"
                )
            if expected:
                value = score["depth"]
                if value is None or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(
                        "Every valid 3D task requires measured depth agreement"
                    )
                depths.append(value)
            elif score["depth"] is not None:
                raise ValueError("Non-3D tasks must not include a depth measurement")
        summary["depth_scored_submissions"] = len(depths)
        summary["depth_valid_mean"] = statistics.mean(depths) if depths else None
    return summary


@dataclass
class Vision2CodeValidation:
    loader: Any
    tokenizer: Any
    processor: Any
    config: Any
    run_dir: Path
    validation_data: Path

    def __call__(self, generation, environments, logger, step, is_last_step):
        schedule = self.config.grpo
        if step == 0:
            if not schedule.val_at_start:
                return
        elif step % schedule.val_period and not (is_last_step and schedule.val_at_end):
            return
        samples = [
            json.loads(line)
            for line in self.validation_data.read_text().splitlines()
            if line
        ]
        ids = {row["sample_id"] for row in samples}
        if len(ids) != len(samples) or len(samples) != schedule.max_val_samples:
            raise ValueError("Fixed validation identities/count changed")
        folder = self.run_dir / "evaluations" / f"step_{step:06d}"
        folder.mkdir(parents=True, exist_ok=False)

        def receipts():
            return read_episode_metrics(self.run_dir / "rollouts")

        before = {row["workspace"] for row in receipts()}
        with exclusive_validation(environments, folder / "priority.json"):
            metrics, timing = validate(
                generation,
                self.loader,
                self.tokenizer,
                environments,
                step,
                self.config,
                logger=logger,
                processor=self.processor,
            )
            rows = [
                row
                for row in receipts()
                if row["workspace"] not in before and row["source_split"] == "clean_dev"
            ]
            if len(rows) != len(ids) or {row["sample_id"] for row in rows} != ids:
                raise ValueError(
                    "Validation requires exactly one fresh episode for every frozen sample"
                )
            expected = {
                row["sample_id"]: row.get("task_group", "vision2code")
                for row in samples
            }
            if any(
                row.get("task_group", "vision2code") != expected[row["sample_id"]]
                for row in rows
            ):
                raise ValueError("Validation episode task_group identity changed")
            rows.sort(key=lambda row: row["sample_id"])
            summary = summarize(rows)
            if not math.isclose(
                summary["reward_mean"], metrics["accuracy"], abs_tol=1e-6
            ):
                raise ValueError(
                    "Native validation rewards disagree with persisted reward receipts"
                )
            task_groups = {
                name: summarize(
                    [
                        row
                        for row in rows
                        if row.get("task_group", "vision2code") == name
                    ]
                )
                for name in sorted(
                    {row.get("task_group", "vision2code") for row in samples}
                )
            }
            report = dict(
                step=step,
                validation_sha256=hashlib.sha256(
                    self.validation_data.read_bytes()
                ).hexdigest(),
                **summary,
                task_groups=task_groups,
                metrics=metrics,
                timing=timing,
                results=rows,
            )
            atomic_write(folder / "metrics.json", json.dumps(report, indent=2).encode())
            scalars = {
                key: value for key, value in summary.items() if value is not None
            }
            for name, values in task_groups.items():
                scalars.update(
                    {
                        f"{name}/{key}": value
                        for key, value in values.items()
                        if value is not None
                    }
                )
            logger.log_metrics(scalars, step=step, prefix="validation")
        if step == 0 and self.config.vision2code_rl.get(
            "retain_best_and_latest", False
        ):
            if self.config.vision2code_rl.get("best_warm_start_manifest"):
                from vision2code_agentic_rl.training.rl_warmstart import (
                    load_best_warm_start,
                    publish_warm_start_baseline,
                )

                warm = load_best_warm_start(
                    self.run_dir.parent, self.config.model_dump()
                )
                if warm is None or warm.training_start_step != 0:
                    raise ValueError(
                        "Initial validation must select the actual fresh-fork policy"
                    )
                publish_warm_start_baseline(self.run_dir.parent, warm, report)
            else:
                from vision2code_agentic_rl.training.rl_retention import retain

                retain(self.run_dir.parent, report, self.config.policy["model_name"])
        return report
