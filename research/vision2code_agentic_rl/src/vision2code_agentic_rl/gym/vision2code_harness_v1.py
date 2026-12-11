# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NeMo Gym /run adapter for Vision2Code Harness v1 (supports canonical SC capture ledger)."""

import asyncio
from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Literal
import uuid

from fastapi import FastAPI, Request
from nemo_gym.base_resources_server import BaseRunRequest, BaseVerifyResponse
from nemo_gym.base_responses_api_agent import (
    BaseResponsesAPIAgentConfig,
    SimpleResponsesAPIAgent,
)
from nemo_gym.config_types import ModelServerRef
from nemo_gym.openai_utils import NeMoGymResponse
from nemo_gym.responses_converter import split_responses_input_output_items
from nemo_gym.server_utils import get_response_json, raise_for_status
from pydantic import BaseModel, Field

from vision2code_agentic_rl.gym.metrics import append_episode_metrics
from vision2code_agentic_rl.gym.tokens import training_output_from_records
from vision2code_agentic_rl.gym.transport import (
    chat_request,
    checked_response_prefix,
    trajectory_items,
)
from vision2code_agentic_rl.harness.common.workspace import atomic_write
from vision2code_agentic_rl.harness.vision2code_harness_v1.agent import run_episode
from vision2code_agentic_rl.harness.vision2code_harness_v1.backend import UnifiedHarness
from vision2code_agentic_rl.harness.vision2code_harness_v1.config import (
    Vision2CodeConfig,
    load_config,
)
from vision2code_agentic_rl.harness.vision2code_harness_v1.data import (
    prepare_task,
    read_task_prompts,
    resolve_task_prompt,
)
from vision2code_agentic_rl.harness.vision2code_harness_v1.efficiency import (
    restore_images,
)
from vision2code_agentic_rl.harness.vision2code_harness_v1.input_media import (
    media_object_path,
)
from vision2code_agentic_rl.paths import PROJECT_ROOT
from vision2code_agentic_rl.rewards.dino import DinoServiceConfig
from vision2code_agentic_rl.training.rl_reward_config import VisionRewardConfig
from vision2code_agentic_rl.training.three_d_code_reward import (
    ExternalRewardConfig,
    remote_blend_reward,
)
from vision2code.core.store import Store


def training_output_from_episode(episode: dict) -> tuple[list, dict]:
    """Read per-call receipts (including externalized image bytes) in echo-token mode."""
    root = Path(episode["workspace"])
    paths = sorted((root / "completions").glob("*.json"))
    if len(paths) != episode["model_calls"]:
        raise ValueError("Vision2Code completions do not cover every model call")

    def records() -> Iterable[tuple[dict, dict]]:
        for index, path in enumerate(paths, 1):
            if path.stem != f"{index:04d}":
                raise ValueError("Vision2Code completion sequence has a missing call")
            record = restore_images(json.loads(path.read_text()), root)
            yield record["request"], record["response"]

    return training_output_from_records(records())


class InputAsset(BaseModel, extra="forbid"):
    path: Path
    sha256: str = Field(min_length=64, max_length=64)
    size: int | None = Field(default=None, ge=0)


class Vision2CodeRequest(BaseRunRequest):
    sample_id: str
    task_group: str = "vision2code"
    benchmark: str | None = None
    original_id: str | None = None
    input_path: Path
    modality: Literal["image", "video"]
    output: Literal["html", "svg", "threejs", "blender", "pythoncode"]
    task_instruction: str | None = None
    user_prompt: str | None = None
    sampling_seed: int = 20261115
    input_sha256: str | None = None
    allowed_assets: dict[str, InputAsset] = Field(default_factory=dict)
    source_split: Literal["train", "adaptation_dev", "clean_dev", "test"] = "test"
    source_split_group_id: str | None = None


def with_input_media_snapshot(
    body: Vision2CodeRequest, root: Path
) -> Vision2CodeRequest:
    """Resolve SHA-bound inputs from node-local/shared snapshot without mutating records."""
    if body.input_sha256 is None:
        raise ValueError("An input-media snapshot requires the frozen input SHA256")
    input_path = media_object_path(root, Path(body.input_path), body.input_sha256)
    assets = {
        name: asset.model_copy(
            update={"path": media_object_path(root, asset.path, asset.sha256)}
        )
        for name, asset in body.allowed_assets.items()
    }
    return body.model_copy(update={"input_path": input_path, "allowed_assets": assets})


class Vision2CodeResponse(BaseVerifyResponse, extra="allow"):
    episode: dict


class Vision2CodeV1GymConfig(BaseResponsesAPIAgentConfig):
    agent_cls: Literal["Vision2CodeV1Agent"] = "Vision2CodeV1Agent"
    model_server: ModelServerRef
    model: str
    workspace_base: Path
    system_prompt_path: Path = PROJECT_ROOT / "configs/harness/system_prompt.j2"
    task_prompts_path: Path = PROJECT_ROOT / "configs/harness/task_prompts.yaml"
    harness: Vision2CodeConfig
    local_harness_path: Path | None = None
    dino_reward: DinoServiceConfig | None = None
    reward_config: VisionRewardConfig = Field(default_factory=VisionRewardConfig)
    external_reward: ExternalRewardConfig | None = None
    reward_run_id: str | None = None
    input_media_root: Path | None = None

    # Enabled automatically when token_capture / Score Centering (sc) is active.
    use_capture_ledger: bool = False
    concurrency: int = Field(default=32, ge=1)

    @property
    def online_rl(self) -> bool:
        return self.dino_reward is not None or self.external_reward is not None


class Vision2CodeV1GymAgent(SimpleResponsesAPIAgent):
    config: Vision2CodeV1GymConfig

    def setup_webserver(self) -> FastAPI:
        if self.config.local_harness_path is not None:
            local = load_config(self.config.local_harness_path)
            for key in [
                "harness_version",
                "context_tokens",
                "max_output_tokens",
                "max_turn_tokens",
                "thinking",
                "max_model_calls",
                "max_tool_calls",
                "max_renders",
                "wall_seconds",
            ]:
                if getattr(local, key) != getattr(self.config.harness, key):
                    raise ValueError(
                        f"Node-local harness changed rollout budget: {key}"
                    )
            self.config.harness = local
        if self.config.dino_reward is not None:
            from vision2code_agentic_rl.training.rl_reward import validate_reward_config

            validate_reward_config(self.config.dino_reward, self.config.reward_config)
        app = super().setup_webserver()
        app.state.vision2code_semaphore = asyncio.Semaphore(self.config.concurrency)
        return app

    async def responses(self, body: Any) -> None:
        raise NotImplementedError("Use /run with a visual-code task")

    def episode_config(self, body: Vision2CodeRequest) -> Vision2CodeConfig:
        if not self.config.online_rl:
            return self.config.harness
        sampling = body.responses_create_params
        if sampling.temperature is None or sampling.top_p is None:
            raise ValueError("Online RL requires explicit native temperature and top_p")
        return type(self.config.harness).model_validate(
            {
                **self.config.harness.model_dump(),
                "temperature": sampling.temperature,
                "top_p": sampling.top_p,
            }
        )

    def model_request_metadata(
        self, body: Vision2CodeRequest, session_id: str
    ) -> dict[str, str]:
        if not self.config.online_rl:
            return {}
        return {
            "svg_rollout_split": (
                "train" if body.source_split == "train" else "validation"
            ),
            "svg_routing_session": session_id,
        }

    async def end_model_session(self, session_id: str, cookies: Any) -> None:
        if not self.config.online_rl:
            return
        response = await self.server_client.post(
            server_name=self.config.model_server.name,
            url_path="/svg_session_end",
            json={"session_id": session_id},
            cookies=cookies,
        )
        await raise_for_status(response)

    async def run(
        self, request: Request, body: Vision2CodeRequest
    ) -> Vision2CodeResponse:
        if body.task_group == "vision2code" and body.benchmark:
            body = body.model_copy(update={"task_group": body.benchmark})
        if self.config.input_media_root is not None:
            body = with_input_media_snapshot(body, self.config.input_media_root)
        if body.source_split_group_id is None:
            body = body.model_copy(update={"source_split_group_id": body.sample_id})

        ledger_training = (
            self.config.use_capture_ledger and body.source_split == "train"
        )
        if self.config.online_rl:
            if body.capture_rollout_id is None:
                body = body.model_copy(update={"capture_rollout_id": uuid.uuid4().hex})
            identity = (
                body.capture_rollout_id
                if body.source_split == "train"
                else body.sample_id
            )
            seed = int.from_bytes(
                hashlib.sha256(f"{body.sampling_seed}:{identity}".encode()).digest()[
                    :4
                ],
                "big",
            )
            body = body.model_copy(update={"sampling_seed": seed})

        async with request.app.state.vision2code_semaphore:
            root = self.config.workspace_base / (
                hashlib.sha256(body.sample_id.encode()).hexdigest()[:16]
                + "_"
                + uuid.uuid4().hex[:12]
            )
            store = Store(root / "store")
            row = body.model_dump(mode="json")
            prompt = resolve_task_prompt(
                read_task_prompts(self.config.task_prompts_path),
                body.modality,
                body.output,
                body.task_instruction,
            )
            if (
                body.user_prompt is not None
                and body.user_prompt != prompt["user_prompt"]
            ):
                raise ValueError(
                    "user_prompt must match the shared task-class template; use task_instruction for original sample instructions"
                )
            row.update(prompt)
            task, artifact = await asyncio.to_thread(
                prepare_task, row, root, store, self.config.harness
            )
            cookies = request.cookies
            prefix: list[int] = []
            native_contexts: list[dict[str, Any]] = []
            terminal_response_id: str | None = None

            async def call(parameters: dict[str, Any]) -> dict[str, Any]:
                nonlocal cookies, prefix, terminal_response_id
                parameters = dict(parameters)
                parameters["metadata"] = {
                    **parameters.get("metadata", {}),
                    **self.model_request_metadata(body, root.name),
                }
                url_path = "/v1/chat/completions"
                # When use_capture_ledger=True, validation bypasses capture reservation
                # and uses the ordinary serving path, matching NeMo-RL ledger semantics.
                if not self.config.use_capture_ledger or ledger_training:
                    url_path = self.url_path_for_run(url_path, body)
                response = await self.server_client.post(
                    server_name=self.config.model_server.name,
                    url_path=url_path,
                    json=chat_request(
                        parameters,
                        prefix_token_ids=(
                            None if ledger_training else (prefix or None)
                        ),
                    ),
                    cookies=cookies,
                )
                await raise_for_status(response)
                cookies = response.cookies
                result = await get_response_json(response)
                if ledger_training:
                    if (result.get("usage") or {}).get("completion_tokens", 0):
                        response_id = result.get("id")
                        if not isinstance(response_id, str) or not response_id:
                            raise ValueError(
                                "Canonical capture response lacks its envelope ID"
                            )
                        terminal_response_id = response_id
                else:
                    prefix = checked_response_prefix(prefix, result)
                native_contexts.append(
                    {
                        "model_call": len(native_contexts) + 1,
                        "capture_rollout_id": body.capture_rollout_id,
                        "response_id": result.get("id"),
                    }
                )
                return result

            kind = "chart" if body.output == "pythoncode" else body.output
            key = ("video_" if body.modality == "video" else "") + kind
            try:
                episode = await run_episode(
                    root=root / "episode",
                    harness=UnifiedHarness(store, self.config.harness.runtime_profiles),
                    task_ref=task,
                    artifact_ref=artifact,
                    profile=self.config.harness.task_profiles[key],
                    call=call,
                    model=self.config.model,
                    config=self.episode_config(body),
                    prompt_path=self.config.system_prompt_path,
                    seed=body.sampling_seed,
                )
            finally:
                await self.end_model_session(root.name, cookies)

            context_receipt = root / "native_contexts.json"
            context_receipt.write_text(
                json.dumps(
                    {
                        "mode": (
                            "capture_ledger" if ledger_training else "contiguous_prefix"
                        ),
                        "requests": native_contexts,
                    },
                    indent=2,
                )
            )
            episode["native_contexts_path"] = str(context_receipt)
            completions = sorted((root / "episode/completions").glob("*.json"))
            if completions:
                last = restore_images(
                    json.loads(completions[-1].read_text()), root / "episode"
                )
                items = trajectory_items(
                    last["request"]["messages"]
                    + [last["response"]["choices"][0]["message"]]
                )
                inputs, outputs = split_responses_input_output_items(items)
                declarations = last["request"]["tools"]
            else:
                inputs, outputs = body.responses_create_params.input, []
                declarations = []

            reward_value = 0.0
            token_metrics: dict[str, Any] = {}
            if self.config.online_rl:
                if not ledger_training and episode["model_calls"] > 0:
                    outputs, token_metrics = await asyncio.to_thread(
                        training_output_from_episode, episode
                    )
                    episode["token_delivery"] = token_metrics
                if self.config.external_reward is not None:
                    if (
                        body.output != "blender"
                        or body.original_id is None
                        or self.config.reward_run_id is None
                    ):
                        raise ValueError(
                            "3DCodeData reward requires a Blender object ID and a run ID"
                        )
                    score = await remote_blend_reward(
                        episode,
                        self.config.external_reward,
                        object_id=body.original_id,
                        split="train" if body.source_split == "train" else "val",
                        run_id=self.config.reward_run_id,
                    )
                else:
                    from vision2code_agentic_rl.training.rl_reward import (
                        remote_episode_reward,
                    )

                    assert self.config.dino_reward is not None
                    score = await asyncio.to_thread(
                        remote_episode_reward,
                        episode,
                        self.config.dino_reward,
                        self.config.reward_config,
                    )
                reward_value = score["reward"]
                episode["training_reward"] = score
                receipt = dict(
                    sample_id=body.sample_id,
                    task_group=body.task_group,
                    source_split=body.source_split,
                    capture_rollout_id=body.capture_rollout_id,
                    sampling_seed=body.sampling_seed,
                    workspace=episode["workspace"],
                    model_calls=episode["model_calls"],
                    tool_counts=episode["tool_counts"],
                    failure=episode["failure"],
                    score=score,
                    token_delivery=token_metrics,
                )
                atomic_write(
                    Path(episode["workspace"]) / "reward.json",
                    json.dumps(receipt, indent=2).encode(),
                )
                append_episode_metrics(self.config.workspace_base, receipt)

            create_params = (
                body.responses_create_params
                if self.config.online_rl
                else body.responses_create_params.model_copy(update={"input": inputs})
            )
            return Vision2CodeResponse(
                responses_create_params=create_params,
                response=NeMoGymResponse(
                    id="vision2code-" + root.name,
                    created_at=int(time.time()),
                    model=self.config.model,
                    object="response",
                    output=outputs,
                    parallel_tool_calls=False,
                    tool_choice="auto",
                    tools=[
                        {"type": "function", "strict": False, **t["function"]}
                        for t in declarations
                    ],
                ),
                reward=reward_value,
                episode=episode,
                **(
                    {"terminal_response_id": terminal_response_id}
                    if ledger_training
                    else {}
                ),
            )


Vision2CodeGymConfig = Vision2CodeV1GymConfig
Vision2CodeGymAgent = Vision2CodeV1GymAgent


if __name__ == "__main__":
    Vision2CodeV1GymAgent.run_webserver()
