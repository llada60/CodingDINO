# SPDX-License-Identifier: Apache-2.0
"""Submit a rendered Blender scene to the remote 3DCodeData reward server."""

import json
from pathlib import Path
from typing import Annotated, Literal

import aiohttp
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    model_validator,
)


class MetricWeights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    executability: Annotated[FiniteFloat, Field(ge=0)]
    chamfer: Annotated[FiniteFloat, Field(ge=0)]
    dinov3: Annotated[FiniteFloat, Field(ge=0)]
    uni3d: Annotated[FiniteFloat, Field(ge=0)]
    uni3d_image: Annotated[FiniteFloat, Field(ge=0)]

    @model_validator(mode="after")
    def require_positive_weight(self) -> "MetricWeights":
        if sum(self.model_dump().values()) <= 0:
            raise ValueError("At least one reward metric must have positive weight")
        return self


class ExternalRewardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server_url: AnyHttpUrl
    request_timeout: Annotated[FiniteFloat, Field(gt=0)]
    chamfer_normalization: Literal["rms_radius", "max_radius"]
    chamfer_temperature: Annotated[FiniteFloat, Field(gt=0)]
    metric_weights: MetricWeights


class ScoreResponse(BaseModel):
    reward: FiniteFloat
    status: Literal["scored", "execution_error", "invalid_geometry", "timeout"]
    executability: Literal[0, 1]
    chamfer: FiniteFloat | None
    dinov3: FiniteFloat | None
    uni3d: FiniteFloat | None
    uni3d_image: FiniteFloat | None


async def qualify_reward_server(config: ExternalRewardConfig) -> None:
    # OPTIONS is not implemented by FastAPI routes by default. A 405
    # advertising POST proves the expected route exists without running a job.
    url = f"{str(config.server_url).rstrip('/')}/score-blend"
    timeout = aiohttp.ClientTimeout(total=min(config.request_timeout, 10))
    async with aiohttp.ClientSession(timeout=timeout) as client:
        async with client.options(url, allow_redirects=False) as response:
            methods = {
                method.strip()
                for method in response.headers.get("Allow", "").split(",")
            }
            if response.status != 405 or "POST" not in methods:
                raise RuntimeError(
                    f"Remote reward server does not advertise POST {url}: HTTP {response.status}"
                )


async def remote_blend_reward(
    episode: dict,
    config: ExternalRewardConfig,
    *,
    object_id: str,
    split: str,
    run_id: str,
) -> dict:
    from vision2code.core.store import Store
    from vision2code.core.types import Blob, Result

    if episode.get("submission_mode") != "agent_finish" or not episode.get(
        "submitted_ref"
    ):
        return dict(status="not_submitted", reward=0.0, execution_success=False)
    store = Store(Path(episode["store"]))
    render = store.json(Blob.model_validate(episode["last_render"]), Result)
    execution = store.json(
        Blob.model_validate(render.extensions["execution_ref"]), Result
    )
    submitted = episode["submitted_ref"]
    if (
        render.status != "ok"
        or execution.status != "ok"
        or render.artifact_ref.model_dump() != submitted
        or execution.artifact_ref.model_dump() != submitted
    ):
        raise ValueError(
            "The rendered Blender scene does not match the final submission"
        )
    scene = store.path(execution.artifacts["scene.blend"])
    return await score_blend(
        scene, config, object_id=object_id, split=split, run_id=run_id
    )


async def score_blend(
    scene: Path,
    config: ExternalRewardConfig,
    *,
    object_id: str,
    split: str,
    run_id: str,
) -> dict:
    metadata = dict(
        object_id=object_id,
        split=split,
        run_id=run_id,
        metric_weights=config.metric_weights.model_dump(),
        chamfer_normalization=config.chamfer_normalization,
        chamfer_temperature=config.chamfer_temperature,
    )
    timeout = aiohttp.ClientTimeout(total=config.request_timeout)
    url = f"{str(config.server_url).rstrip('/')}/score-blend"
    async with aiohttp.ClientSession(timeout=timeout) as client:
        with scene.open("rb") as source:
            form = aiohttp.FormData()
            form.add_field(
                "metadata", json.dumps(metadata), content_type="application/json"
            )
            form.add_field(
                "scene",
                source,
                filename="scene.blend",
                content_type="application/octet-stream",
            )
            async with client.post(url, data=form, allow_redirects=False) as response:
                response.raise_for_status()
                result = ScoreResponse.model_validate(await response.json())
    if result.status == "scored":
        if result.executability != 1 or any(
            weight > 0 and getattr(result, metric) is None
            for metric, weight in config.metric_weights.model_dump().items()
        ):
            raise ValueError(
                "Reward server omitted a required metric for a scored scene"
            )
    elif result.executability != 0 or result.reward != 0:
        raise ValueError("An invalid scene must have zero reward")
    return result.model_dump() | {"execution_success": result.executability == 1}
