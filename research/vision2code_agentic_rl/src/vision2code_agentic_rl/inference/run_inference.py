# SPDX-License-Identifier: Apache-2.0
"""Standalone single-sample and batch JSONL inference runner for Vision2Code Harness v1."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import aiohttp

from vision2code_agentic_rl.harness.common.completion_http import request_completion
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
from vision2code_agentic_rl.paths import PROJECT_ROOT
from vision2code.core.store import Store
from vision2code.core.types import Artifact, Blob, Result

VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv", ".avi"}


def _infer_modality(path: Path, explicit: str | None) -> str:
    if explicit is not None:
        return explicit
    return "video" if path.suffix.lower() in VIDEO_SUFFIXES else "image"


def _normalize_output_kind(task: str) -> str:
    return "pythoncode" if task == "chart" else task


def _build_single_row(
    *,
    input_path: Path,
    task: str,
    modality: str | None,
    instruction: str | None,
    prompts: dict[str, str],
    sample_id: str | None,
) -> dict[str, Any]:
    resolved_path = input_path.resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Input file not found: {resolved_path}")
    mod = _infer_modality(resolved_path, modality)
    output_kind = _normalize_output_kind(task)
    prompt = resolve_task_prompt(prompts, mod, output_kind, instruction)
    return {
        "sample_id": sample_id or resolved_path.stem,
        "task_group": prompt["task_class"],
        "input_path": str(resolved_path),
        "modality": mod,
        "output": output_kind,
        **prompt,
    }


def _export_submitted_outputs(
    episode: dict[str, Any], store: Store, out_dir: Path
) -> dict[str, Any]:
    """Materialize the submitted code file(s) and final rendered PNG(s) for user inspection."""
    submitted = episode.get("submitted_ref")
    if not submitted:
        return {"submitted": False}
    export_dir = out_dir / "submitted"
    export_dir.mkdir(parents=True, exist_ok=True)
    artifact: Artifact = store.json(Blob.model_validate(submitted), Artifact)
    code_files: list[str] = []
    for rel_name, blob in artifact.files.items():
        dest = export_dir / rel_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(store.read(blob))
        code_files.append(str(dest))

    rendered_files: list[str] = []
    if episode.get("last_render"):
        render_res: Result = store.json(
            Blob.model_validate(episode["last_render"]), Result
        )
        for idx, img in enumerate(render_res.images):
            suffix = f"_{idx:03d}.png" if len(render_res.images) > 1 else ".png"
            dest = export_dir / f"rendered{suffix}"
            dest.write_bytes(store.read(img.blob))
            rendered_files.append(str(dest))

    return {
        "submitted": True,
        "entrypoint": artifact.entrypoint,
        "code_files": code_files,
        "rendered_files": rendered_files,
    }


async def run_inference(args: argparse.Namespace) -> list[dict[str, Any]]:
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock beside the output so archiving a single-sample attempt
    # cannot move it and allow another process to acquire a different inode.
    with (output.parent / f".{output.name}.inference.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Inference is already running for {output}") from None
        return await _run_inference(args)


async def _run_inference(args: argparse.Namespace) -> list[dict[str, Any]]:
    from nemo_gym.global_config import (
        GlobalConfigDictParserConfig,
        set_global_config_dict,
    )

    set_global_config_dict(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )

    config: Vision2CodeConfig = load_config(args.config)
    if args.thinking is not None:
        enable_thinking = args.thinking != "none"
        config = config.model_copy(
            update={
                "thinking": enable_thinking,
                "qwen_reasoning_effort": args.thinking if enable_thinking else None,
            }
        )
    if args.context_tokens is not None:
        config = config.model_copy(
            update={
                "context_tokens": args.context_tokens,
                "max_output_tokens": args.context_tokens,
            }
        )

    prompts = read_task_prompts(args.task_prompts)
    if args.input_jsonl is not None:
        raw_rows = [
            json.loads(line)
            for line in args.input_jsonl.read_text().splitlines()
            if line.strip()
        ]
        rows = []
        for idx, raw in enumerate(raw_rows):
            out_kind = _normalize_output_kind(raw.get("output") or raw["task"])
            mod = _infer_modality(Path(raw["input_path"]), raw.get("modality"))
            if "user_prompt" not in raw:
                prompt_info = resolve_task_prompt(
                    prompts, mod, out_kind, raw.get("task_instruction")
                )
            else:
                prompt_info = {}
            rows.append(
                {
                    **raw,
                    **prompt_info,
                    "sample_id": raw.get("sample_id", f"sample_{idx:04d}"),
                    "modality": mod,
                    "output": out_kind,
                }
            )
    else:
        rows = [
            _build_single_row(
                input_path=args.input,
                task=args.task,
                modality=args.modality,
                instruction=args.instruction,
                prompts=prompts,
                sample_id=args.sample_id,
            )
        ]

    args.output.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(args.concurrency)
    render_semaphore = asyncio.Semaphore(args.render_concurrency)

    class BoundedHarness(UnifiedHarness):
        async def execute(self, *a: Any, **kw: Any) -> Any:
            async with render_semaphore:
                return await super().execute(*a, **kw)

        async def render(self, *a: Any, **kw: Any) -> Any:
            async with render_semaphore:
                return await super().render(*a, **kw)

    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=300),
        trust_env=False,
    ) as session:

        async def _run_one(row: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                sample_dir = (
                    args.output
                    if args.input_jsonl is None
                    else args.output / "samples" / row["sample_id"]
                )
                receipt_path = sample_dir / "result.json"
                if receipt_path.is_file():
                    return json.loads(receipt_path.read_text())

                episode_path = sample_dir / "episode" / "episode.json"
                saved_episode = (
                    json.loads(episode_path.read_text())
                    if episode_path.is_file()
                    else None
                )
                if saved_episode is None and (sample_dir / "episode").exists():
                    # Episodes cannot resume their agent state. Keep the interrupted
                    # attempt for inspection and retry with a fresh workspace/store.
                    archive = (
                        sample_dir.parent
                        / ".interrupted"
                        / sample_dir.name
                        / uuid4().hex
                    )
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    sample_dir.rename(archive)
                    print(
                        f"Retrying {row['sample_id']}; interrupted attempt: {archive}",
                        flush=True,
                    )
                sample_dir.mkdir(parents=True, exist_ok=True)

                trajectory_id = hashlib.sha256(
                    f"{sample_dir.resolve()}:{row['sample_id']}".encode()
                ).hexdigest()
                call_idx = 0

                async def call(payload: dict[str, Any]) -> dict[str, Any]:
                    nonlocal call_idx
                    call_idx += 1
                    headers = {
                        "X-Trajectory-ID": trajectory_id,
                        "X-Request-ID": f"{trajectory_id}:{call_idx}",
                    }
                    return await request_completion(
                        session,
                        args.endpoint,
                        payload,
                        headers=headers,
                        server_context_budget=(config.context_budget_source == "vllm"),
                    )

                store = Store(sample_dir / "store")
                if saved_episode is not None:
                    episode = saved_episode
                else:
                    task_ref, artifact_ref = await asyncio.to_thread(
                        prepare_task, row, sample_dir, store, config
                    )
                    task_type = (
                        "chart" if row["output"] == "pythoncode" else row["output"]
                    )
                    profile_key = (
                        "video_" if row["modality"] == "video" else ""
                    ) + task_type
                    episode = await run_episode(
                        root=sample_dir / "episode",
                        harness=BoundedHarness(store, config.runtime_profiles),
                        task_ref=task_ref,
                        artifact_ref=artifact_ref,
                        profile=config.task_profiles[profile_key],
                        call=call,
                        model=args.model,
                        config=config,
                        prompt_path=args.system_prompt,
                        seed=args.seed,
                    )
                exported = await asyncio.to_thread(
                    _export_submitted_outputs, episode, store, sample_dir
                )
                summary = {
                    "sample_id": row["sample_id"],
                    "modality": row["modality"],
                    "output": row["output"],
                    "model_calls": episode["model_calls"],
                    "tool_counts": episode["tool_counts"],
                    "failure": episode["failure"],
                    **exported,
                    "episode": episode,
                }
                atomic_write(
                    receipt_path,
                    json.dumps(summary, indent=2, ensure_ascii=False).encode(),
                )
                print(
                    json.dumps(
                        {
                            "sample_id": summary["sample_id"],
                            "submitted": summary["submitted"],
                            "model_calls": summary["model_calls"],
                            "output_dir": str(sample_dir),
                        }
                    ),
                    flush=True,
                )
                return summary

        results = await asyncio.gather(
            *(_run_one(r) for r in rows), return_exceptions=True
        )
        failures: list[Exception] = []
        summaries: list[dict[str, Any]] = []
        for row, result in zip(rows, results, strict=True):
            if isinstance(result, Exception):
                result.add_note(f"sample_id: {row['sample_id']}")
                failures.append(result)
            elif isinstance(result, BaseException):
                raise result
            else:
                summaries.append(result)
        if failures:
            raise ExceptionGroup(
                "Inference failed; completed samples are saved for retry", failures
            )
        return summaries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--input", type=Path, help="Path to a single target image or video"
    )
    mode.add_argument(
        "--input-jsonl", type=Path, help="Path to a JSONL file for batch inference"
    )
    parser.add_argument(
        "--task",
        choices=["svg", "html", "threejs", "chart", "pythoncode", "blender"],
        help="Target code domain (required with --input)",
    )
    parser.add_argument(
        "--modality",
        choices=["image", "video"],
        help="Input modality (auto-detected from file suffix if omitted)",
    )
    parser.add_argument(
        "--instruction", type=str, help="Optional extra task instruction"
    )
    parser.add_argument("--sample-id", type=str, help="Optional sample identifier")
    parser.add_argument(
        "--endpoint",
        type=str,
        default="http://127.0.0.1:8000/v1/chat/completions",
        help="OpenAI-compatible /v1/chat/completions endpoint",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen3.5-27B",
        help="Served model name on the endpoint",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/harness/vision2code_harness_v1.yaml",
        help="Harness configuration YAML/JSON",
    )
    parser.add_argument(
        "--system-prompt",
        type=Path,
        default=PROJECT_ROOT / "configs/harness/system_prompt.j2",
    )
    parser.add_argument(
        "--task-prompts",
        type=Path,
        default=PROJECT_ROOT / "configs/harness/task_prompts.yaml",
    )
    parser.add_argument(
        "--thinking",
        choices=["none", "low", "medium", "xhigh"],
        default=None,
        help="Override Qwen reasoning effort (default uses the selected harness config)",
    )
    parser.add_argument(
        "--context-tokens",
        type=int,
        default=None,
        help="Override context token budget (default: 163840)",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--render-concurrency", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.input is not None and args.task is None:
        parser.error("--task is required when --input is specified")
    asyncio.run(run_inference(args))


if __name__ == "__main__":
    main()
