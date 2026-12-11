# SPDX-License-Identifier: Apache-2.0
"""Check batch recovery without rerunning completed or losing concurrent samples."""

import asyncio
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from vision2code_agentic_rl.inference import run_inference as runner


@pytest.fixture
def batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    inputs = tmp_path / "inputs.jsonl"
    inputs.write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_id": name,
                    "input_path": "target.png",
                    "output": "blender",
                    "user_prompt": "Recreate the target",
                }
            )
            for name in ("first", "second")
        )
    )
    args = runner.build_parser().parse_args(
        [
            "--input-jsonl",
            str(inputs),
            "--output",
            str(tmp_path / "run"),
            "--concurrency",
            "2",
        ]
    )
    monkeypatch.setattr(
        runner,
        "load_config",
        lambda _: SimpleNamespace(
            runtime_profiles={},
            task_profiles={"blender": "blender"},
        ),
    )
    monkeypatch.setattr(runner, "read_task_prompts", lambda _: {})
    monkeypatch.setattr(runner, "prepare_task", lambda *a: (None, None))
    episode = {
        "submitted_ref": None,
        "failure": "tool_budget_exhausted",
        "model_calls": 1,
        "tool_counts": {},
    }

    async def finish(**kwargs):
        root = kwargs["root"]
        root.mkdir(parents=True, exist_ok=False)
        (root / "episode.json").write_text(json.dumps(episode))
        return episode

    generate = AsyncMock(side_effect=finish)
    monkeypatch.setattr(runner, "run_episode", generate)
    return args, episode, generate


def test_retry_preserves_interrupted_workspace(batch):
    args, _, generate = batch
    sample = args.output / "samples/first"
    (sample / "episode").mkdir(parents=True)
    (sample / "episode/events.jsonl").write_text("interrupted trace\n")
    (sample / "store").mkdir()
    (sample / "store/evidence").write_bytes(b"old store")

    results = asyncio.run(runner.run_inference(args))

    assert len(results) == 2
    assert generate.await_count == 2
    archived = list((args.output / "samples/.interrupted/first").iterdir())
    assert len(archived) == 1
    assert (archived[0] / "episode/events.jsonl").read_text() == "interrupted trace\n"
    assert (archived[0] / "store/evidence").read_bytes() == b"old store"
    assert (sample / "result.json").is_file()
    asyncio.run(runner.run_inference(args))
    assert generate.await_count == 2


def test_recover_completed_episode_without_another_model_call(batch):
    args, episode, generate = batch
    root = args.output / "samples/first/episode"
    root.mkdir(parents=True)
    (root / "episode.json").write_text(json.dumps(episode))

    results = asyncio.run(runner.run_inference(args))

    assert len(results) == 2
    assert generate.await_count == 1
    assert (root.parent / "result.json").is_file()
    assert not (args.output / "samples/.interrupted").exists()


def test_sample_error_does_not_cancel_other_samples(batch):
    args, episode, generate = batch

    async def fail_or_finish(**kwargs):
        root = kwargs["root"]
        if root.parent.name == "first":
            raise RuntimeError("transport failed")
        await asyncio.sleep(0.02)
        root.mkdir(parents=True)
        return episode

    generate.side_effect = fail_or_finish
    with pytest.raises(ExceptionGroup, match="completed samples are saved") as error:
        asyncio.run(runner.run_inference(args))

    assert len(error.value.exceptions) == 1
    assert error.value.exceptions[0].__notes__ == ["sample_id: first"]
    assert (args.output / "samples/second/result.json").is_file()
    assert not (args.output / "samples/first/result.json").exists()


def test_concurrent_run_cannot_archive_active_samples(batch):
    args, _, generate = batch
    active = args.output / "samples/first/episode"
    active.mkdir(parents=True)
    with (args.output.parent / f".{args.output.name}.inference.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already running"):
            asyncio.run(runner.run_inference(args))
    assert active.is_dir()
    assert not (args.output / "samples/.interrupted").exists()
    generate.assert_not_called()
    assert len(asyncio.run(runner.run_inference(args))) == 2
