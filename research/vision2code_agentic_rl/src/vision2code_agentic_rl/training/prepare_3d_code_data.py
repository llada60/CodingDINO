# SPDX-License-Identifier: Apache-2.0
"""Convert the frozen 3DCodeData Parquet splits to single-view Gym inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from vision2code_agentic_rl.harness.vision2code_harness_v1.data import (
    read_task_prompts,
    resolve_task_prompt,
)
from vision2code_agentic_rl.paths import PROJECT_ROOT


def build_split(
    parquet: Path,
    staging: Path,
    output: Path,
    *,
    view_index: int,
    seed: int,
    split: str,
) -> dict[str, dict]:
    prompt = resolve_task_prompt(
        read_task_prompts(PROJECT_ROOT / "configs/harness/task_prompts.yaml"),
        "image",
        "blender",
        None,
    )
    records = {}
    for batch in pq.ParquetFile(parquet).iter_batches(
        batch_size=64, columns=["reward_model", "images"]
    ):
        for row in batch.to_pylist():
            object_id = row["reward_model"]["ground_truth"]
            if Path(object_id).name != object_id or object_id in records:
                raise ValueError(
                    f"Invalid or duplicate object ID in {parquet}: {object_id!r}"
                )
            images = row["images"]
            if view_index >= len(images) or not (
                image_bytes := images[view_index]["bytes"]
            ):
                raise ValueError(
                    f"{parquet}: object {object_id!r} has no embedded view {view_index}"
                )
            image = Path("images") / f"{object_id}.png"
            (staging / image).write_bytes(image_bytes)
            records[object_id] = dict(
                sample_id=f"3DCodeData.{object_id}",
                original_id=object_id,
                task_group=prompt["task_class"],
                modality="image",
                output="blender",
                input_path=str(output / image),
                input_sha256=hashlib.sha256(image_bytes).hexdigest(),
                sampling_seed=seed,
                source_split=split,
                source_split_group_id=object_id,
                agent_ref={"type": "responses_api_agents", "name": "vision2code_agent"},
                responses_create_params={
                    "model": "policy",
                    "input": [{"role": "user", "content": prompt["user_prompt"]}],
                },
            )
    return records


def write_split(output: Path, split: str, records: dict[str, dict], **metadata) -> str:
    directory = output / split
    directory.mkdir()
    content = "".join(json.dumps(row) + "\n" for row in records.values()).encode()
    digest = hashlib.sha256(content).hexdigest()
    (directory / f"{split}.jsonl").write_bytes(content)
    manifest = {
        "records": len(records),
        f"{split}_sha256": digest,
        "task_counts": {"img2blender": len(records)},
        **metadata,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument(
        "--view-index",
        type=int,
        required=True,
        help="Zero-based view index in the Parquet images column",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.view_index < 0:
        parser.error("--view-index must be nonnegative")
    output = args.output.absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".3d-code-data-") as work:
        staging = Path(work) / "dataset"
        (staging / "images").mkdir(parents=True)
        options = dict(view_index=args.view_index, seed=args.seed)
        train = build_split(args.train, staging, output, split="train", **options)
        validation = build_split(
            args.validation, staging, output, split="clean_dev", **options
        )
        if not train or not validation or train.keys() & validation.keys():
            raise ValueError(
                "Train and validation must contain nonempty, disjoint object sets"
            )
        train_sha = write_split(staging, "train", train)
        write_split(staging, "validation", validation, training_sha256=train_sha)
        staging.rename(output)
    print(
        f"Prepared {len(train)} train and {len(validation)} validation objects in {args.output}"
    )


if __name__ == "__main__":
    main()
