# SPDX-License-Identifier: Apache-2.0
"""Export explicit standalone Harness submissions for the pinned 3D evaluator."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if sys.path[0] == str(ROOT / "tools"):
    sys.path.pop(0)

from vision2code.core.store import Store
from vision2code.core.types import Artifact, Blob, Result


def export(run, cohort, output):
    rows = json.loads(cohort.read_text())
    missing = [row["sample_id"] for row in rows
               if not (run / "samples" / row["sample_id"] / "result.json").is_file()]
    if missing:
        raise RuntimeError(f"Inference incomplete: {len(missing)}/{len(rows)} receipts missing; first={missing[0]}")
    output.mkdir(parents=True, exist_ok=True)
    index = []
    for row in rows:
        sample = run / "samples" / row["sample_id"]
        receipt = sample / "result.json"
        summary = json.loads(receipt.read_text())
        episode = summary["episode"]
        record = {key: row[key] for key in ("sample_id", "original_id", "benchmark")}
        record.update(receipt=str(receipt), submitted=bool(episode["submitted_ref"]),
                      status="exported" if episode["submitted_ref"] else "not_submitted",
                      failure=episode["failure"])
        if record["submitted"]:
            store = Store(sample / "store")
            ref = Blob.model_validate(episode["submitted_ref"])
            artifact = store.json(ref, Artifact)
            render = store.json(Blob.model_validate(episode["last_render"]), Result)
            if render.status != "ok" or render.artifact_ref != ref:
                raise ValueError(f"Submission/render mismatch: {row['sample_id']}")
            source = output / "sources" / row["original_id"]
            for name, blob in {**artifact.assets, **artifact.files}.items():
                path = source / name
                if not path.resolve().is_relative_to(source.resolve()):
                    raise ValueError(f"Unsafe artifact path: {name}")
                data = store.read(blob)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.read_bytes() != data:
                    raise RuntimeError(f"Refusing to overwrite an earlier export: {path}")
                path.write_bytes(data)
            if Path(artifact.entrypoint).name != artifact.entrypoint:
                raise ValueError("The official adapter requires the Blender entrypoint at the workspace root")
            record.update(source=str(source / artifact.entrypoint), source_dir=str(source),
                          artifact_sha256=ref.sha256)
        index.append(record)
    path = output / "index.json"
    path.write_text(json.dumps(index, indent=2) + "\n")
    subprocess.run([sys.executable, str(ROOT / "research/vision2code_bench/adapters/prepare_3dharness.py"),
                    "--index", str(path), "--output", str(output), "--agent", "harness-qwen27b"], check=True)
    coverage = dict(total=len(index), submitted=sum(row["submitted"] for row in index),
                    not_submitted=sum(not row["submitted"] for row in index),
                    note="Every cohort row is retained; not-submitted episodes are not dropped")
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(json.dumps(coverage, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/CodingDINO-Base/medium_160k")
    parser.add_argument("--cohort", type=Path, default=ROOT / ".pixi/config/codingdino-base-3dharness/cohort.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run / "official"
    export(args.run.resolve(), args.cohort.resolve(), output.resolve())


if __name__ == "__main__":
    main()
