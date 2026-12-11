# SPDX-License-Identifier: Apache-2.0
"""Evaluate a served model on 3DHarnessBench with the fixed medium/160k Harness."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / ".pixi/config/codingdino-base-3dharness"
MODEL = "CodingDINO-Base"
REMOTE_BASE_URL = "https://8000--main--dl1--wenri.b3.hk/v1"
LOCAL_BASE_URL = "http://127.0.0.1:8000/v1"


def run(*args):
    print("+ " + shlex.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


def normalize_base_url(value: str) -> str:
    url = urllib.parse.urlsplit(value.rstrip("/"))
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ValueError("--base-url must be an HTTP(S) OpenAI-compatible API URL")
    if url.username or url.password or url.query or url.fragment:
        raise ValueError(
            "Pass credentials through VLLM_API_KEY/OPENAI_API_KEY, not the URL"
        )
    path = url.path.removesuffix("/chat/completions").rstrip("/")
    return urllib.parse.urlunsplit((url.scheme, url.netloc, path or "/v1", "", ""))


def model_card(base_url: str, *, model_name: str | None, local: bool) -> dict | None:
    key = os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    request = urllib.request.Request(
        base_url + "/models", headers={"Authorization": "Bearer " + key} if key else {}
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"Model discovery returned HTTP {error.code}; check the endpoint and "
            "VLLM_API_KEY/OPENAI_API_KEY"
        ) from None
    except (urllib.error.URLError, TimeoutError):
        if local:
            return None
        raise RuntimeError(
            f"Cannot reach {base_url}; check the dl1 service and network access"
        ) from None
    cards = data["data"]
    if model_name is not None:
        cards = [card for card in cards if card["id"] == model_name]
        if not cards:
            names = [card["id"] for card in data["data"]]
            raise RuntimeError(
                f"Requested model {model_name!r} is not served; available models: {names}"
            )
    if len(cards) != 1:
        names = [card["id"] for card in data["data"]]
        raise RuntimeError(
            f"Select one served model with --model-name; available models: {names}"
        )
    card = cards[0]
    if local:
        weights = Path(card["root"])
        if not weights.is_absolute():
            weights = ROOT / weights
        if weights.resolve() != (ROOT / ".pixi/models/Qwen3.8-27B").resolve():
            raise RuntimeError(
                "CodingDINO-Base must serve the original local Qwen3.8-27B weights"
            )
    if card.get("max_model_len", 0) < 163840:
        raise RuntimeError(
            f"Model {card['id']!r} reports context {card.get('max_model_len')!r}; "
            "the fixed Harness profile requires a server context of at least 163840 tokens"
        )
    return card


def default_run_dir(model_name: str | None, limit: int) -> Path:
    """Keep the original Base path and isolate other served model IDs."""
    profile = "medium_160k" if limit == 100 else f"medium_160k_n{limit}"
    if model_name in (None, MODEL, "Qwen/Qwen3.8-27B"):
        return ROOT / "outputs/CodingDINO-Base" / profile
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("._-")[:80]
    identity = hashlib.sha256(model_name.encode()).hexdigest()[:12]
    return ROOT / "outputs/3DHarnessBench" / f"{slug or 'model'}-{identity}" / profile


def stop(server):
    if server is None or server.poll() is not None:
        return
    print(
        "Stopping the vLLM process started by this script to release GPU memory.",
        flush=True,
    )
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        server.wait(timeout=45)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"Managed server did not stop; inspect process group {server.pid}"
        ) from None


def server_port_in_use():
    try:
        with socket.create_connection(("127.0.0.1", 8000), timeout=1):
            return True
    except OSError:
        return False


def prepare_run(
    folder: Path, limit: int, *, serving: dict | None, score_only: bool
) -> list:
    rows = json.loads((PREPARED / "cohort.json").read_text())[:limit]
    if len(rows) != limit:
        raise ValueError(f"Requested {limit} cases, found {len(rows)}")
    provenance = {
        "model": MODEL,
        "weights": str((ROOT / ".pixi/models/Qwen3.8-27B").resolve()),
        "sample_ids": [row["sample_id"] for row in rows],
        "input_sha256": [row["input_sha256"] for row in rows],
        "harness_sha256": hashlib.sha256(
            (PREPARED / "harness.yaml").read_bytes()
        ).hexdigest(),
    }
    if serving is not None:
        provenance["model"] = serving["model"]
        provenance["weights"] = serving["root"]
        provenance["serving"] = serving
    existing = folder / "run_manifest.json"
    saved = json.loads(existing.read_text()) if existing.exists() else None
    if score_only:
        if saved is None:
            raise FileNotFoundError(f"No saved run manifest: {existing}")
        for field in ("sample_ids", "input_sha256", "harness_sha256"):
            if saved[field] != provenance[field]:
                raise RuntimeError(
                    "The saved run has different inputs/settings; check --limit/--run-dir"
                )
        provenance = saved
    elif saved is not None:
        # Older remote runs used CodingDINO-Base as the display label. Preserve
        # their manifests when the recorded server, model and inputs all match.
        if (
            saved["model"] == MODEL
            and {**saved, "model": provenance["model"]} == provenance
        ):
            provenance = saved
        if saved != provenance:
            raise RuntimeError(
                "The run directory has different inputs/settings/server; select a new --run-dir"
            )
    folder.mkdir(parents=True, exist_ok=True)
    existing.write_text(json.dumps(provenance, indent=2) + "\n")
    (folder / "cohort.json").write_text(json.dumps(rows, indent=2) + "\n")
    (folder / "inputs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    config = folder / "harness.yaml"
    if (
        config.exists()
        and config.read_bytes() != (PREPARED / "harness.yaml").read_bytes()
    ):
        raise RuntimeError(
            "The saved harness configuration changed; select a new --run-dir"
        )
    config.write_bytes((PREPARED / "harness.yaml").read_bytes())
    return rows


def main():
    # Match the reference launcher's project-local dotenv loading, while giving
    # exported variables and this checkout's .env precedence.
    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(Path.home() / "3DHarnessBench/.env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    endpoint = parser.add_mutually_exclusive_group()
    endpoint.add_argument(
        "--base-url",
        "--endpoint",
        help="Existing server API URL; defaults to dl1 (or QWEN3_OPENAI_BASE_URL/VLLM_OPENAI_BASE_URL)",
    )
    endpoint.add_argument(
        "--local",
        action="store_true",
        help="Start/reuse a managed local Base server instead of dl1",
    )
    parser.add_argument(
        "--model-name",
        "--model",
        help="Exact served model ID from /v1/models; default: discover the sole model",
    )
    parser.add_argument(
        "--check-server",
        action="store_true",
        help="Verify model discovery/context only; do not generate or install",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="First N sorted official cases (default: all 100)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Output below outputs/; default: a separate directory per served model ID",
    )
    parser.add_argument("--no-score", action="store_true", help="Generate only")
    parser.add_argument(
        "--score-only", action="store_true", help="Score existing completed receipts"
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="auto: local GPU for a remote server; CPU while a localhost server remains active",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--keep-server",
        action="store_true",
        help="Keep the server started by this script",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without installing or launching anything",
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= 100 or args.concurrency < 1:
        parser.error("--limit must be 1..100 and --concurrency must be positive")
    if args.no_score and args.score_only:
        parser.error("--no-score and --score-only are mutually exclusive")
    if args.check_server and args.score_only:
        parser.error("--check-server and --score-only are mutually exclusive")
    if args.keep_server and not args.local:
        parser.error(
            "--keep-server applies only to --local; remote servers are always left running"
        )
    try:
        base_url = normalize_base_url(
            LOCAL_BASE_URL
            if args.local
            else (
                args.base_url
                or os.environ.get("QWEN3_OPENAI_BASE_URL")
                or os.environ.get("VLLM_OPENAI_BASE_URL")
                or REMOTE_BASE_URL
            )
        )
    except ValueError as error:
        parser.error(str(error))
    model_name = args.model_name
    if model_name is None:
        model_name = (
            MODEL
            if args.local
            else (os.environ.get("QWEN3_MODEL") or os.environ.get("VLLM_MODEL_NAME"))
        )
    if args.local and model_name != MODEL:
        parser.error(
            "--local serves CodingDINO-Base; use --base-url for another existing service"
        )
    if model_name is not None and not model_name.strip():
        parser.error("--model-name must not be empty")
    card = None
    if not args.dry_run and (
        args.check_server or (not args.local and not args.score_only)
    ):
        card = model_card(base_url, model_name=model_name, local=args.local)
        if card is None:
            raise RuntimeError("Local server is not running")
    selected_model = card["id"] if card is not None else model_name
    folder = (args.run_dir or default_run_dir(selected_model, args.limit)).resolve()
    if not folder.is_relative_to(ROOT / "outputs"):
        parser.error("--run-dir must be below this repository's outputs/")
    if args.score_only and not args.dry_run:
        saved = json.loads((folder / "run_manifest.json").read_text())
        saved_model = (
            saved["serving"]["model"] if "serving" in saved else saved["model"]
        )
        if model_name is not None and model_name != saved_model:
            raise RuntimeError(
                f"The saved run uses model {saved_model!r}, not {model_name!r}; check --run-dir"
            )
        selected_model = saved_model
    print(
        f"Model: {selected_model or 'auto-discover'}; Harness: vision2code_harness_v1",
        flush=True,
    )
    print(
        f"Server: {base_url}; served model: {model_name or 'auto-discover'}; "
        f"mode: {'managed local' if args.local else 'existing remote/unmanaged'}",
        flush=True,
    )
    print(
        f"Cases: {args.limit}/100; protocol: medium, 163840 context, at most 6 renders",
        flush=True,
    )
    if (
        args.dry_run
        and selected_model is None
        and not args.run_dir
        and not args.score_only
    ):
        print("Output: selected per model after /v1/models discovery", flush=True)
    else:
        print(f"Output: {folder}", flush=True)
    if args.limit != 100:
        print("This subset is a smoke test, not the full benchmark score.", flush=True)
    if args.dry_run:
        if args.check_server:
            print("Plan: verify server only.")
            return
        steps = [
            "install required locked Pixi environments",
            "prepare data/tokenizer and local chroots",
        ]
        if args.score_only:
            steps.append("score saved receipts without contacting the server")
        else:
            steps.append(
                "start/validate local server"
                if args.local
                else "discover remote model (never start/stop remote server)"
            )
            steps.extend(["generate", "export all selected receipts"])
            steps.append(
                "skip scoring" if args.no_score else "official scoring on this machine"
            )
        print("Plan: " + "; ".join(steps) + ".")
        return
    if card is not None:
        print(
            f"Server model: {card['id']}; root: {card.get('root')}; "
            f"context: {card['max_model_len']}",
            flush=True,
        )
        if args.check_server:
            return
    environments = ["default", "sandbox"]
    if not args.no_score:
        environments.append("score")
    if args.local and not args.score_only:
        environments.append("serve")
    for environment in environments:
        run("pixi", "install", "--locked", "-e", environment)
    run("pixi", "run", "prepare-3d-base", *([] if args.local else ["--tokenizer-only"]))
    run("pixi", "run", "setup-sources")
    run("pixi", "run", "setup-sandboxes")
    run("pixi", "run", "link-3d-metrics")
    owned_server = None
    try:
        if not args.score_only:
            if args.local:
                card = model_card(base_url, model_name=model_name, local=True)
            if card is None:
                folder.mkdir(parents=True, exist_ok=True)
                log = folder / "vllm-server.log"
                with log.open("ab") as stream:
                    owned_server = subprocess.Popen(
                        [
                            "pixi",
                            "run",
                            "-e",
                            "serve",
                            "serve-3d-base",
                            "--gpu-memory-utilization",
                            "0.9",
                        ],
                        cwd=ROOT,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                print(f"Starting vLLM, pid={owned_server.pid}; log={log}", flush=True)
                deadline = time.monotonic() + 600
                while (
                    card := model_card(base_url, model_name=model_name, local=True)
                ) is None:
                    if owned_server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(
                            f"vLLM startup failed/timed out; inspect {log}"
                        )
                    time.sleep(2)
            else:
                print(
                    f"Using existing server: {base_url}, model={card['id']}", flush=True
                )
        serving = (
            None
            if args.local or card is None
            else {
                "base_url": base_url,
                "model": card["id"],
                "root": card.get("root") or card["id"],
                "max_model_len": card["max_model_len"],
            }
        )
        rows = prepare_run(
            folder, args.limit, serving=serving, score_only=args.score_only
        )
        if not args.score_only:
            run(
                "pixi",
                "run",
                "python",
                "tools/pixi_sandboxes.py",
                "infer",
                "--config",
                folder / "harness.yaml",
                "--input-jsonl",
                folder / "inputs.jsonl",
                "--model",
                card["id"],
                "--endpoint",
                base_url + "/chat/completions",
                "--concurrency",
                args.concurrency,
                "--render-concurrency",
                args.concurrency,
                "--output",
                folder,
            )
        if args.no_score:
            print(f"Generation complete: {folder / 'samples'}", flush=True)
            return
        if not args.keep_server:
            stop(owned_server)
        device = args.device
        if device == "auto":
            # Scoring completed files must not require credentials or the model
            # identity of an unrelated service that happens to use port 8000.
            device = "cpu" if server_port_in_use() else "cuda"
        if device == "cpu":
            print(
                "Official scoring uses CPU; existing serving GPU memory is preserved.",
                flush=True,
            )
        official = folder / "official"
        run(
            "pixi",
            "run",
            "python",
            "tools/pixi_3d_results.py",
            "--run",
            folder,
            "--cohort",
            folder / "cohort.json",
            "--output",
            official,
        )
        run(
            "pixi",
            "run",
            "-e",
            "score",
            "score-3d",
            "--setting",
            "Single-view",
            "--agent",
            "harness-qwen27b",
            "--data-path",
            ROOT / "data/3dharnessbench/benchmark",
            "--output-dir",
            official,
            "--blender",
            ROOT / "runtime/sandboxes/blender5/opt/blender/blender",
            "--device",
            device,
            "--num-parallel",
            "4",
            "--tasks",
            *[row["original_id"] for row in rows],
        )
        print(f"Coverage: {official / 'coverage.json'}", flush=True)
        print(
            f"Metrics: {official / 'Single-view/w_texture/harness-qwen27b/_metrics/final_metrics.json'}",
            flush=True,
        )
    finally:
        if not args.keep_server:
            stop(owned_server)


if __name__ == "__main__":
    main()
