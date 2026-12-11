# SPDX-License-Identifier: Apache-2.0
"""Prepare pinned sources and check Pixi's separate inference/evaluation runtimes."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "research/vision2code_bench"
PROJECT = ROOT / "research/vision2code_agentic_rl"
# tools/vision2code.py is a CLI, not the vendored vision2code package.
if sys.path[0] == str(ROOT / "tools"):
    sys.path.pop(0)


def command(*args, cwd=ROOT):
    subprocess.run([str(arg) for arg in args], cwd=cwd, check=True)


def checkout(url, revision, path):
    """Fetch one immutable revision without replacing an existing checkout."""
    marker = path / ".pixi-source.json"
    identity = {"url": url, "revision": revision}
    if marker.is_file():
        if json.loads(marker.read_text()) != identity:
            raise RuntimeError(f"Source identity changed: {path}")
        head = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != revision:
            raise RuntimeError(f"Source revision changed: {path}")
        return
    if path.exists():
        # Permit a matching checkout prepared manually, never reset it.
        head = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != revision:
            raise RuntimeError(f"Refusing to replace existing source: {path}")
    else:
        path.mkdir(parents=True)
        command("git", "init", "-q", path)
        command("git", "-C", path, "remote", "add", "origin", url)
        command("git", "-C", path, "fetch", "--depth", "1", "origin", revision)
        command("git", "-C", path, "checkout", "--detach", "FETCH_HEAD")
    marker.write_text(json.dumps(identity, indent=2) + "\n")


def sources():
    pins = json.loads((ROOT / "tools/pixi_sources.json").read_text())
    if os.environ.get("PIXI_ENVIRONMENT_NAME") != "score":
        path = Path(os.environ["V2C_OPENHANDS_SOURCE"])
        if path != ROOT / ".pixi/sources/OpenHands":
            if not (path / "openhands/agenthub/codex_agent/codex_agent.py").is_file():
                raise RuntimeError(f"Missing CodexAgent in external OpenHands: {path}")
        else:
            checkout(pins["openhands"]["url"], pins["openhands"]["revision"], path)
        return
    official = json.loads((BENCH / "locks/official-repos.json").read_text())
    for spec in official:
        if spec["name"] not in {"3DHarnessBench", "3DHarnessBench/metrics/external/Uni3D"}:
            continue
        dest = ROOT / ".pixi/sources" / spec["name"]
        checkout(spec["url"], spec["commit"], dest)
        patch = BENCH / "patches" / f"{spec['name']}.patch"
        if hashlib.sha256(patch.read_bytes()).hexdigest() != spec["patch_sha256"]:
            raise RuntimeError(f"Patch checksum mismatch: {patch}")
        if patch.stat().st_size:
            if subprocess.run(
                ["git", "apply", "--reverse", "--check", str(patch)],
                cwd=dest, capture_output=True,
            ).returncode != 0:
                command("git", "apply", "--check", patch, cwd=dest)
                command("git", "apply", patch, cwd=dest)


def configure_rl_agent():
    """Point the RL launcher at the existing Pixi agent and OpenHands checkout."""
    runtime = Path(os.environ["V2C_AGENT_RUNTIME"])
    sources = {
        "agent_venv": Path(os.environ["CONDA_PREFIX"]),
        "OpenHands": Path(os.environ["V2C_OPENHANDS_SOURCE"]),
    }
    runtime.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        link = runtime / name
        target = source.resolve(strict=True)
        if link.is_symlink() and link.resolve() == target:
            continue
        link.symlink_to(target, target_is_directory=True)
    print(f"Pixi Gym agent configured at {runtime}")


def configure():
    """Materialize the standard harness config with machine-local runtime paths."""
    import yaml

    target = ROOT / ".pixi/config/harness.yaml"
    if target.exists():
        print(f"Keeping existing config: {target}")
        return
    config = yaml.safe_load((PROJECT / "configs/harness/vision2code_harness_v1.yaml").read_text())
    runtime = Path(os.environ.get("V2C_SANDBOX_ROOT", str(ROOT / "runtime/sandboxes")))
    config["shell_base"] = str(runtime / "shell")
    config["context_tokenizer"] = os.environ.get("MODEL_DIR", str(ROOT / "CodingDINO-model"))
    for name, profile in config["runtime_profiles"].items():
        if name == "blender":
            profile["config"]["jail"] = str(runtime / "blender5")
        elif name == "pythoncode":
            profile["base"] = str(runtime / "pythoncode")
            profile["render_base"] = str(runtime / "web_svg_threejs")
        else:
            profile["base"] = str(runtime / "web_svg_threejs")
    config["threejs_asset"] = str(ROOT / "runtime/assets/three.module.js")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(config, sort_keys=False))
    print(target)


def prepare_base3d(*, tokenizer_only: bool):
    """Link local resources and prepare a hashed, single-view Base cohort."""
    import yaml
    from pydantic import BaseModel, ConfigDict, Field
    from vision2code_agentic_rl.harness.vision2code_harness_v1.config import Vision2CodeConfig
    from vision2code_agentic_rl.harness.vision2code_harness_v1.data import (
        read_task_prompts,
        resolve_task_prompt,
    )

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")
        data_source: Path
        model_source: Path
        expected_samples: int = Field(ge=1)
        served_model_name: str
        harness_overrides: Vision2CodeConfig

    recipe_path = BENCH / "configs/codingdino-base-3dharness.yaml"
    raw = yaml.safe_load(recipe_path.read_text())
    # Validate the full harness schema after merging the site config and recipe.
    configure()
    harness = yaml.safe_load((ROOT / ".pixi/config/harness.yaml").read_text())
    harness.update(raw["harness_overrides"])
    raw["harness_overrides"] = harness
    settings = Settings.model_validate(raw)
    data = settings.data_source.expanduser().absolute()
    model = settings.model_source.expanduser().absolute()
    if not data.is_dir() or not (model / "config.json").is_file():
        raise FileNotFoundError(f"Missing data or model: {data}, {model}")
    shards = None
    if tokenizer_only:
        for name in ("tokenizer.json", "chat_template.jinja", "preprocessor_config.json"):
            if not (model / name).is_file():
                raise FileNotFoundError(f"Missing local context tokenizer asset: {model / name}")
    else:
        weight_index = model / "model.safetensors.index.json"
        shards = set(json.loads(weight_index.read_text())["weight_map"].values())
        if any(not (model / name).is_file() for name in shards):
            raise FileNotFoundError("The local base model has missing weight shards")
    inputs = ROOT / "data/3dharnessbench/benchmark"
    weights = ROOT / ".pixi/models/Qwen3.8-27B"
    for link, source in ((inputs, data), (weights, model)):
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.exists() or link.is_symlink():
            if link.resolve() != source.resolve():
                raise RuntimeError(f"Refusing to replace existing resource: {link}")
        else:
            link.symlink_to(source, target_is_directory=True)
    images = sorted(inputs.glob("*/color_renders/Image_005.png"))
    if len(images) != settings.expected_samples:
        raise ValueError(f"Expected {settings.expected_samples} images; got {len(images)}")
    prompt = resolve_task_prompt(
        read_task_prompts(PROJECT / "configs/harness/task_prompts.yaml"),
        "image", "blender", None,
    )
    cohort = [
        dict(sample_id="3dharnessbench-" + path.parent.parent.name,
             original_id=path.parent.parent.name, benchmark="3dharnessbench",
             modality="image", output="blender", input_available=True,
             input_path=str(path), input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             **prompt)
        for path in images
    ]
    harness["context_tokenizer"] = str(weights)
    harness = Vision2CodeConfig.model_validate(harness).model_dump(mode="json")
    target = ROOT / ".pixi/config/codingdino-base-3dharness"
    target.mkdir(parents=True, exist_ok=True)
    contents = {
        "cohort.json": json.dumps(cohort, indent=2, ensure_ascii=False) + "\n",
        "inputs.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cohort),
        "harness.yaml": yaml.safe_dump(harness, sort_keys=False),
    }
    # Never silently change a previously prepared input list or protocol.
    for name, content in contents.items():
        path = target / name
        if path.exists() and path.read_text() != content:
            # Earlier local input lists may lack resolved task prompts. They can
            # be upgraded before any generation has been launched.
            if name == "harness.yaml" or (target / "prepared.json").exists():
                raise RuntimeError(f"Prepared configuration changed: {path}; use a new campaign")
        path.write_text(content)
    receipt = {
        "model": settings.served_model_name,
        "weights": str(model),
        "weight_shards": len(shards) if shards is not None else None,
        "tokenizer_only": tokenizer_only,
        "data": str(data),
        "samples": len(cohort),
        "recipe_sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
        "files_sha256": {name: hashlib.sha256(content.encode()).hexdigest()
                          for name, content in contents.items()},
        "paper": "https://arxiv.org/html/2611.40817#S4.SS2",
        "protocol_note": "Current repository medium/160k profile; original Base runtime not independently verified",
    }
    (target / "prepared.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


def check_imports(names):
    for name in names:
        try:
            importlib.import_module(name)
        except Exception:
            # OpenHands installs its own exception hook; keep failures visible.
            traceback.print_exc()
            raise SystemExit(1)
        print(f"OK import {name}")


def link_metrics():
    """Reuse this machine's existing official metric weights without downloading."""
    cache = Path.home() / "3DHarnessBench/.cache/huggingface/hub"
    aliases = {
        "BAAI--Uni3D": "metrics/BAAI__Uni3D",
        "facebook--dinov2-large": "dinov2-large",
        "facebook--dinov3-vitl16-pretrain-lvd1689m": "dinov3-vitl16-pretrain-lvd1689m",
        "google--siglip2-so400m-patch16-naflex": "metrics/google__siglip2-so400m-patch16-naflex",
        "timm--eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k": "metrics/timm__eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k",
    }
    receipts = []
    for model, alias in aliases.items():
        folder = cache / ("models--" + model)
        revision = (folder / "refs/main").read_text().strip()
        snapshot = folder / "snapshots" / revision
        if not snapshot.is_dir():
            raise FileNotFoundError(snapshot)
        links = [(Path(os.environ["HF_HUB_CACHE"]) / folder.name, folder)]
        if alias is not None:
            links.append((ROOT / ".pixi/models" / alias, snapshot))
        for link, source in links:
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.exists() or link.is_symlink():
                if link.resolve() != source.resolve():
                    raise RuntimeError(f"Refusing to replace existing weights/cache: {link}")
            else:
                link.symlink_to(source, target_is_directory=True)
        receipts.append({"model": model, "revision": revision, "snapshot": str(snapshot)})
    path = ROOT / ".pixi/config/codingdino-base-3dharness/metric-weights.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipts, indent=2) + "\n")
    print(json.dumps(receipts, indent=2))


def doctor(config_path):
    """Report external assets separately from installed Python packages."""
    checks = {}
    for name in ("ffmpeg", "ffprobe", "git", "uv"):
        checks[name] = shutil.which(name)
    checks["python"] = sys.executable
    checks["environment"] = os.environ.get("PIXI_ENVIRONMENT_NAME")
    if config_path.is_file():
        import yaml

        config = yaml.safe_load(config_path.read_text())
        checks["harness_config"] = str(config_path)
        for name, value in {
            "tokenizer": config["context_tokenizer"],
            "shell_sandbox": config["shell_base"],
            "blender_sandbox": config["runtime_profiles"]["blender"]["config"]["jail"],
        }.items():
            checks[name] = {"path": value, "exists": Path(value).exists()}
    else:
        checks["harness_config"] = "Missing; run pixi run configure"
    identity = os.environ.get("NEMO_RL_UID_GID_POOL_CONFIG")
    checks["identity_pool"] = {"path": identity, "exists": bool(identity and Path(identity).is_file())}
    checks["root_for_chroot"] = os.geteuid() == 0
    blender = Path(os.environ["V2C_BLENDER"])
    checks["official_blender"] = {"path": str(blender), "exists": blender.is_file()}
    if blender.is_file():
        version = subprocess.check_output([str(blender), "--version"], text=True)
        checks["official_blender"]["version"] = version.splitlines()[0]
    print(json.dumps(checks, indent=2))
    required = ("tokenizer", "shell_sandbox", "blender_sandbox", "identity_pool")
    ready = (all(isinstance(checks.get(name), dict) and checks[name]["exists"] for name in required)
             and checks["root_for_chroot"])
    if not ready:
        print("External runtime assets are incomplete; Python dependencies alone do not provide sandboxes.")
        return 1
    return 0


def serve(args):
    """Launch vLLM without requiring another virtual environment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("MODEL_DIR", ROOT / "CodingDINO-model")))
    parser.add_argument("--served-model-name", default="CodingDINO")
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parsed, extra = parser.parse_known_args(args)
    if not (parsed.model / "config.json").is_file():
        parser.error(f"Missing model config: {parsed.model}; set --model or run download-model")
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(parsed.model),
           "--served-model-name", parsed.served_model_name,
           "--host", "127.0.0.1", "--port", "8000",
           "--tensor-parallel-size", str(parsed.tensor_parallel_size),
           "--dtype", "bfloat16", "--max-model-len", str(parsed.max_model_len),
           "--enable-prefix-caching", "--reasoning-parser", "qwen3",
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", *extra]
    os.execv(sys.executable, cmd)


def score(args):
    """Use the repository-pinned official scorer and its offline weight paths."""
    repo = ROOT / ".pixi/sources/3DHarnessBench"
    os.environ.setdefault("V2C_MODELS", str(ROOT / ".pixi/models/metrics"))
    os.environ.setdefault("V2C_DINOV2_LARGE", str(ROOT / ".pixi/models/dinov2-large"))
    os.environ.setdefault("V2C_DINOV3_LARGE", str(ROOT / ".pixi/models/dinov3-vitl16-pretrain-lvd1689m"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # Avoid importing the agent's OpenHands/vendor namespace into official metrics.
    os.environ["PYTHONPATH"] = str(repo)
    os.chdir(repo)
    if not any(arg == "--blender" or arg.startswith("--blender=") for arg in args):
        args = ["--blender", os.environ["V2C_BLENDER"], *args]
    os.execv(sys.executable, [sys.executable, "-m", "metrics.evaluate", *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sources", "configure", "prepare-base3d", "link-metrics", "doctor", "check-harness",
                                          "check-vllm", "check-score", "configure-rl-agent", "serve", "score"])
    # Forward subcommand --help and all evaluator/server options unchanged.
    args = parser.parse_args(sys.argv[1:2])
    extra = sys.argv[2:]
    if args.action == "serve":
        serve(extra)
    elif args.action == "score":
        score(extra)
    elif args.action == "doctor":
        options = argparse.ArgumentParser()
        options.add_argument("--config", type=Path, default=ROOT / ".pixi/config/harness.yaml")
        return doctor(options.parse_args(extra).config)
    elif args.action == "prepare-base3d":
        options = argparse.ArgumentParser()
        options.add_argument("--tokenizer-only", action="store_true",
                             help="Remote serving: validate local tokenizer assets without requiring weight shards")
        prepare_base3d(tokenizer_only=options.parse_args(extra).tokenizer_only)
    elif extra:
        parser.error(f"Unexpected arguments: {extra}")
    elif args.action == "sources":
        sources()
    elif args.action == "configure":
        configure()
    elif args.action == "configure-rl-agent":
        configure_rl_agent()
    elif args.action == "link-metrics":
        link_metrics()
    elif args.action == "check-harness":
        check_imports(["nemo_gym.global_config", "openhands.agenthub.codex_agent.codex_agent",
                       "vision2code_agentic_rl.inference.run_inference"])
    elif args.action == "check-vllm":
        check_imports(["vllm", "torch"])
        import torch

        print(f"torch={torch.__version__}, CUDA={torch.version.cuda}, GPUs={torch.cuda.device_count()}")
    elif args.action == "check-score":
        check_imports(["torch", "torchvision", "transformers", "open_clip", "point_cloud_utils", "gudhi"])
        repo = ROOT / ".pixi/sources/3DHarnessBench"
        command(sys.executable, "-m", "metrics.evaluate", "--help", cwd=repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
