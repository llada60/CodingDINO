# CodingDINO evaluation

**English** | [简体中文](README.zh-CN.md)

Evaluate Agentic RL checkpoints on six image-to-code and video-to-code benchmarks with `vision2code_harness_v1`. Prepare the resources below, then follow the [campaign guide](harness_v1_eval/README.md) to generate trajectories, run official scoring and collect results.

## Single-machine Pixi environments

From the repository root, use the committed `pixi.toml` and `pixi.lock` to install
three separate environments: the default Harness runtime, `serve` for vLLM 0.29,
and `score` for the official 3DHarnessBench evaluator.

```bash
pixi install --locked
pixi install --locked -e serve
pixi install --locked -e score
pixi install --locked -e sandbox
pixi run setup
pixi run -e serve check-vllm
pixi run -e score check-score
pixi run doctor
```

The setup tasks fetch the OpenHands CodexAgent fork into `.pixi/sources/OpenHands`
at the revision in `tools/pixi_sources.json`, and the scoring environment fetches
3DHarnessBench and Uni3D at the revisions and patches in `locks/official-repos.json`.
OpenHands is loaded from source as expected by the existing agent launcher; Pixi
declares the Python dependencies needed by that code path. This fork revision is
from NeMo Gym's SWE agent configuration, rather than the original evaluation's
archived OpenHands checkout.

`configure` creates `.pixi/config/harness.yaml` once and preserves subsequent edits.
Set its `shell_base`, Blender `jail`, and `context_tokenizer` to actual local paths.
Before its first invocation, `V2C_SANDBOX_ROOT` and `MODEL_DIR` can select these roots.
`V2C_OPENHANDS_SOURCE` selects an existing external checkout. Provide the site's
existing `NEMO_RL_UID_GID_POOL_CONFIG`. Python/Conda packages do not supply the
isolated root filesystems or host chroot privileges; `doctor` reports missing assets
and exits unsuccessfully until their paths are supplied.
Alternatively, `pixi run setup-sandboxes` uses existing `sudo -n` permission to
deploy an offline Python 3.12 analysis shell and checksum-verified Blender 5.0.1
under `runtime/sandboxes/`. It records new local UID/GID reservations explicitly as
`pixi_site_reservation` in `.pixi/runtime/`, without claiming original-cluster
historical provenance. Deployment verifies isolation, NumPy/Pillow analysis and
an actual Blender cube render.

```bash
# Defaults: TP2 and 32k context. Override for the allocated GPUs and memory.
pixi run -e serve serve --model /absolute/path/to/CodingDINO-model \
  --tensor-parallel-size 4 --max-model-len 163840
pixi run infer --input /absolute/path/to/Image_005.png --task blender \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model CodingDINO \
  --thinking none --context-tokens 32768 --output /absolute/path/to/new-output
pixi run -e score score-help
pixi run -e score export-3d --help
```

`score-3d` forwards arguments to the pinned official `metrics.evaluate` module.
`V2C_BLENDER` selects its host binary, defaulting to
`~/3DHarnessBench/tools/blender-5.1.2-linux-x64/blender`; `--blender` overrides it.
That binary is separate from the Harness sandbox, whose template requires Blender
5.0.1. Different context budgets, Blender versions or sampling settings are local
experiments rather than an exact reproduction of the published 160k protocol.
`download-model` and `download-3d-data` are explicit tasks; environment installation
does not download model or metric weights.

### Compare served models on 3DHarnessBench

CodingDINO-Base means original Qwen3.8-27B weights with the interactive Harness,
rather than the RL checkpoint. The same launcher also evaluates other served
checkpoints with the identical medium/160k Harness. From the repository root:

```bash
bash temp/run_codingdino_base_3dharness.sh --dry-run
bash temp/run_codingdino_base_3dharness.sh --check-server
bash temp/run_codingdino_base_3dharness.sh --limit 1 --no-score
bash temp/run_codingdino_base_3dharness.sh
# Select an exact model ID advertised by another server's /v1/models.
bash temp/run_codingdino_base_3dharness.sh \
  --base-url https://your-server/v1 --model-name my-checkpoint --check-server
bash temp/run_codingdino_base_3dharness.sh \
  --base-url https://your-server/v1 --model-name my-checkpoint --concurrency 4
```

Run the dedicated script on gbc1: by default it connects to the existing dl1 API
at `https://8000--main--dl1--wenri.b3.hk/v1` and discovers its sole served model ID.
`--base-url` selects the endpoint and `--model-name` selects the exact served ID;
selection is required when the server lists multiple models. Remote checkpoints
are no longer restricted to original Qwen3.8-27B weights. The endpoint must support
the existing Qwen-style multimodal/tool-calling requests and medium reasoning
controls, and report at least 163840 context tokens. Prompts, geometry helpers,
rendering, sampling and interaction budgets stay fixed. As in
`~/3DHarnessBench/scripts/infer_checkpoint.sh`,
`QWEN3_OPENAI_BASE_URL`/`VLLM_OPENAI_BASE_URL` and `QWEN3_MODEL`/`VLLM_MODEL_NAME`
are supported. Exported variables take precedence over this repository's `.env`,
then `~/3DHarnessBench/.env`; authentication uses `VLLM_API_KEY` or `OPENAI_API_KEY`.

Generation orchestration, Blender rendering and official scoring run on gbc1;
the remote server is never started or stopped. The local
`~/models/Qwen3.8-27B` directory needs config/tokenizer assets, without weight
shards. The script links `~/3DHarnessBench/data/benchmark` and reuses the
benchmark's metric cache. Use `--local` explicitly to start or verify a local
Base server, which requires complete local weights. It stops only a server it
started. Device `auto` uses local CUDA unless localhost port 8000 remains occupied,
in which case it uses CPU. `--device cuda`/`cpu` overrides this choice.
Use `--score-only` for completed runs and `--run-dir` for a new output directory.
The original `Qwen/Qwen3.8-27B` keeps the default 100-case result at
`outputs/CodingDINO-Base/medium_160k/`. Other model IDs use
`outputs/3DHarnessBench/<safe-model-id>-<id-hash>/medium_160k/`; the launcher prints
the exact path. Subsets use a `_n<N>` profile suffix. The manifest records the
actual served model, endpoint, remote root, inputs and Harness hash. Resuming
rejects a changed model/server/configuration. Use a separate `--run-dir` when
different servers expose different checkpoints under the same model ID. Offline
scoring accepts `--model-name` to find that model's default directory, or
`--run-dir` to find a custom directory; a supplied model name must match the saved
run. The original Base manifest remains compatible.
`official/coverage.json` retains unsubmitted cases in the denominator.

The recipe `configs/codingdino-base-3dharness.yaml` uses the current repository's
medium/160k profile with temperature 0.6, top-p 0.95, a 4096-token thinking budget
and at most six renders. This is not an archived copy of the original Base run:
record OpenHands, TP2/A6000, sampling and engine differences when comparing with
the paper. Its all-case Base headline scores are 0.450 SigLIP2 and 0.147 Uni3D
I-3D; the valid-output diagnostic table has a different denominator.
[Paper §4.2 and Table 8](https://arxiv.org/html/2611.40817#S4.SS2)

## Evaluation cohort

| Benchmark | Target artifact | Official records | Evaluated inputs |
| --- | --- | ---: | ---: |
| [3DHarnessBench](https://huggingface.co/datasets/lingada/3DHarnessBench) | Blender `scene.py` | 100 | 100 |
| [CC-HARD](https://huggingface.co/datasets/xcodemind/CC-HARD) | Web page `index.html` | 128 | 128 |
| [VFIG (ID + OOD)](https://huggingface.co/datasets/QijiaHe/VFIG-Bench) | SVG `result.svg` | 598 | 598 |
| [AnimWeb](https://huggingface.co/datasets/starry1001/AnimWeb-Bench) | Animated web page `index.html` | 124 | 124 |
| [Code2Video-Compass v2v](https://huggingface.co/datasets/code2video-compass/Code2Video-Compass) | Animated web page `index.html` | 693 | **525** |
| [DrawAI-Bench Lite v2.0.0](https://huggingface.co/datasets/caopu/DrawAI-Bench-Lite) | Editable diagram `result.svg` | 80 | 80 |
| **Total** | | **1,723** | **1,555** |

For `code2video_compass_v2v`, the official metadata lists 693 tasks. Inputs were available for 525 at evaluation time. The other 168 have a `missing_input` receipt and receive no model request. Report per-metric coverage separately from the number of evaluated inputs. See the [metric definitions](docs/metrics.md).

## Prepare the evaluator

- **Model and cohort.** Set `--model-weights` to the exported Hugging Face checkpoint, and `--cohort` to the frozen 1,723-row JSON array. Its media and allowed asset paths must be accessible on all nodes. For a Step-60 export with a separate native GDN RMSNorm delta, supply the export directory with `--gdn-export-root`. The worker restores the 48 GDN normalization tensors and checks their hashes. See [Agentic RL](../vision2code_agentic_rl/README.md) for native checkpoints.
- **Runtime.** Copy `harness_v1_eval/paths.example.json` and configure the tokenizer, sandbox roots, Three.js asset, FFmpeg, model environments and native DINO weights. Pass the copy with `--paths`. See the [campaign configuration](harness_v1_eval/README.md).
- **Official scorers.** Copy `configs/local.example.json` and fill in shared absolute paths. Set `data_root` to the prepared data tree, `repos` to the pinned scorer checkouts, `models` to the offline metric weights, `dinov2_large` and `dinov3_large` to their respective encoders, `runtime_root` to the scorer environments/cache and `agent_runtime` to the agent environment. Configure the FFmpeg and Blender executables, Cairo, CUDA and Torch libraries, and the `nemo_rl` checkout. See [environment setup](docs/environment.md).

From this directory, use the edited scorer configuration both for setup and as `--official-config` in campaign preparation.

```bash
OFFICIAL=/absolute/path/to/local.json
python scripts/bootstrap_repos.py --config "$OFFICIAL"
python scripts/doctor.py --config "$OFFICIAL"
```

Check out the revisions in [the official source lock](locks/official-repos.json) and supply metric weights before scoring. The bootstrap script applies the matching local patches. See [video data preparation](docs/evaluation.md), [DrawAI](docs/drawai.md) and the [historical data catalog](docs/data-catalog-history.md).

## Generation and scoring

The 160k configuration uses 163,840 context and total output tokens, up to 100 model calls, 100 tool calls and six renders. Only a valid explicit `finish` submits an artifact. Sampling uses temperature 0.6 and top-p 0.95, with MTP3 and prefix caching.

| Mode | Reasoning budget per turn | Total generation limit per turn |
| --- | ---: | ---: |
| `none` | Thinking disabled | 16,384 |
| `medium` | 4,096 | 16,384 |
| `xhigh` | 8,192 | 24,576 |

The reference deployment uses 32 eight-GPU nodes with two TP4 vLLM replicas per node. Both thinking modes share a queue of 3,110 available-input tasks. The scheduler prioritizes longer video and Blender tasks. Each node overlaps generation (64 trajectories, 24 render slots) with native DINOv2-L/DINOv3-L scoring. The official scorers consume generated source in a separate stage. They re-render video at 30 FPS and score DrawAI's nine rule-based criteria. See the [160k settings](docs/160k.md).

Choose a new shared `--output` directory and follow the commands in the [campaign guide](harness_v1_eval/README.md). The input archive is indexed in `inputs.jsonl`. Collection writes `campaign_summary.json`, per-mode `reports/progress.json` and `reports/progress.md`, and the DrawAI rule report in `official_drawai_rules/summary.json`.

## Main-model evaluation logs

[Hugging Face](https://huggingface.co/Skywalker0410/CodingDINO-evallog) · [ModelScope](https://www.modelscope.ai/models/Skywalker0410/CodingDINO-evallog)
