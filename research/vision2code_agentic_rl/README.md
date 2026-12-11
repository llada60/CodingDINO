# Agentic RL training

**English** · [简体中文](README.zh-CN.md)

Vision2Code trains a policy with NeMo RL SingleController GRPO. Each rollout uses the same multi-turn harness as standalone inference. The policy edits and renders code against an image or video target. A valid submission receives a visual reward. The model, tool and rendering budgets live in the harness profile. [Harness and inference guide](configs/harness/README.md)

## Choose a preset

The [RL settings](configs/rl/) include 12 base/SFT combinations. Select one row and one reward suffix to form the YAML filename, for example `qwen27b_sft_medium_dino_depth_third.yaml`.

| Initialization | Filename prefix | Thinking |
| --- | --- | --- |
| Base model | `qwen27b_base_medium_` | medium |
| Base model | `qwen27b_base_nothink_` | none |
| SFT Hugging Face export | `qwen27b_sft_medium_` | medium |

| Suffix | Reward on a valid submission |
| --- | --- |
| `dinov2` | DINOv2-L CLS cosine similarity at 448 × 448 |
| `dinov3` | DINOv3-L CLS cosine similarity at 448 × 448. DINOv2 also runs for metrics. |
| `dino_half` | Mean of DINOv2 and DINOv3 |
| `dino_depth_third` | Mean of DINOv2, DINOv3 and relative depth agreement for Three.js and Blender. Other tasks average the two DINO scores. |

The presets use 163,840 context tokens and a 4,096-token thinking budget when thinking is enabled. Score centering enables token capture, packed loss, top-p 1.0 and 32 top logprobs. Training shards read the Gym capture ledger. Reward workers score images in batches and aggregate video frames sampled at 2 FPS. The depth preset uses a separate GPU rank and a depth batch size of 32. [Reward settings](configs/rewards/)

The additional `qwen27b_rl60_continue_nothink_dino_half_256gpu.yaml` preset continues from step 60 on 32 × 8 GPUs. It needs the corresponding Megatron Bridge weights, audited warm-start manifest and filtered dataset. Its `model` points to the matching local Hugging Face model/tokenizer. Set `pretrained_checkpoint_path` and `best_warm_start_manifest` to your actual artifacts and preserve the pinned paths and digests inside the manifest. This preset selects its own harness profile with top-p 0.95 before the training sampling overrides.

## Runtime and input data

Run the commands from the repository root. Use a shared filesystem with identical absolute paths on all nodes. Prepare these resources before creating a campaign.

| Resource or setting | How it is used |
| --- | --- |
| `model` or `--model` | Local Hugging Face model directory, including the tokenizer. Base presets use `./models/Qwen3.5-27B`. SFT presets use an exported checkpoint. |
| `dino_model`, `reward_config.dinov3_model`, `reward_config.depth.model` | Local reward weights selected by the preset. Default locations are under `./models/`. |
| `data`, `evaluation_data` | Split directories, by default `./data/rl/vision2code_v2.1/{train,validation}`. |
| `runtime` and `V2C_LEARNER_RUNTIME` | Learner runtime root (default `./runtime/learner`). Set it once during preparation in a site overlay or via `V2C_LEARNER_RUNTIME`. The launch script reads the sealed campaign value. |
| `agent_runtime` and `V2C_AGENT_RUNTIME` | Agent runtime with `agent_venv/` and `OpenHands/` (default `./runtime/agent`). Set `V2C_AGENT_RUNTIME` before preparation to share one location with the agent launcher and Gym. A site overlay can select a separate Gym runtime. |
| `V2C_AGENT_PYTHON`, `V2C_LEARNER_PYTHON` | Optional absolute interpreter paths for preparation/inference and the learner launcher. |
| `V2C_RL_DEPENDENCIES` | Parent directory containing `Gym-workspace/Gym`, `Megatron-Bridge-workspace/Megatron-Bridge` (with its Megatron-LM checkout) and `Automodel-workspace/Automodel`. Defaults to `3rdparty/`. Supply the populated checkouts. |
| `harness`, `ffmpeg_bin` | Path to a harness YAML/JSON and directory containing video executables. Media subprocesses use the `ffmpeg` and `ffprobe` executables in `ffmpeg_bin`. |
| `input_media_root` | Optional verified media snapshot for SHA-bound inputs and assets. Otherwise workers use the paths in each dataset row. |

Runtime paths are selected during preparation in this order (last wins): preset values, `V2C_LEARNER_RUNTIME` / `V2C_AGENT_RUNTIME`, then `--override` files in their supplied order. `V2C_LEARNER_PYTHON` can explicitly select a controller executable. The training runtime expects separate Megatron (`mcore` or `mcore_fast`) and vLLM (`vllm` or `vllm_fast`) environments with Python 3.13 site packages. It checks CUDA kernel-test records and matching before/after Torch snapshots in the sibling `bootstrap/` directory. The vLLM record must cover the configured number of GPUs per node. Provide those records from your own prepared runtime. The agent environment needs NeMo Gym, OpenHands, aiohttp, Jinja2, NumPy, Pillow, Pydantic 2 and PyYAML. Set `NEMO_RL_UID_GID_POOL_CONFIG` to the absolute path of your sandbox identity-pool config on each node. [Runtime checks](src/vision2code_agentic_rl/runtime/environment.py) · [Sandbox identity pool](../../docs/vision2code-identity-pool.md)

### Dataset format

Each split contains a JSONL and a sibling `manifest.json`. The filenames are `train/train.jsonl` and `validation/validation.jsonl`. Each JSONL row supplies input media, task metadata and the native Gym request. Example row, shown indented for readability:

```json
{
  "sample_id": "sample_0001",
  "task_group": "img2threejs",
  "modality": "image",
  "output": "threejs",
  "input_path": "/path/to/target.png",
  "input_sha256": "<SHA256 of target.png>",
  "task_instruction": null,
  "allowed_assets": {},
  "source_split": "train",
  "source_split_group_id": "sample_0001",
  "sampling_seed": 20261115,
  "agent_ref": {"type": "responses_api_agents", "name": "vision2code_agent"},
  "responses_create_params": {
    "model": "policy",
    "input": [{"role": "user", "content": "<resolved task prompt>"}]
  }
}
```

Write the actual SHA256 and prompt into each row. Select the prompt by modality and output type from [task_prompts.yaml](configs/harness/task_prompts.yaml). The supported output values are `svg`, `html`, `threejs`, `pythoncode` (charts) and `blender`. Use `image` or `video` as the modality. Set `source_split` to `train` or `clean_dev` for the two splits. Optional asset entries have the form `{"logo.png": {"path": "/path/to/logo.png", "sha256": "...", "size": 1234}}`.

For example, a train manifest has `{"records": 4000, "train_sha256": "..."}`. A validation manifest has `{"records": 128, "validation_sha256": "...", "training_sha256": "...", "task_counts": {...}}`. Use actual row counts, per-task counts and digests of the final JSONL bytes. The fixed validation set should have distinct sample IDs from training. [Dataset-building code](src/vision2code_agentic_rl/training/rl_inputs.py)

To inspect the active settings, run `./v2c status`. With the agent interpreter configured, `./v2c doctor` checks the harness and `./v2c test` runs the bundled harness and preset tests. The published benchmark scripts are the evaluation entry points. The packaging metadata also lists a historical `vision2code-evaluate` alias whose target module is absent from this source snapshot. [Benchmark guide](../vision2code_bench/README.md)

## Prepare a campaign

Choose a fresh shared campaign directory. Preparation checks the split manifests and writes `configs/{rl.json,harness.json,dino_service.json,gym.yaml}`. Optional `--freeze-source` also snapshots the code under `source/RL/`.

```bash
project=research/vision2code_agentic_rl
campaign="$PWD/outputs/rl_sft_medium_depth"
./v2c rl prepare \
  --settings "$project/configs/rl/qwen27b_sft_medium_dino_depth_third.yaml" \
  --model "$PWD/checkpoints/sft_qwen27b_medium/hf_final" \
  --campaign "$campaign" --freeze-source
```

To change paths, node counts or reward models, pass one or more `--override file.yaml` arguments during preparation. They apply in order, then `--model` takes precedence. Values inside a nested block are merged one level deep. A new `reward_config.depth` replaces that entire nested object. Relative paths in the settings and harness resolve from your launch directory. For example, save the following as `site.yaml` and adjust it for your shared filesystem.

```yaml
data: /path/to/rl/train
evaluation_data: /path/to/rl/validation
harness: /path/to/harness.yaml
dino_model: /path/to/dinov2-large
reward_config:
  dinov3_model: /path/to/dinov3
num_nodes: 16
gpus_per_node: 8
```

```bash
./v2c rl prepare \
  --settings "$project/configs/rl/qwen27b_base_medium_dino_half.yaml" \
  --override site.yaml --model "$PWD/models/Qwen3.5-27B" \
  --campaign "$PWD/outputs/rl_base_medium_half"
```

## Launch on the allocated nodes

The 12 base/SFT presets default to 16 nodes with eight GPUs each. Configure the cluster size in the settings used to prepare the campaign. On **every node**, export the same rank-zero address, node count and numeric job ID, and the node's own zero-based rank. Use a fresh job ID and campaign for each new launch.

```bash
export MASTER_ADDR="rank0.example.org" NNODES=16 JOB_ID=1001
export NODE_RANK=0  # Set separately on each node: 0 through NNODES-1.
export NEMO_RL_UID_GID_POOL_CONFIG=/path/to/identity-pool.json
campaign="$PWD/outputs/rl_sft_medium_depth"
bash "$campaign/source/RL/research/vision2code_agentic_rl/scripts/train_rl.sh" \
  --campaign "$campaign"
```

For an unfrozen campaign use `./v2c rl train --campaign "$campaign"`. Validation runs every five optimizer steps by default. The campaign stores evaluation metrics under `run/evaluations/`, recovery checkpoints under `checkpoints/`, and the selected best-model pointer in `best_validation_checkpoint.json`. The harness and benchmark guides cover standalone inference and scoring. [Harness](configs/harness/README.md) · [Evaluation](../vision2code_bench/README.md)
