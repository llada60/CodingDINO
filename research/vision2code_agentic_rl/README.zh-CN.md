# Vision2Code Agentic RL (`vision2code_harness_v1`)

[English](README.md) · **简体中文**

本目录包含 **Vision2Code** 的统一多模态多轮代码生成智能体框架（`vision2code_harness_v1`）、独立多轮推理入口以及基于 NeMo RL SingleController 的在线强化学习训练代码。

独立推理、沙箱配置及输出说明见[统一 Harness 指南](configs/harness/README.zh-CN.md)。

## 核心特性

- **唯一统一 Harness (`vision2code_harness_v1`)**：统一支持 10 类视觉转代码任务（`image` / `video` × `svg` / `html` / `threejs` / `chart` / `blender`），提供 8 个原子工具（`read_file`、`grep_files`、`apply_patch`、`shell_command`、`render`、`view_image`、`img_diff`、`finish`），采用无损追加式上下文（append-only history）以保证训练与推理前缀严格对齐。
- **默认 `160k` 上下文与 `medium` 思考模式**：默认 `context_tokens = 163840`（20×8k 对齐注意力分区），原生支持 Qwen3.5-27B `medium` 与 `none` 两种思考模式（硬预算 `thinking_budget_tokens = 4096`）。
- **默认开启 Score Centering (`sc`)**：`loss_fn.score_centering = true`、`top_p = 1.0`、`top_logprobs = 32`、`flat_logprobs = true`、`token_capture.enabled = true`、`sequence_packing.fuse_loss = true`；训练分片直连 Gym Canonical Capture Ledger，避免通过 HTTP JSON 重复传输整段轨迹 token 与 logprob。
- **4 套多编码器视觉奖励与并行批处理加速**：支持单独 DINOv2、单独 DINOv3、DINOv2+DINOv3 等权融合，以及在 `threejs`/`blender` 3D 任务上融合 `1/3` Depth-Anything-V2 相对深度一致性奖励；客户端三路并发请求 `/images/score_batch`，Depth 独占 DINO 各 rank 之后的一个 Learner rank 并以 `batch_size=32` 批量推理。

---

## 一、如何启动（环境与依赖准备）

### 1. 目录与环境变量约定

可按以下约定准备目录，或在启动时通过配置文件、环境变量和命令行参数指定实际位置。

| 变量 / 默认路径 | 用途说明 |
| --- | --- |
| `./models/Qwen3.5-27B` | 基础策略模型（或 SFT 导出的 HuggingFace 权重目录） |
| `./models/dinov2-large` | DINOv2-Large 视觉编码器权重 |
| `./models/dinov3-vitl16-pretrain-lvd1689m` | DINOv3-ViT-L/16 视觉编码器权重（使用 DINOv3 奖励时需准备） |
| `./models/Depth-Anything-V2-Small-hf` | Depth-Anything-V2 深度估计权重（使用 Depth 奖励时需准备） |
| `./runtime/sandboxes/{web_svg_threejs,pythoncode,blender5,shell}` | HTML/SVG/Three.js、Python Chart、Blender 5.0.1 及离线 Shell 的隔离沙箱根目录 |
| `./runtime/assets/three.module.js` | 本地离线挂载的 Three.js ES Module 资源 |
| `V2C_AGENT_PYTHON` | Agent / 推理 / 配置生成使用的 Python 解释器（需安装 `aiohttp`、`pydantic`、`pyyaml`、`pillow`、`jinja2`、`openhands`、`nemo_gym`） |
| `V2C_LEARNER_PYTHON` | RL 训练 Learner / vLLM 使用的 Python 解释器（需安装 `nemo_rl`、`torch`、`megatron-core`、`vllm`、`ray`、`transformers`） |
| `runtime`、`V2C_LEARNER_RUNTIME` | 默认 `./runtime/learner`。准备时通过 site overlay 或 `V2C_LEARNER_RUNTIME` 指定一次即可。训练脚本读取已冻结的目录。 |
| `agent_runtime`、`V2C_AGENT_RUNTIME` | 默认 `./runtime/agent`，包含 `agent_venv/` 及 `OpenHands/`。准备前设置一次 `V2C_AGENT_RUNTIME` 即可供启动器和 Gym 共用；site overlay 也可为 Gym 单独指定环境。 |
| `V2C_RL_DEPENDENCIES` | 默认为仓库的 `3rdparty/`。需准备好 Gym、Megatron Bridge（含 Megatron-LM）和 Automodel 的源码目录并保留各自的 workspace 层级。 |
| `harness`、`ffmpeg_bin` | Harness 的 YAML/JSON 路径以及 FFmpeg 可执行文件所在目录。媒体子进程调用该目录中的 `ffmpeg` 与 `ffprobe`。 |
| `input_media_root` | 可选的媒体快照，通过 SHA256 定位输入及资源。否则使用各样本中填写的路径。 |

准备时运行时路径依次取自预设、`V2C_LEARNER_RUNTIME` / `V2C_AGENT_RUNTIME`、按传入顺序应用的 `--override` 文件，后者优先。训练启动时可用 `V2C_LEARNER_PYTHON` 单独选择控制进程解释器。运行前准备各节点可按相同绝对路径访问的模型、数据、渲染沙箱和运行时。训练驱动使用分开的 Python 3.13 环境（`mcore` / `mcore_fast` 和 `vllm` / `vllm_fast`），会读取运行时父目录的 `bootstrap/` 内的 CUDA 内核测试记录和安装前后的 Torch 快照。vLLM 记录必须覆盖实验配置中每个节点分配的 GPU 数量。各节点的 `NEMO_RL_UID_GID_POOL_CONFIG` 应设为本地站点配置的绝对路径。参见[运行时检查](src/vision2code_agentic_rl/runtime/environment.py)及[沙箱身份池](../../docs/vision2code-identity-pool.zh-CN.md)。

### 2. 环境自检与单元测试

在仓库根目录执行：

```bash
# 查看当前激活配置与检查 Harness 完整性
./v2c status
V2C_AGENT_PYTHON=/path/to/agent_python ./v2c doctor

# 运行 Harness、奖励路由与 12 套 RL 预设单元测试
V2C_AGENT_PYTHON=/path/to/agent_python ./v2c test
```

---

打包元数据中保留了历史别名 `vision2code-evaluate`，其目标模块未随本次源码提供。实际评测入口见[基准评测指南](../vision2code_bench/README.zh-CN.md)。

## 二、如何训练（含 RL 数据集格式）

### 1. RL 数据集格式规范（默认 `./data/rl/vision2code_v2.1`）

RL 训练数据由训练集目录（`train/`）和固定验证集目录（`validation/`）组成：

```text
data/rl/vision2code_v2.1/
├── train/
│   ├── train.jsonl          # 训练样本列表（每行一条 JSON）
│   └── manifest.json        # 训练集清单与 SHA256 校验
└── validation/
    ├── validation.jsonl     # 验证样本列表（每行一条 JSON）
    └── manifest.json        # 验证集清单与 SHA256 校验
```

#### (1) `train.jsonl` / `validation.jsonl` 单行样本格式

每行是一个 JSON 对象，仅包含输入媒体与任务元信息（不包含任何参考代码答案）：

```json
{
  "sample_id": "sample_0001",
  "task_group": "img2threejs",
  "modality": "image",
  "output": "threejs",
  "input_path": "/path/to/target.png",
  "input_sha256": "<输入媒体的实际 SHA256>",
  "task_instruction": null,
  "allowed_assets": {},
  "source_split": "train",
  "source_split_group_id": "sample_0001",
  "sampling_seed": 20261115,
  "agent_ref": {
    "type": "responses_api_agents",
    "name": "vision2code_agent"
  },
  "responses_create_params": {
    "model": "policy",
    "input": [
      {
        "role": "user",
        "content": "<由 configs/harness/task_prompts.yaml 解析得到的对应任务提示词>"
      }
    ]
  }
}
```

关键字段说明：
- `modality`：`"image"`（静态图像，`.png`/`.jpg`）或 `"video"`（动态视频，`.mp4`，训练时按 `2.0 FPS` 抽帧对齐时间轴）。
- `output`：目标代码类型，取值 `"svg"` | `"html"` | `"threejs"` | `"pythoncode"`（对应 Matplotlib/Python 图表） | `"blender"`。
- `source_split`：训练集填 `"train"`，验证集填 `"clean_dev"`。
- `allowed_assets`：可选字典 `{"asset_name.png": {"path": "...", "sha256": "...", "size": 1234}}`，挂载为沙箱只读资源。

#### (2) `manifest.json` 清单格式

- `train/manifest.json`：
  ```json
  {
    "records": 4000,
    "train_sha256": "<train.jsonl 文件的 SHA256>"
  }
  ```
- `validation/manifest.json`：
  ```json
  {
    "records": 128,
    "validation_sha256": "<validation.jsonl 文件的 SHA256>",
    "training_sha256": "<train.jsonl 文件的 SHA256>",
    "task_counts": {
      "img2svg": 32,
      "img2html": 32,
      "img2threejs": 32,
      "img2blender": 32
    }
  }
  ```

### 2. 奖励配置与 12 套预设矩阵

`configs/rewards/` 提供 4 种奖励配方：
1. `dinov2.yaml`：单独 DINOv2-Large CLS 余弦相似度（`448×448`）。
2. `dinov3.yaml`：单独 DINOv3-ViT-L/16 CLS 余弦相似度（`448×448`）。
3. `dino_v2_v3_half.yaml`：`0.5 * DINOv2 + 0.5 * DINOv3`。
4. `dino_v2_v3_depth_third.yaml`：在 `threejs` 与 `blender` 3D 任务上使用 `(DINOv2 + DINOv3 + Depth) / 3`，其余 2D 任务使用 `(DINOv2 + DINOv3) / 2`。

`configs/rl/` 提供全部 **12 套预设**（均默认开启 `sc` 与 `160k` 上下文）：

| 初始化权重与思考模式 | DINOv2 | DINOv3 | DINOv2+v3 (1/2) | DINOv2+v3+Depth (1/3 on 3D) |
| --- | --- | --- | --- | --- |
| **Qwen27B 原始权重 + `medium` (默认)** | `qwen27b_base_medium_dinov2` | `qwen27b_base_medium_dinov3` | `qwen27b_base_medium_dino_half` | `qwen27b_base_medium_dino_depth_third` |
| **Qwen27B 原始权重 + `none`** | `qwen27b_base_nothink_dinov2` | `qwen27b_base_nothink_dinov3` | `qwen27b_base_nothink_dino_half` | `qwen27b_base_nothink_dino_depth_third` |
| **SFT 权重后 + `medium`** | `qwen27b_sft_medium_dinov2` | `qwen27b_sft_medium_dinov3` | `qwen27b_sft_medium_dino_half` | `qwen27b_sft_medium_dino_depth_third` |

另外保留了 32 节点 × 8 卡的续训预设 `qwen27b_rl60_continue_nothink_dino_half_256gpu.yaml`。它从第 60 步的策略权重开始，使用尚未训练过的子集。使用时指定配套的 `model`（HF 模型及 tokenizer）、`pretrained_checkpoint_path`（Megatron Bridge 权重）、`best_warm_start_manifest`（审核清单）和训练/验证数据目录。清单内记录的路径和哈希值必须与实际文件一致。该预设指定的 Harness 在训练采样覆盖之前使用 top-p 0.95。

### 3. 生成实验目录

从仓库根目录运行。每次准备新的共享实验目录。`--freeze-source` 可选，指定后会将源码快照保存至 `source/RL/`。准备阶段核对 JSONL 摘要并写出 `configs/{rl.json,harness.json,dino_service.json,gym.yaml}`。

```bash
project=research/vision2code_agentic_rl
campaign="$PWD/outputs/rl_sft_medium_depth"
./v2c rl prepare \
  --settings "$project/configs/rl/qwen27b_sft_medium_dino_depth_third.yaml" \
  --model "$PWD/checkpoints/sft_qwen27b_medium/hf_final" \
  --campaign "$campaign" --freeze-source
```

可以通过一个或多个 `--override file.yaml` 覆盖数据路径、节点数和奖励模型配置。覆盖文件按顺序加载，`--model` 最后生效。嵌套字典只合并一层，若设置 `reward_config.depth`，请包含完整的 depth 配置。相对路径以启动工作目录为基准。以下示例保存为 `site.yaml`，使用时替换为实际目录。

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

### 4. 启动分布式训练

12 组基础/SFT 预设默认采用 16 节点 × 8 卡。可在准备实验时用 YAML 的 `num_nodes` 和 `gpus_per_node` 设置集群规模。在每个已分配的节点启动相同命令，其中 `NODE_RANK` 按节点分别设定。同一作业使用相同的主节点地址、节点数以及数字作业 ID。每次新作业使用新的 ID 和实验目录。

```bash
export MASTER_ADDR="rank0.example.org" NNODES=16 JOB_ID=1001
export NODE_RANK=0  # 每个节点单独设定，有效范围为 0 至 NNODES-1。
export NEMO_RL_UID_GID_POOL_CONFIG=/path/to/identity-pool.json
campaign="$PWD/outputs/rl_sft_medium_depth"
bash "$campaign/source/RL/research/vision2code_agentic_rl/scripts/train_rl.sh" \
  --campaign "$campaign"
```

未冻结源码的实验可用 `./v2c rl train --campaign "$campaign"` 启动。默认每 5 个优化步验证一次。`run/evaluations/` 存放验证指标，`checkpoints/` 保存可恢复的训练状态，`best_validation_checkpoint.json` 记录选中的最佳模型。参见[统一 Harness](configs/harness/README.zh-CN.md)与[基准评测](../vision2code_bench/README.zh-CN.md)。

### 5. 使用 3DCodeData 和远程奖励服务

这套预设使用 `img2blender` 任务。将训练和验证 Parquet 文件放在 CodingDINO 的
`data/3DCodeData-source/` 下。数据转换保留原有对象划分，把 Parquet 内嵌的第一张图
（`Image_005.png`）写入 `data/3DCodeData/images/` 供模型读取。评估服务器使用对象编号
查找完整参考数据。

```bash
pixi run --locked python -m vision2code_agentic_rl.training.prepare_3d_code_data \
  --train data/3DCodeData-source/3DCodeData_train_2000.parquet \
  --validation data/3DCodeData-source/3DCodeData_val_2000.parquet \
  --view-index 0 --seed 42 --output data/3DCodeData

pixi run --locked configure-rl-agent
pixi run --locked python -m vision2code_agentic_rl.training.rl_config \
  --settings research/vision2code_agentic_rl/configs/rl/qwen38_27b_medium_3d_code_data.yaml \
  --campaign outputs/3DCodeData-GRPO
pixi run --locked -e learner check-rl-config outputs/3DCodeData-GRPO/configs/rl.json
```

`configure-rl-agent` 将启动器使用的 agent 路径绑定到 Pixi 的 `default` 环境和现有
OpenHands 源码。`learner` 使用 NeMo RL 所需的 Transformers 5.12.1 来检查生成的配置。
正式启动仍需要训练节点上的 Megatron/vLLM 运行时及通过验证的 CUDA 记录。

训练在运行命令的机器上使用四张 GPU。更换训练起点时，在预设中修改 `model`，
或在生成实验配置时传入 `--model /path/to/checkpoint`。
在运行评分的机器上，从 3DCodePerception 启动
`pixi run reward-service --config configs/service-reward.yaml`。预设通过本机的
`127.0.0.1:8720` 访问 `POST /score-blend`，跨机器部署时将奖励服务转发到这个端口。
训练启动时会检查接口是否可用。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 JOB_ID=1001 \
  ./v2c rl train --campaign outputs/3DCodeData-GRPO
```

评分请求使用 multipart 表单。字段 `scene` 是完成提交对应的 `.blend` 文件，
`metadata` 是包含 `run_id`、`object_id`、`split`、`metric_weights`、
`chamfer_normalization` 和 `chamfer_temperature` 的 JSON。服务返回 JSON，
包含 `reward`、`status`、`executability`、`chamfer`、`dinov3`、`uni3d`
和 `uni3d_image`。有效场景使用 `status: scored`，后三种失败状态为
`execution_error`、`invalid_geometry` 和 `timeout`，此时奖励为零且相似度指标为 null。
训练和验证都使用服务返回的 `reward`。
