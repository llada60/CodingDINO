# CodingDINO 六项评测

[English](README.md) | **简体中文**

本指南对应 Agentic RL 权重的 `vision2code_harness_v1` 评测流程。先准备数据、运行时与评分依赖，再按[多节点评测指南](harness_v1_eval/README.zh-CN.md)冻结 cohort，运行生成、评分与汇总。

## Pixi 单机运行环境

在仓库根目录使用 `pixi.toml` 和 `pixi.lock`。三个环境分别管理 Harness、
vLLM 服务和 3DHarnessBench 官方评分，避免混装训练依赖与各评分器的 CUDA 包。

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

`setup-sources` 将固定版本的 OpenHands CodexAgent 源码放在
`.pixi/sources/OpenHands`；score 环境使用 `locks/official-repos.json` 中固定的
3DHarnessBench、Uni3D 和适配补丁。OpenHands 按原启动器的源码路径方式加载，
其 Harness 所需 Python 依赖由 Pixi 管理，不安装 PyPI 上不同版本的完整应用。
该 OpenHands 提交来自 NeMo Gym 的 SWE agent 配置，并非原评测环境的归档快照。

`pixi run configure` 首次生成 `.pixi/config/harness.yaml`，之后保留本地修改。
编辑其中的 `shell_base`、`runtime_profiles.blender.config.jail` 和
`context_tokenizer`，或在首次生成前设置 `V2C_SANDBOX_ROOT`、`MODEL_DIR`。
使用外部 OpenHands 可设置 `V2C_OPENHANDS_SOURCE`。
`NEMO_RL_UID_GID_POOL_CONFIG` 仍须指向本站已有的沙箱身份池配置。
Pixi 的 Python 包和系统库不能代替受限 shell/Blender rootfs 或宿主机 chroot 权限；
`doctor` 会明确报告缺失资产并返回非零状态。
没有现成部署时，可运行 `pixi run setup-sandboxes`：它通过已有的 `sudo -n`
权限在 `runtime/sandboxes/` 创建离线分析 shell 和 Blender 5.0.1 rootfs，
并在 `.pixi/runtime/` 登记新的本站 UID/GID 预留及租约配置。这些新预留明确标记
为 `pixi_site_reservation`，不冒充原集群历史身份。部署会实际验证隔离、NumPy/Pillow
分析命令及 Blender 立方体渲染；重复调用复用已部署的文件系统。

```bash
# 服务任务默认 TP2、32k 上下文；按实际 GPU 数量和显存覆盖。
pixi run -e serve serve --model /absolute/path/to/CodingDINO-model \
  --tensor-parallel-size 4 --max-model-len 163840

# 复用本仓库的 Harness v1。首次运行前准备上述沙箱和身份池。
pixi run infer --input /absolute/path/to/Image_005.png --task blender \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model CodingDINO \
  --thinking none --context-tokens 32768 --output /absolute/path/to/new-output

pixi run -e score score-help
pixi run -e score export-3d --help
```

`score-3d` 透传官方 `metrics.evaluate` 参数。默认 Blender 是
`~/3DHarnessBench/tools/blender-5.1.2-linux-x64/blender`，可用 `V2C_BLENDER`
或 `--blender` 覆盖。此宿主机二进制用于官方评分，不是 Harness 的沙箱目录；
Harness 模板仍要求 Blender 5.0.1。32k 调试、不同 Blender 或不同采样参数的成绩
应独立记录，不能视为完整复现本文的 160k 正式协议。
模型和数据下载是显式任务 `download-model`、`download-3d-data`；安装环境不会下载权重。

### 在相同 Harness 下对比不同模型的 3DHarnessBench 表现

论文的 CodingDINO-Base 指**原始 Qwen3.8-27B 加交互式 Harness**，不是 RL 发布权重。
独立入口为仓库根目录下的 `temp/run_codingdino_base_3dharness.sh`，也可指定其他服务端
checkpoint，使用完全相同的 medium/160k Harness 进行评估：

```bash
# 检查执行计划
bash temp/run_codingdino_base_3dharness.sh --dry-run
# 检查 dl1 服务和模型，无需启动生成
bash temp/run_codingdino_base_3dharness.sh --check-server
# 一条样本，先验证生成闭环
bash temp/run_codingdino_base_3dharness.sh --limit 1 --no-score
# 完整 100 条生成、提交导出和官方评分
bash temp/run_codingdino_base_3dharness.sh
# 检查其他服务端的指定模型，名称须与 /v1/models 返回的 id 完全一致
bash temp/run_codingdino_base_3dharness.sh \
  --base-url https://your-server/v1 --model-name my-checkpoint --check-server
# 同样的 Harness 下完整评估该模型
bash temp/run_codingdino_base_3dharness.sh \
  --base-url https://your-server/v1 --model-name my-checkpoint --concurrency 4
```

在 **gbc1** 上运行，默认连接 dl1 已启动的
`https://8000--main--dl1--wenri.b3.hk/v1`，自动发现唯一的 served model ID。
`--base-url`、`--model-name` 分别选择服务地址和模型名；服务器提供多个模型时必须指定名称。
远程模式允许非原始 Qwen3.8-27B 权重。服务须兼容现有 Qwen 风格的多模态、工具调用和
medium 思考请求，并报告至少 163840 tokens 上下文。提示词、几何辅助库、渲染、采样和
交互预算保持一致。与参考启动器一致，支持
`QWEN3_OPENAI_BASE_URL` / `VLLM_OPENAI_BASE_URL` 和 `QWEN3_MODEL` / `VLLM_MODEL_NAME`。
环境变量优先于本仓库 `.env`，再读取 `~/3DHarnessBench/.env`；认证使用
`VLLM_API_KEY` 或 `OPENAI_API_KEY`。

Harness、Blender 渲染和官方评分在 gbc1 执行，不会启动或停止 dl1 服务。
本机 `~/models/Qwen3.8-27B` 仅需 config/tokenizer 资源，无需完整权重分片。
脚本链接 `~/3DHarnessBench/data/benchmark` 并复用其 HF 指标缓存。
显式传 `--local` 才会启动或验证本机服务，此模式要求完整本机权重，且只停止自身启动的服务。
`--device auto` 默认使用本机 CUDA；若本机 8000 端口仍被占用，则用 CPU 评分。
可用 `--device cuda` / `cpu` 指定。
`--score-only` 只评分，`--run-dir` 可指定本 repo 的 `outputs/` 下的新目录。
相同目录仅在模型、输入及 Harness 配置相同时恢复已有结果。
原始 `Qwen/Qwen3.8-27B` 仍使用 `outputs/CodingDINO-Base/medium_160k/`。
其他模型默认保存到 `outputs/3DHarnessBench/<安全模型名>-<名称哈希>/medium_160k/`，
脚本会打印准确路径；子集使用 `_n<N>` 后缀。运行清单记录真实模型名、服务地址、远端
权重标识、输入与 Harness 哈希。相同名称在不同服务器代表不同 checkpoint 时，用
`--run-dir` 分开保存。离线 `--score-only` 可搭配 `--model-name` 找到该模型的默认目录，
或通过 `--run-dir` 指定已有目录；显式模型名必须与保存的记录一致。原有 Base 清单兼容。
其中 `official/coverage.json`
保留全部样本和未提交数量；少量样本测试不能作为论文的全量成绩。

配置源为 `configs/codingdino-base-3dharness.yaml`，采用当前仓库的 medium/160k
协议：temperature 0.6、top-p 0.95、每轮 4096 thinking tokens、最多 6 次渲染。
该配置不是原论文 Base 运行环境的归档；比较论文数值时保留 OpenHands、TP2/A6000、
采样和推理引擎等差异记录。论文 Base 的全量 headline 值为 SigLIP2 0.450 和
Uni3D I-3D 0.147，另有仅有效输出的诊断表，二者分母不同。
[论文 §4.2 / 表 8](https://arxiv.org/html/2611.40817#S4.SS2)

## 权重、配置与数据

- **模型**：`--model-weights` 指向可用于 vLLM 的 Hugging Face 权重目录。RL Step-60 原生导出另需通过 `--gdn-export-root` 指定含 GDN RMSNorm 增量的导出目录。`Mix60BenchWorker` 恢复 48 层 GDN 参数并检查哈希。原始 Megatron checkpoint 用于续训或导出。详见[训练指南](../vision2code_agentic_rl/README.zh-CN.md)。
- **输入**：`--cohort` 指向含 1,723 条记录的冻结 JSON 清单。所有节点必须可访问其中的输入文件和允许使用的素材。数据索引中 `private_references` 内的参考源码与标注仅供评分使用。参见[数据目录历史](docs/data-catalog-history.zh-CN.md)。
- **运行时**：复制 `harness_v1_eval/paths.example.json`，按实际环境填写 tokenizer、沙箱、浏览器、Blender、推理环境与双 DINO 权重路径，用 `--paths` 传入。
- **官方评分**：复制 `configs/local.example.json`，填写所有节点可读的绝对路径。以下命令在本目录执行。请将 `OFFICIAL` 改为已编辑的配置文件位置。

```bash
OFFICIAL=/absolute/path/to/local.json
python scripts/bootstrap_repos.py --config "$OFFICIAL"
python scripts/doctor.py --config "$OFFICIAL"
```

评分数据根目录由 `data_root` 指定。`repos` 用于检出固定版本的官方仓库，`models` 包含离线指标权重，`dinov2_large` 与 `dinov3_large` 指定各自编码器，`runtime_root` 保存独立评分环境和缓存，`agent_runtime` 提供 agent 环境。另需配置 `ffmpeg`、`blender`、`cairo`、`cuda_compat`、`torch_libraries` 和本仓库的 `nemo_rl` 路径。启动评测时用 `--official-config "$OFFICIAL"` 传入同一文件。依赖和缓存布局见[环境说明](docs/environment.zh-CN.md)。

## 六个评测集与思考模式

### 1. 六大评测集（固定 1,723 条 Cohort）

| 评测集 | 任务类型 | 总样本数 | 可用输入 | 缺失输入 | 目标产物 |
| --- | --- | ---: | ---: | ---: | --- |
| [`3dharnessbench`](https://huggingface.co/datasets/lingada/3DHarnessBench) | `img2blender` | 100 | 100 | 0 | Blender 5.0.1 `scene.py` |
| [`cc_hard`](https://huggingface.co/datasets/xcodemind/CC-HARD) | `img2web` | 128 | 128 | 0 | HTML/CSS/JS `index.html` |
| [`vfig`（ID + OOD）](https://huggingface.co/datasets/QijiaHe/VFIG-Bench) | `img2svg` | 598 | 598 | 0 | SVG `result.svg` |
| [`animweb_bench_official`](https://huggingface.co/datasets/starry1001/AnimWeb-Bench) | `video2web` | 124 | 124 | 0 | 动态网页 `index.html` |
| [`code2video_compass_v2v`](https://huggingface.co/datasets/code2video-compass/Code2Video-Compass) | `video2code` | 693 | 525 | 168 | 动态可视化网页 `index.html` |
| [`drawai_bench`（Lite v2.0.0）](https://huggingface.co/datasets/caopu/DrawAI-Bench-Lite) | `img2svg` | 80 | 80 | 0 | 可编辑学术图表 SVG `result.svg` |
| **合计** | — | **1,723** | **1,555** | **168** | — |

> `code2video_compass_v2v` 的 168 条公开源不可下载样本保留为 `missing_input` 记录，不发起模型请求，也不计作模型失败。

### 2. `vision2code_harness_v1` 统一 160k 评测协议

- **上下文与工具预算**：`context_tokens = 163840`（`160k`，vLLM 精确服务端上下文计量 `context_budget_source = "vllm"`）、`max_output_tokens = 163840`、`max_model_calls = 100`、`max_tool_calls = 100`、`max_renders = 6`、仅显式有效 `finish` 计为提交（无超时强制自动提交）。
- **采样与推理引擎对齐**：`temperature = 0.6`、`top_p = 0.95`、MTP 3-token 投机解码、Prefix Caching 开启、固定 8K KV 分区 FA4 注意力与 `Mix60BenchWorker` 原生 GDN 权重恢复。
- **思考档位定义**：
  - **`medium` (`medium_160k`)**：`enable_thinking = true, preserve_thinking = true, reasoning_effort = "medium"`，单轮思考上限 `thinking_budget_tokens = 4096`，单轮生成上限 `max_turn_tokens = 16384`。
  - **`xhigh` (`xhigh_160k`)**：`enable_thinking = true, preserve_thinking = true, reasoning_effort = "xhigh"`（注入 Qwen 原生 `xhigh` 深度推理系统指令），单轮思考上限 `thinking_budget_tokens = 8192`，单轮生成上限 `max_turn_tokens = 24576`（预留完整 `16384` 代码生成空间，同时防止单轮过度思考耗尽 `160k` 多轮追加上下文，最大化有效提交完整度）。
  - **`none` (`none_160k`)**：`enable_thinking = false`，单轮生成上限 `max_turn_tokens = 16384`。

---

## 256 卡评测配置

原部署使用 32 个八卡节点。生成、渲染与官方评分的配置如下。

1. **跨模式 256 卡统一推理池（64 × TP4 vLLM 实例共享池）**：
   `medium_160k` 与 `xhigh_160k` 共享同一份 RL Step-60 权重与 `163840` 上下文配置（仅请求级 `chat_template_kwargs.reasoning_effort` 与 `thinking_token_budget` 不同）。32 节点 × 2 个 TP4 实例（共 64 个实例、256 张 H800）共同消费同一个跨模式原子队列（`3,110` 条有效任务），彻底消除分半部署时快模式提前结束导致的 128 卡空转。
2. **高并发异步轨迹与渲染/推理深度重叠**：
   单实例 `max_num_seqs = 24`（全集群 `1,536` 并发生成槽位，0 KV 抢占），单节点开启 `actor_concurrency = 64`（全集群 **`2,048` 条多轮轨迹并发**）与 `render_concurrency = 24`（全集群 **`768` 路并发沙箱渲染**），在轨迹等待 Blender/浏览器渲染时自动填满 GPU 推理批次；新轨迹按**节点内最少活跃轨迹粘性路由**绑定本地 TP4 实例，兼顾负载均衡与 100% Prefix Cache 命中率。
3. **LPT（最长耗时优先）全局任务调度**：
   按 `xhigh` 长视频/3D Blender $\rightarrow$ `medium` 长视频/3D Blender $\rightarrow$ 网页/图表 $\rightarrow$ 快速单图 VFIG SVG 严格降序排列任务队列，重型多轮视频与 3D 样本在 $t=0$ 立即铺满 256 卡，尾部由轻量 SVG 平滑填平，消除长尾单卡等待。
4. **流式双 DINO 原生计分 + 节点本地 `/tmp` 编译与沙箱缓存复用**：
   每节点 `score_daemon.py` 常驻 `cuda:0` 实时流式计算已完成轨迹的 `DINOv2-L` 与 `DINOv3-L` 分数，生成结束即完成全部原生指标；自动复用 `/tmp` 下的 Triton/Inductor/vLLM 编译缓存与只读沙箱镜像。
5. **256 卡动态抢占式官方六集评分池（`fast_official_scorer.py`）**：
   全部 32 节点 × 8 卡 = 256 个独立 GPU 评分进程通过共享文件系统上的原子目录锁动态抢占 `medium` + `xhigh` 共 `322` 个官方评分分片（优先启动 `3dharnessbench` 24 并发 Blender 与 256 个细粒度 `video` 分片，`render_videos.py` 帧池并发提升至 `8`），Rank 0 同步运行 32 并发 `DrawAI` 官方 9 项客观规则评估。

---


## 执行与产物

按[多节点指南](harness_v1_eval/README.zh-CN.md)依次执行准备、生成、官方评分与汇总。`--output` 应为所有节点可见、尚不存在的目录。可选 `--modes none medium xhigh`。产物包括：

- `inputs.jsonl` 和 `inputs/`：全部记录的索引与 1,555 份可用输入的归档。
- `campaign_summary.json`：各模式终态、原生 DINOv2-L、DINOv3-L、混合分数与官方指标汇总。
- `<mode>/reports/progress.json`、`<mode>/reports/progress.md`：逐评测集的覆盖率和指标；`<mode>/official_drawai_rules/summary.json` 为 DrawAI 九项客观规则结果。

[官方指标与覆盖率](docs/metrics.zh-CN.md) · [DrawAI](docs/drawai.zh-CN.md) · [视频数据与历史工作流](docs/evaluation.zh-CN.md) · [160k 配置](docs/160k.zh-CN.md)

## 主模型评测日志

[Hugging Face](https://huggingface.co/Skywalker0410/CodingDINO-evallog) · [ModelScope](https://www.modelscope.ai/models/Skywalker0410/CodingDINO-evallog)
