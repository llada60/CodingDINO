# Timeline
- Pixi environments installed and source forks pinned; all import checks passed.
- User clarified CodingDINO-Base, dataset link; confirmed paper means Qwen3.8 raw + harness.
- User authorized fresh local runtime deployment. Built and verified shell/Blender chroots, local ID manifest.
- Launched vLLM; model healthy, authentication inherited; fixed HTTP client bearer support. Started one-sample smoke.
- Latest user explicitly requested a dedicated script under temp/ and test commands, corrected target to CodingDINO-base. Delivered temp/run_codingdino_base_3dharness.{sh,py}; default 100 generate+score, --limit1 --no-score smoke, --score-only, --dry-run. Do not launch full100 merely to answer this script request.
- Script static/dry-run checks passed. Actual local chroots and pooled NumPy/Pillow analysis + Blender5.0.1 render passed. HTTP bearer regression tests4 passed. Export format check preserved assets and retained a non-submitted case.
- Existing background single-sample validation still running, last state12 tool actions/4 render attempts. Server and smoke PIDs above still relevant; no final100 scores. Script reuses verified existing service; auto scoring falls back to CPU if an existing server remains on8000, otherwise stops its own server and scores onCUDA.

## 2026-12-09 15:18 UTC
- Updated temp launcher for gbc1 -> existing dl1 model service, using reference launcher endpoint/environment conventions.
- Verified live /models: Qwen/Qwen3.8-27B, context229376; prepared all100 data/tokenizer assets without requiring Qwen shards.
- Added eight regression tests covering authenticated discovery, selection, context/identity guards, command forwarding/no local service lifecycle, offline scoring, manifest mismatch, and tokenizer-only preparation without shards. All passed; lint/shell/diff checks passed. No full benchmark launched.

## 2026-12-10
- Extended temp launcher for --model-name across compatible served checkpoints; kept fixed Harness, protected historical Base outputs, isolated other model IDs, preserved offline scoring and recorded real model provenance.
- All 16 launcher tests and lint/format/bash/dry-run/help/diff checks passed. Saved Harness bytes unchanged. No generation launched.
- Live dl1 currently exposes CodingDINO with 32768 context; fixed 163840 profile rejects it before setup/generation. Reported that server context must increase; did not alter remote service.
