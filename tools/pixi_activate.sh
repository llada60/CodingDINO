#!/usr/bin/env bash
# Source this through Pixi; preserve site-specific paths supplied by the caller.
export V2C_AGENT_PYTHON="$CONDA_PREFIX/bin/python"
export V2C_UV_BIN="$CONDA_PREFIX/bin/uv"
export V2C_AGENT_RUNTIME="${V2C_AGENT_RUNTIME:-$PIXI_PROJECT_ROOT/.pixi/agent}"
export V2C_OPENHANDS_SOURCE="${V2C_OPENHANDS_SOURCE:-$PIXI_PROJECT_ROOT/.pixi/sources/OpenHands}"
export V2C_CAIRO_ROOT="${V2C_CAIRO_ROOT:-$CONDA_PREFIX}"
export V2C_STATE_ROOT="${V2C_STATE_ROOT:-$PIXI_PROJECT_ROOT/.cache/vision2code}"
export V2C_BLENDER="${V2C_BLENDER:-$HOME/3DHarnessBench/tools/blender-5.1.2-linux-x64/blender}"
if [[ -f "$PIXI_PROJECT_ROOT/.pixi/runtime/identity-pool.json" ]]; then
  export NEMO_RL_UID_GID_POOL_CONFIG="${NEMO_RL_UID_GID_POOL_CONFIG:-$PIXI_PROJECT_ROOT/.pixi/runtime/identity-pool.json}"
fi
export HF_HUB_CACHE="${HF_HUB_CACHE:-$PIXI_PROJECT_ROOT/.cache/huggingface/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$PIXI_PROJECT_ROOT/.cache/huggingface/xet}"
export TORCH_HOME="${TORCH_HOME:-$PIXI_PROJECT_ROOT/.cache/torch}"
export OPENHANDS_FORCE_VISION=1
export LITELLM_LOCAL_MODEL_COST_MAP=True
export LOG_LEVEL=CRITICAL
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
v2c_pixi_src="$PIXI_PROJECT_ROOT/research/vision2code_agentic_rl/src"
export PYTHONPATH="$V2C_OPENHANDS_SOURCE:$v2c_pixi_src/vision2code_agentic_rl/harness/vision2code_harness_v1/vendor:$v2c_pixi_src:$PIXI_PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
unset v2c_pixi_src
