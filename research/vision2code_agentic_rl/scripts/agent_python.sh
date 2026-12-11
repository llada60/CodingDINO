#!/usr/bin/env bash
# Portable Python launcher for Vision2Code Harness v1 agent/inference/preparation commands.
set -euo pipefail

v2c_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
v2c_repo="$(cd "$v2c_project/../.." && pwd)"
v2c_agent_runtime="${V2C_AGENT_RUNTIME:-$v2c_repo/runtime/agent}"
v2c_dependencies="${V2C_RL_DEPENDENCIES:-${SVG_RL_DEPENDENCIES:-$v2c_repo/3rdparty}}"
v2c_uv="${V2C_UV_BIN:-uv}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$v2c_project/src/vision2code_agentic_rl/harness/vision2code_harness_v1/vendor:$v2c_project/src:$v2c_repo:$v2c_agent_runtime/OpenHands:$v2c_dependencies/Gym-workspace/Gym${PYTHONPATH:+:$PYTHONPATH}"
export OPENHANDS_FORCE_VISION=1 LOG_LEVEL=CRITICAL LITELLM_LOCAL_MODEL_COST_MAP=True
export DIVERSIFY_TOOL_NAMES=false CAMEL_CASE_TOOL_NAMES=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

v2c_cairo="${V2C_CAIRO_ROOT:-$v2c_repo/runtime/learner/cairo}"
if [[ -d "$v2c_cairo/lib" ]]; then
  export LD_LIBRARY_PATH="$v2c_cairo/lib:${LD_LIBRARY_PATH-}"
  if [[ -f "$v2c_cairo/fonts.conf" ]]; then
    export FONTCONFIG_FILE="$v2c_cairo/fonts.conf" FONTCONFIG_PATH="$v2c_cairo"
  elif [[ -f "$v2c_cairo/etc/fonts/fonts.conf" ]]; then
    export FONTCONFIG_FILE="$v2c_cairo/etc/fonts/fonts.conf" FONTCONFIG_PATH="$v2c_cairo/etc/fonts"
  fi
fi

if [[ -n "${V2C_AGENT_PYTHON:-}" ]]; then
  v2c_py="$V2C_AGENT_PYTHON"
elif [[ -x "$v2c_agent_runtime/agent_venv/bin/python" ]]; then
  v2c_py="$v2c_agent_runtime/agent_venv/bin/python"
else
  v2c_py="python3"
fi

if command -v "$v2c_uv" >/dev/null 2>&1 && [[ "$v2c_py" != "python3" ]]; then
  exec "$v2c_uv" run --no-project --offline --python "$v2c_py" python -B "$@"
fi
exec "$v2c_py" -B "$@"
