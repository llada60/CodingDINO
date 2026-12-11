#!/usr/bin/env bash
# Evaluate a served model with the same medium/160k interactive Harness v1.
# Example: bash temp/run_codingdino_base_3dharness.sh \
#   --base-url https://server/v1 --model-name my-model --concurrency 4
# Defaults to dl1 and auto-discovers its sole model; --local manages the Base server.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir/.."
exec pixi run -e default python "$script_dir/run_codingdino_base_3dharness.py" "$@"
