# Handoff
Read session_state.md, inspect smoke/server receipts and processes; verify current state. Finish actual smoke, auth tests, Base export/scoring tasks and updated docs. User explicitly wants environment self-configured; do not ask for sandbox paths again. Do not expose inherited API keys.

## Latest: gbc1 -> dl1 remote launcher
User asked to update scripts, completed. Default bash temp/run_codingdino_base_3dharness.sh now orchestrates all100 on gbc1 using live dl1 API, auto-discovers Qwen/Qwen3.8-27B (229376 context). --check-server verifies only; --local explicitly opts into previous local mode. No full benchmark launched this turn. Eight tests plus lint/syntax/dry-run passed. Refer latest session_state.md update; earlier local PID notes are historical, not current host/service verification.
