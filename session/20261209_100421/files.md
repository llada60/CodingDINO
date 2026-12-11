# Files
Changed/added pixi.toml, pixi.lock, tools/pixi_runtime.py, tools/pixi_activate.sh, tools/pixi_sandboxes.py, tools/pixi_sources.json, Base YAML recipe, bilingual bench README, .gitignore/.gitattributes. Existing agent_python.sh supports Conda fontconfig. completion_http.py now forwards auth. All .pixi/ and runtime/sandboxes generated assets ignored.

Also added tools/pixi_3d_results.py and temp/run_codingdino_base_3dharness.{sh,py}; root inference wrapper now returns host-side artifact ownership to invoking user. Important: earlier already-running smoke used exec-only wrapper, so its metadata may remain root-owned0600; use sudo for status and return ownership after it finishes.

## Remote-serving update
- Changed temp/run_codingdino_base_3dharness.py and .sh: default dl1 endpoint, model discovery/overrides, explicit --local, --check-server, remote provenance, offline scoring.
- Changed tools/pixi_runtime.py: prepare-base3d --tokenizer-only.
- Updated research/vision2code_bench/README.md and README.zh-CN.md; added research/vision2code_bench/tests/test_base3d_launcher.py.
