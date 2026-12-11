# SPDX-License-Identifier: Apache-2.0
"""Check model selection, isolated outputs and offline scoring without generation."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

import pytest
import yaml

from temp import run_codingdino_base_3dharness as launcher
from tools import pixi_runtime


@pytest.fixture
def registry(monkeypatch):
    """Serve vLLM model metadata from another filesystem namespace."""
    cards = [
        {
            "id": "remote-base",
            "root": "/dl1/models/Qwen3.8-27B",
            "max_model_len": 229376,
        }
    ]
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": cards}).encode())

        def log_message(self, *_args):
            pass

    monkeypatch.setenv("VLLM_API_KEY", "registry-test-key")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", cards, requests
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_remote_discovery_uses_auth_and_remote_root(registry):
    url, cards, requests = registry
    assert launcher.model_card(url, model_name=None, local=False) == cards[0]
    assert requests == [("/v1/models", "Bearer registry-test-key")]


def test_multiple_models_require_explicit_selection(registry):
    url, cards, _ = registry
    cards.append({"id": "another-model", "root": "/dl1/other", "max_model_len": 32768})
    with pytest.raises(RuntimeError, match="--model-name"):
        launcher.model_card(url, model_name=None, local=False)
    assert launcher.model_card(url, model_name="remote-base", local=False) == cards[0]


def test_missing_model_reports_available_ids(registry):
    url, _, _ = registry
    with pytest.raises(RuntimeError, match="Requested model 'missing'.*remote-base"):
        launcher.model_card(url, model_name="missing", local=False)


def test_remote_checkpoint_is_accepted_but_short_context_fails(registry):
    url, cards, _ = registry
    cards[0]["root"] = "/dl1/checkpoints/CodingDINO-RL"
    assert launcher.model_card(url, model_name="remote-base", local=False) == cards[0]
    cards[0]["max_model_len"] = 32768
    with pytest.raises(RuntimeError, match="at least 163840"):
        launcher.model_card(url, model_name=None, local=False)


def test_managed_local_mode_still_requires_base_weights(registry):
    url, cards, _ = registry
    cards[0]["root"] = "/dl1/checkpoints/CodingDINO-RL"
    with pytest.raises(RuntimeError, match="original local Qwen3.8-27B"):
        launcher.model_card(url, model_name="remote-base", local=True)


@pytest.fixture
def prepared_run(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "cohort.json").write_text(
        json.dumps(
            [
                {
                    "sample_id": "test",
                    "original_id": "test",
                    "input_sha256": "input-hash",
                },
            ]
        )
    )
    (prepared / "harness.yaml").write_text("context_tokens: 163840\n")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "PREPARED", prepared)
    monkeypatch.setattr(launcher, "load_dotenv", lambda *_args, **_kwargs: None)
    for name in (
        "QWEN3_MODEL",
        "VLLM_MODEL_NAME",
        "QWEN3_OPENAI_BASE_URL",
        "VLLM_OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    return tmp_path / "outputs/run"


def test_default_generation_starts_local_vllm(prepared_run, monkeypatch):
    monkeypatch.setenv("QWEN3_OPENAI_BASE_URL", "https://stale.example/v1")
    monkeypatch.setenv("VLLM_OPENAI_BASE_URL", "https://other.example/v1")
    monkeypatch.setenv("QWEN3_MODEL", "stale-model")
    commands = []
    monkeypatch.setattr(launcher, "run", lambda *args: commands.append(list(args)))
    discovery = Mock(side_effect=[None, {"id": launcher.MODEL}])
    monkeypatch.setattr(launcher, "model_card", discovery)
    server = Mock()
    server.poll.return_value = None
    popen = Mock(return_value=server)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    stop = Mock()
    monkeypatch.setattr(launcher, "stop", stop)
    monkeypatch.setattr(
        "sys.argv",
        ["base3d", "--limit", "1", "--no-score", "--run-dir", str(prepared_run)],
    )

    launcher.main()

    assert ["pixi", "install", "--locked", "-e", "serve"] in commands
    assert ["pixi", "run", "prepare-3d-base"] in commands
    assert popen.call_args.args[0][:5] == ["pixi", "run", "-e", "serve", "serve-3d-base"]
    assert discovery.call_count == 2
    discovery.assert_called_with(
        launcher.LOCAL_BASE_URL, model_name=launcher.MODEL, local=True
    )
    inference = next(command for command in commands if "infer" in command)
    assert inference[inference.index("--endpoint") + 1] == (
        launcher.LOCAL_BASE_URL + "/chat/completions"
    )
    stop.assert_called_once_with(server)


@pytest.mark.parametrize("model_name", ["remote-base", "finetuned/blender-9b-step1612"])
def test_remote_generation_forwards_model_and_never_manages_server(
    prepared_run, registry, monkeypatch, model_name
):
    url, cards, _ = registry
    cards[0].update(id=model_name, root="/dl1/checkpoints/selected-model")
    cards.append({"id": "unselected", "root": "/other", "max_model_len": 32768})
    commands = []
    monkeypatch.setattr(
        launcher, "run", lambda *args: commands.append(list(map(str, args)))
    )
    popen = Mock(side_effect=AssertionError("Remote serving must not start a process"))
    killpg = Mock(side_effect=AssertionError("Remote serving must not stop a process"))
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher.os, "killpg", killpg)
    monkeypatch.setattr(launcher, "server_port_in_use", lambda: False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "base3d",
            "--base-url",
            url + "/chat/completions",
            "--model-name",
            model_name,
            "--limit",
            "1",
            "--run-dir",
            str(prepared_run),
        ],
    )
    launcher.main()
    installs = [command for command in commands if command[:2] == ["pixi", "install"]]
    assert installs == [
        ["pixi", "install", "--locked", "-e", name]
        for name in ("default", "sandbox", "score")
    ]
    assert ["pixi", "run", "prepare-3d-base", "--tokenizer-only"] in commands
    inference = next(command for command in commands if "infer" in command)
    assert inference[inference.index("--model") + 1] == model_name
    assert inference[inference.index("--endpoint") + 1] == url + "/chat/completions"
    scoring = next(command for command in commands if "score-3d" in command)
    assert scoring[scoring.index("--device") + 1] == "cuda"
    manifest = json.loads((prepared_run / "run_manifest.json").read_text())
    assert manifest["model"] == model_name
    assert manifest["serving"]["model"] == model_name
    assert manifest["weights"] == "/dl1/checkpoints/selected-model"
    popen.assert_not_called()
    killpg.assert_not_called()


def test_discovery_isolates_model_outputs_and_keeps_harness(
    prepared_run, registry, monkeypatch
):
    url, cards, _ = registry
    monkeypatch.setattr(launcher, "run", lambda *_args: None)
    for model_name in ("org/model", "org_model"):
        cards[0].update(id=model_name, root=f"/models/{model_name}")
        monkeypatch.setattr(
            "sys.argv", ["base3d", "--base-url", url, "--limit", "1", "--no-score"]
        )
        launcher.main()
        folder = launcher.default_run_dir(model_name, 1)
        assert folder.is_relative_to(prepared_run.parent / "3DHarnessBench")
        manifest = json.loads((folder / "run_manifest.json").read_text())
        assert manifest["model"] == model_name
        assert (folder / "harness.yaml").read_bytes() == (
            launcher.PREPARED / "harness.yaml"
        ).read_bytes()
    assert launcher.default_run_dir("org/model", 1) != launcher.default_run_dir(
        "org_model", 1
    )
    assert launcher.default_run_dir("Qwen/Qwen3.8-27B", 100) == (
        launcher.ROOT / "outputs/CodingDINO-Base/medium_160k"
    )


def test_score_only_preserves_remote_provenance_without_server(
    prepared_run, monkeypatch
):
    serving = {
        "base_url": "https://vllm.example/v1",
        "model": "remote-base",
        "root": "/dl1/models/Qwen3.8-27B",
        "max_model_len": 229376,
    }
    launcher.prepare_run(prepared_run, 1, serving=serving, score_only=False)
    saved = (prepared_run / "run_manifest.json").read_bytes()
    commands = []
    monkeypatch.setattr(
        launcher, "run", lambda *args: commands.append(list(map(str, args)))
    )
    monkeypatch.setattr(
        launcher, "model_card", Mock(side_effect=AssertionError("Offline scoring"))
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "base3d",
            "--score-only",
            "--limit",
            "1",
            "--device",
            "cpu",
            "--run-dir",
            str(prepared_run),
        ],
    )
    launcher.main()
    assert not any("infer" in command for command in commands)
    assert any("score-3d" in command for command in commands)
    assert (prepared_run / "run_manifest.json").read_bytes() == saved


def test_score_only_rejects_another_model(prepared_run, monkeypatch):
    launcher.prepare_run(
        prepared_run,
        1,
        serving={"root": "/models/checkpoint", "model": "model-a"},
        score_only=False,
    )
    monkeypatch.setattr(
        launcher, "model_card", Mock(side_effect=AssertionError("Offline scoring"))
    )
    monkeypatch.setattr(
        launcher, "run", Mock(side_effect=AssertionError("Reject before setup"))
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "base3d",
            "--score-only",
            "--model-name",
            "model-b",
            "--limit",
            "1",
            "--run-dir",
            str(prepared_run),
        ],
    )
    with pytest.raises(RuntimeError, match="saved run uses model 'model-a'"):
        launcher.main()


def test_score_only_finds_named_model_without_server(prepared_run, monkeypatch):
    folder = launcher.default_run_dir("my-checkpoint", 1)
    launcher.prepare_run(
        folder,
        1,
        serving={"root": "/models/checkpoint", "model": "my-checkpoint"},
        score_only=False,
    )
    saved = (folder / "run_manifest.json").read_bytes()
    commands = []
    monkeypatch.setattr(
        launcher, "run", lambda *args: commands.append(list(map(str, args)))
    )
    monkeypatch.setattr(
        launcher, "model_card", Mock(side_effect=AssertionError("Offline scoring"))
    )
    monkeypatch.setattr(launcher, "server_port_in_use", lambda: False)
    monkeypatch.setattr(
        "sys.argv",
        ["base3d", "--score-only", "--model-name", "my-checkpoint", "--limit", "1"],
    )
    launcher.main()
    scoring = next(command for command in commands if "score-3d" in command)
    assert scoring[scoring.index("--output-dir") + 1] == str(folder / "official")
    assert (folder / "run_manifest.json").read_bytes() == saved


def test_empty_explicit_model_name_is_rejected(prepared_run, monkeypatch):
    monkeypatch.setattr(
        launcher,
        "model_card",
        Mock(side_effect=AssertionError("Reject before discovery")),
    )
    monkeypatch.setattr("sys.argv", ["base3d", "--model-name", ""])
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == 2


def test_existing_base_manifest_is_preserved_on_resume(prepared_run):
    serving = {"root": "Qwen/Qwen3.8-27B", "model": "Qwen/Qwen3.8-27B"}
    launcher.prepare_run(prepared_run, 1, serving=serving, score_only=False)
    path = prepared_run / "run_manifest.json"
    legacy = json.loads(path.read_text())
    legacy["model"] = launcher.MODEL
    path.write_text(json.dumps(legacy, indent=2) + "\n")
    saved = path.read_bytes()
    launcher.prepare_run(prepared_run, 1, serving=serving, score_only=False)
    assert path.read_bytes() == saved


def test_remote_preparation_needs_tokenizer_assets_without_weight_shards(
    tmp_path, monkeypatch
):
    template = pixi_runtime.PROJECT / "configs/harness/vision2code_harness_v1.yaml"
    recipe = yaml.safe_load(
        (pixi_runtime.BENCH / "configs/codingdino-base-3dharness.yaml").read_text()
    )
    data = tmp_path / "data-source"
    image = data / "test/color_renders/Image_005.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"input-image")
    model = tmp_path / "tokenizer-source"
    model.mkdir()
    for name in (
        "config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "preprocessor_config.json",
    ):
        (model / name).write_text("{}")
    recipe.update(data_source=str(data), model_source=str(model), expected_samples=1)
    bench = tmp_path / "bench"
    (bench / "configs").mkdir(parents=True)
    (bench / "configs/codingdino-base-3dharness.yaml").write_text(
        yaml.safe_dump(recipe)
    )
    site = tmp_path / ".pixi/config"
    site.mkdir(parents=True)
    (site / "harness.yaml").write_text(template.read_text())
    monkeypatch.setattr(pixi_runtime, "ROOT", tmp_path)
    monkeypatch.setattr(pixi_runtime, "BENCH", bench)
    pixi_runtime.prepare_base3d(tokenizer_only=True)
    prepared = json.loads(
        (site / "codingdino-base-3dharness/prepared.json").read_text()
    )
    assert prepared["samples"] == 1
    assert prepared["tokenizer_only"] is True
    assert prepared["weight_shards"] is None
    with pytest.raises(FileNotFoundError, match="model.safetensors.index.json"):
        pixi_runtime.prepare_base3d(tokenizer_only=False)


def test_resume_rejects_changed_remote_model(prepared_run):
    serving = {"root": "/dl1/models/Qwen3.8-27B", "model": "base-v1"}
    launcher.prepare_run(prepared_run, 1, serving=serving, score_only=False)
    with pytest.raises(RuntimeError, match="different inputs/settings/server"):
        launcher.prepare_run(
            prepared_run, 1, serving={**serving, "model": "base-v2"}, score_only=False
        )


def test_remote_failure_does_not_fall_back_to_local(monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise launcher.urllib.error.URLError("unreachable")

    monkeypatch.setattr(launcher.urllib.request, "urlopen", unavailable)
    with pytest.raises(RuntimeError, match="Cannot reach"):
        launcher.model_card("https://vllm.example/v1", model_name=None, local=False)
    assert (
        launcher.model_card(
            launcher.LOCAL_BASE_URL, model_name=launcher.MODEL, local=True
        )
        is None
    )
