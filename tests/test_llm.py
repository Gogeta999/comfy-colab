"""Offline stdlib-only unit tests for colab/llm_server.py and cli/llm.py."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(module_name: str, rel_path: str) -> types.ModuleType:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


colab_llm = _load_module("comfy_colab_llm_server", "colab/llm_server.py")
cli_llm = _load_module("comfy_cli_llm", "cli/llm.py")


class _FakeResponse:
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args) -> None:
        return None


class TestColabLlmServer(unittest.TestCase):
    """Tests for GGUF shard discovery, command assembly, and release URLs."""

    def test_discover_split_qwen4_assets_prefers_repair_lora_and_bf16_mmproj(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf").write_bytes(b"1" * 64)
            (d / "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf").write_bytes(b"2" * 32)
            (d / "Qwen4-35B-A3B-Uncensored-LoRA.gguf").write_bytes(b"old-bf16-lora")
            (d / "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf").write_bytes(b"repair-lora")
            (d / "mmproj-Qwen4-35B-A3B-F16.gguf").write_bytes(b"f16")
            (d / "mmproj-Qwen4-35B-A3B-BF16.gguf").write_bytes(b"bf16")

            assets = colab_llm.discover_model_assets(str(d))
            self.assertEqual(assets["primary"], "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf")
            self.assertEqual(
                assets["shards"],
                [
                    "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf",
                    "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf",
                ],
            )
            self.assertEqual(assets["lora"], "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf")
            self.assertEqual(assets["mmproj"], "mmproj-Qwen4-35B-A3B-BF16.gguf")
            self.assertTrue(assets["is_split"])

    def test_discover_raises_when_second_shard_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf").write_bytes(b"1" * 64)
            with self.assertRaises(FileNotFoundError) as ctx:
                colab_llm.discover_model_assets(str(d))
            self.assertIn("00002-of-00002", str(ctx.exception))

    def test_discover_disables_optional_lora_and_mmproj(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "model.gguf").write_bytes(b"m" * 32)
            (d / "Qwen4-Repair-LoRA.gguf").write_bytes(b"l")
            (d / "mmproj-BF16.gguf").write_bytes(b"v")

            assets = colab_llm.discover_model_assets(str(d), lora_file="none", mmproj_file="0")
            self.assertEqual(assets["primary"], "model.gguf")
            self.assertEqual(assets["shards"], ["model.gguf"])
            self.assertIsNone(assets["lora"])
            self.assertIsNone(assets["mmproj"])
            self.assertFalse(assets["is_split"])

    def test_build_llama_server_cmd_includes_ple_lora_mmproj_and_api_key(self) -> None:
        cmd = colab_llm.build_llama_server_cmd(
            server_bin="/content/llama_bin/llama-server",
            model_path="/content/llm_models/shard1.gguf",
            lora_path="/content/llm_models/repair.gguf",
            mmproj_path="/content/llm_models/mmproj.gguf",
            alias="qwen4-35b-a3b-uncensored",
            port=8080,
            ctx_size=32768,
            offload_ple=True,
            api_key="secret-key",
            extra_args="--reasoning-effort high",
        )
        self.assertIn("-ot", cmd)
        self.assertEqual(cmd[cmd.index("-ot") + 1], "per_layer_token_embd=CPU")
        self.assertIn("--lora", cmd)
        self.assertIn("--mmproj", cmd)
        self.assertIn("--jinja", cmd)
        self.assertIn("--flash-attn", cmd)
        self.assertEqual(cmd[cmd.index("--alias") + 1], "qwen4-35b-a3b-uncensored")
        self.assertEqual(cmd[cmd.index("--api-key") + 1], "secret-key")
        self.assertIn("--reasoning-effort", cmd)
        self.assertIn("high", cmd)

    def test_vram_aware_ctx_and_ple_decisions(self) -> None:
        self.assertEqual(colab_llm.choose_ctx_size("auto", {"total_mb": 23034}), 32768)
        self.assertEqual(colab_llm.choose_ctx_size("auto", {"total_mb": 40960}), 65536)
        self.assertEqual(colab_llm.choose_ctx_size("16384", {"total_mb": 40960}), 16384)
        self.assertTrue(colab_llm.should_offload_ple("auto", "Qwen4-35B-A3B.gguf", False))
        self.assertFalse(colab_llm.should_offload_ple("auto", "Huihui-27B.gguf", False))
        self.assertFalse(colab_llm.should_offload_ple("0", "Qwen4-35B-A3B.gguf", True))

    def test_release_urls_and_locate_binary(self) -> None:
        bin_url, cudart_url = colab_llm.resolve_llama_release_urls(tag="b13465", cuda_ver="12.8")
        self.assertTrue(bin_url.endswith("/b13465/llama-b13465-bin-ubuntu-cuda-12.8-x64.tar.gz"))
        self.assertTrue(cudart_url.endswith("/b13465/cudart-llama-b13465-bin-ubuntu-cuda-12.8-x64.tar.gz"))

        with tempfile.TemporaryDirectory() as td:
            nested = Path(td) / "llama-b13465"
            nested.mkdir()
            srv = nested / "llama-server"
            srv.write_text("#!/bin/sh\n", encoding="utf-8")
            (nested / "libggml-cuda.so").write_bytes(b"so")
            found_bin, lib_dirs = colab_llm.locate_llama_binary(td)
            self.assertEqual(Path(found_bin), srv)
            self.assertIn(str(nested), lib_dirs)


class TestCliLlm(unittest.TestCase):
    """Tests for cli/llm.py argument parsing, health probes, and API chat calls."""

    def test_parse_args_defaults_and_api_only(self) -> None:
        args = cli_llm.parse_args(["-s", "llm-gpu", "--api-only", "--port", "9090"])
        self.assertEqual(args.session, "llm-gpu")
        self.assertEqual(args.port, 9090)
        self.assertTrue(args.api_only)

    def test_probe_llm_health_states(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=_FakeResponse(200, '{"status":"ok"}')):
            state, payload = cli_llm.probe_llm_health("http://127.0.0.1:8080")
            self.assertEqual(state, "ok")
            self.assertEqual(payload["status"], "ok")

        err_503 = urllib.error.HTTPError(
            "http://127.0.0.1:8080/health",
            503,
            "Service Unavailable",
            {},
            io.BytesIO(b'{"error":{"message":"Loading model"}}'),
        )
        with mock.patch("urllib.request.urlopen", side_effect=err_503):
            state, _ = cli_llm.probe_llm_health("http://127.0.0.1:8080")
            self.assertEqual(state, "loading")

        err_401 = urllib.error.HTTPError(
            "http://127.0.0.1:8080/health",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error":"invalid api key"}'),
        )
        with mock.patch("urllib.request.urlopen", side_effect=err_401):
            state, _ = cli_llm.probe_llm_health("http://127.0.0.1:8080")
            self.assertEqual(state, "unauthorized")

    def test_fetch_models_and_send_chat_completion(self) -> None:
        models_resp = _FakeResponse(200, json.dumps({"data": [{"id": "qwen4-35b-a3b-uncensored"}]}))
        chat_resp = _FakeResponse(
            200,
            json.dumps({"choices": [{"message": {"content": "pong"}}]}),
        )
        captured_reqs = []

        def fake_urlopen(req, timeout=0):
            captured_reqs.append(req)
            if req.full_url.endswith("/v1/models"):
                return models_resp
            return chat_resp

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = cli_llm.send_chat_completion(
                "http://127.0.0.1:8080",
                prompt="ping",
                api_key="k123",
                max_tokens=64,
            )

        self.assertEqual(res["choices"][0]["message"]["content"], "pong")
        self.assertEqual(len(captured_reqs), 2)
        post_req = captured_reqs[1]
        self.assertEqual(post_req.get_header("Authorization"), "Bearer k123")
        sent = json.loads(post_req.data.decode("utf-8"))
        self.assertEqual(sent["model"], "qwen4-35b-a3b-uncensored")
        self.assertEqual(sent["messages"][0]["content"], "ping")


if __name__ == "__main__":
    unittest.main()
