"""Offline stdlib-only unit tests for comfy_colab core helpers."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(module_name: str, rel_path: str) -> types.ModuleType:
    """Load a script module from a repo-relative path without needing __init__.py."""
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


download_video_models = _load_module("comfy_download_video_models", "colab/download_video_models.py")
cli_image = _load_module("comfy_cli_image", "cli/image.py")
cli_ui = _load_module("comfy_cli_ui", "cli/ui.py")
render_image = _load_module("comfy_render_image", "colab/render_image.py")


def _make_http_error(url: str, code: int, headers_dict: dict[str, str]) -> urllib.error.HTTPError:
    headers = Message()
    for key, value in headers_dict.items():
        headers[key] = value
    return urllib.error.HTTPError(url, code, f"HTTP {code}", headers, None)


class _FakeResponse:
    def __init__(self, content_type: str) -> None:
        self.headers = Message()
        self.headers["Content-Type"] = content_type

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class TestDownloadVideoModels(unittest.TestCase):
    """Tests for colab/download_video_models.py helpers."""

    def test_is_civitai_host(self) -> None:
        for valid in ("civitai.com", "CIVITAI.COM", "cdn.civitai.com", "sub.cdn.civitai.com"):
            with self.subTest(host=valid):
                self.assertTrue(download_video_models._is_civitai_host(valid))

        for spoofed in (
            "evilcivitai.com",
            "civitai.com.evil.org",
            "not-civitai.com",
            "civitai.com.example",
            "",
            None,
        ):
            with self.subTest(host=spoofed):
                self.assertFalse(download_video_models._is_civitai_host(spoofed))

    def test_is_hf_host(self) -> None:
        self.assertTrue(download_video_models._is_hf_host("huggingface.co"))
        self.assertTrue(download_video_models._is_hf_host("cdn-lfs.huggingface.co"))
        self.assertFalse(download_video_models._is_hf_host("evilhuggingface.co"))
        self.assertFalse(download_video_models._is_hf_host("huggingface.co.evil.org"))
        self.assertFalse(download_video_models._is_hf_host(""))

    def test_parse_civitai_spec_valid(self) -> None:
        self.assertEqual(download_video_models.parse_civitai_spec(""), [])
        self.assertEqual(download_video_models.parse_civitai_spec("  ; ; "), [])

        raw = (
            "loras/Wan2.2/a.safetensors=123456; "
            r"loras\MiniMax-H3\b.safetensors=https://civitai.com/api/download/models/999;"
        )
        tasks = download_video_models.parse_civitai_spec(raw)
        self.assertEqual(
            tasks,
            [
                ("loras/Wan2.2/a.safetensors", "https://civitai.com/api/download/models/123456", 1),
                ("loras/MiniMax-H3/b.safetensors", "https://civitai.com/api/download/models/999", 1),
            ],
        )

    def test_parse_civitai_spec_rejects_invalid_entries(self) -> None:
        bad_specs = [
            "../evil.safetensors=123",
            "loras/../evil.safetensors=123",
            "./dot.safetensors=123",
            "/abs/path.safetensors=123",
            "C:/drive/path.safetensors=123",
            r"\unc\path.safetensors=123",
            "missing_equals_sign",
            "=12345",
            "loras/a.safetensors=",
            "loras/a.safetensors=not-numeric-or-url",
        ]
        for bad in bad_specs:
            with self.subTest(spec=bad):
                with self.assertRaises(ValueError):
                    download_video_models.parse_civitai_spec(bad)

    def test_resolve_download_url_civitai_requires_token(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            download_video_models.resolve_download_url(
                "https://civitai.com/api/download/models/12345",
                civitai_token="",
            )
        self.assertIn("CIVITAI_TOKEN", str(ctx.exception))

    def test_resolve_download_url_civitai_redirects_strip_auth(self) -> None:
        presigned = "https://cdn.r2.cloudflarestorage.com/presigned?sig=ok"
        for status_code in (302, 307):
            with self.subTest(status_code=status_code):
                seen_reqs = []

                class FakeOpener:
                    def open(self, req, timeout=30):
                        seen_reqs.append(req)
                        raise _make_http_error(req.full_url, status_code, {"Location": presigned})

                with mock.patch("urllib.request.build_opener", return_value=FakeOpener()):
                    final_url, extra_headers = download_video_models.resolve_download_url(
                        "https://civitai.com/api/download/models/12345",
                        civitai_token="mock-tok",
                    )

                self.assertEqual(final_url, presigned)
                self.assertEqual(extra_headers, [])
                self.assertEqual(len(seen_reqs), 1)
                self.assertEqual(seen_reqs[0].get_header("Authorization"), "Bearer mock-tok")

    def test_resolve_download_url_same_host_then_cross_host_redirect(self) -> None:
        presigned = "https://cdn.r2.cloudflarestorage.com/object?sig=ok"
        seen_urls = []

        class FakeOpener:
            def open(self, req, timeout=30):
                seen_urls.append((req.full_url, req.get_header("Authorization")))
                if len(seen_urls) == 1:
                    raise _make_http_error(
                        req.full_url,
                        302,
                        {"Location": "https://cdn.civitai.com/models/12345"},
                    )
                raise _make_http_error(req.full_url, 307, {"Location": presigned})

        with mock.patch("urllib.request.build_opener", return_value=FakeOpener()):
            final_url, extra_headers = download_video_models.resolve_download_url(
                "https://civitai.com/api/download/models/12345",
                civitai_token="mock-tok",
            )

        self.assertEqual(final_url, presigned)
        self.assertEqual(extra_headers, [])
        self.assertEqual(
            seen_urls,
            [
                ("https://civitai.com/api/download/models/12345", "Bearer mock-tok"),
                ("https://cdn.civitai.com/models/12345", "Bearer mock-tok"),
            ],
        )

    def test_resolve_download_url_rejects_html_login_page(self) -> None:
        class FakeOpener:
            def open(self, req, timeout=30):
                return _FakeResponse("text/html; charset=utf-8")

        with mock.patch("urllib.request.build_opener", return_value=FakeOpener()):
            with self.assertRaises(RuntimeError) as ctx:
                download_video_models.resolve_download_url(
                    "https://civitai.com/api/download/models/12345",
                    civitai_token="mock-tok",
                )
        self.assertIn("HTML", str(ctx.exception))
        self.assertNotIn("mock-tok", str(ctx.exception))

    def test_verify_not_html_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = os.path.join(td, "bad.safetensors")
            with open(bad, "wb") as fh:
                fh.write(b"  <!DOCTYPE html><html><body>Login</body></html>")
            with self.assertRaises(RuntimeError):
                download_video_models.verify_not_html_file(bad, "bad.safetensors")

            good = os.path.join(td, "good.safetensors")
            with open(good, "wb") as fh:
                fh.write(b'\x10\x00\x00\x00\x00\x00\x00\x00{"__metadata__":{}}')
            download_video_models.verify_not_html_file(good, "good.safetensors")


class TestCliImageBatch(unittest.TestCase):
    """Tests for cli/image.py batch collection and LoRA spec parsing."""

    @staticmethod
    def _make_args(input_dir: str = "", list_file: str = "", prompt: str = "") -> types.SimpleNamespace:
        return types.SimpleNamespace(input_dir=input_dir, list=list_file, prompt=prompt)

    def test_collect_batch_items_input_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "b_photo.png").write_bytes(b"png")
            (root / "A_photo.JPG").write_bytes(b"jpg")
            (root / "c_photo.webp").write_bytes(b"webp")
            (root / ".hidden.png").write_bytes(b"hidden")
            (root / ".gitkeep").write_bytes(b"")
            (root / "notes.txt").write_text("ignore", encoding="utf-8")
            (root / "subdir.png").mkdir()

            args = self._make_args(input_dir=td, prompt="  clean studio lighting  ")
            items = cli_image.collect_batch_items(args)

            expected = [
                (os.path.abspath(root / "A_photo.JPG"), "clean studio lighting"),
                (os.path.abspath(root / "b_photo.png"), "clean studio lighting"),
                (os.path.abspath(root / "c_photo.webp"), "clean studio lighting"),
            ]
            self.assertEqual(items, expected)

    def test_collect_batch_items_input_dir_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = os.path.join(td, "does_not_exist")
            with self.assertRaises(FileNotFoundError):
                cli_image.collect_batch_items(self._make_args(input_dir=missing))

            empty_dir = os.path.join(td, "empty")
            os.makedirs(empty_dir)
            (Path(empty_dir) / "readme.txt").write_text("no images", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                cli_image.collect_batch_items(self._make_args(input_dir=empty_dir))

    def test_collect_batch_items_list_with_bom_comments_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img1 = root / "first.png"
            img2 = root / "second.jpg"
            img3 = root / "third.webp"
            for img in (img1, img2, img3):
                img.write_bytes(b"img")

            list_path = root / "jobs.txt"
            content = "\n".join(
                [
                    "# Comment header",
                    "",
                    "first.png | custom outfit prompt",
                    '"second.jpg"',
                    f"{img3} |   ",
                ]
            )
            list_path.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))

            args = self._make_args(list_file=str(list_path), prompt="default fallback prompt")
            items = cli_image.collect_batch_items(args)

            self.assertEqual(
                items,
                [
                    (os.path.abspath(img1), "custom outfit prompt"),
                    (os.path.abspath(img2), "default fallback prompt"),
                    (os.path.abspath(img3), "default fallback prompt"),
                ],
            )

    def test_collect_batch_items_list_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_list = os.path.join(td, "missing.txt")
            with self.assertRaises(FileNotFoundError):
                cli_image.collect_batch_items(self._make_args(list_file=missing_list))

            bad_ref = Path(td) / "bad_ref.txt"
            bad_ref.write_text("nonexistent.png | prompt\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                cli_image.collect_batch_items(self._make_args(list_file=str(bad_ref)))

            comments_only = Path(td) / "comments.txt"
            comments_only.write_text("# only comments\n\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                cli_image.collect_batch_items(self._make_args(list_file=str(comments_only)))

    def test_parse_lora_specs_preserves_windows_drive_colon(self) -> None:
        specs = cli_image.parse_lora_specs(
            [
                "char.safetensors",
                "style.safetensors:0.65",
                r"C:\loras\my_char.safetensors",
                r"C:\loras\my_char.safetensors:0.8",
            ],
            default_strength=0.9,
        )
        self.assertEqual(
            specs,
            [
                ("char.safetensors", 0.9),
                ("style.safetensors", 0.65),
                (r"C:\loras\my_char.safetensors", 0.9),
                (r"C:\loras\my_char.safetensors", 0.8),
            ],
        )


class TestRenderImageHelpers(unittest.TestCase):
    """Tests for colab/render_image.py model picking and dimension math."""

    def test_pick_model_exact_suffix_separator_and_substring(self) -> None:
        choices = [
            r"Qwen-Image\qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors",
            "Qwen-Image/chatrlabs-omni-turbo-8step-fp32.safetensors",
            "other/my_custom_lora_v2.safetensors",
            "my_custom_lora.safetensors",
        ]

        # Windows/POSIX separator normalization & exact match
        self.assertEqual(
            render_image.pick_model(
                choices,
                "Qwen-Image/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors",
                "UNET",
            ),
            choices[0],
        )
        # Suffix match with bare filename (case-insensitive)
        self.assertEqual(
            render_image.pick_model(
                choices,
                "CHATRLABS-OMNI-TURBO-8STEP-FP32.SAFETENSORS",
                "Turbo LoRA",
            ),
            choices[1],
        )
        # Exact match beats earlier substring match
        self.assertEqual(
            render_image.pick_model(choices, "my_custom_lora.safetensors", "LoRA"),
            choices[3],
        )
        # Substring fallback match
        self.assertEqual(
            render_image.pick_model(choices, "qwen-image-2.1-step90000", "UNET"),
            choices[0],
        )

    def test_pick_model_missing_raises_runtime_error(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            render_image.pick_model(["a.safetensors", "b.safetensors"], "missing.safetensors", "VAE")
        self.assertIn("Missing VAE", str(ctx.exception))
        self.assertIn("missing.safetensors", str(ctx.exception))

    def test_calc_flux_dims_explicit_snapping_floor_and_square_default(self) -> None:
        # Explicit WxH snapped to nearest multiple of 32
        self.assertEqual(render_image.calc_flux_dims([], 1000, 500, 1024), (992, 512))
        self.assertEqual(render_image.calc_flux_dims([], 1024, 768, 1024), (1024, 768))

        # Minimum 256 floor on explicit dimensions and default resolution
        self.assertEqual(render_image.calc_flux_dims([], 64, 128, 1024), (256, 256))
        self.assertEqual(render_image.calc_flux_dims([], 0, 0, 128), (256, 256))

        # Default square resolution when explicit dims are 0 and no images provided
        self.assertEqual(render_image.calc_flux_dims([], 0, 0, 1024), (1024, 1024))
        self.assertEqual(render_image.calc_flux_dims([], 0, 0, 1000), (992, 992))
        self.assertEqual(render_image.calc_flux_dims([], 1024, 0, 768), (768, 768))


class TestCliUi(unittest.TestCase):
    """Tests for cli/ui.py SSH port-forwarding helpers."""

    def test_build_proxy_command_windows_and_posix(self) -> None:
        win_proxy = cli_ui.build_proxy_command(
            session="vid-gpu",
            identity_path=r"C:\Users\Test User\.ssh\comfy_colab_ed25519",
            colab_bin=r"C:\Users\Test User\.local\bin\colab.exe",
            force=True,
            platform="win32",
        )
        self.assertNotIn("\\", win_proxy)
        self.assertIn('"C:/Users/Test User/.local/bin/colab.exe"', win_proxy)
        self.assertIn("--proxy-mode", win_proxy)
        self.assertIn("-s vid-gpu", win_proxy)
        self.assertIn('"C:/Users/Test User/.ssh/comfy_colab_ed25519"', win_proxy)
        self.assertIn("--force", win_proxy)

        posix_proxy = cli_ui.build_proxy_command(
            session="vid-gpu",
            identity_path="/home/user/.ssh/comfy_colab_ed25519",
            colab_bin="/usr/local/bin/colab",
            force=False,
            platform="linux",
        )
        self.assertIn("/usr/local/bin/colab ssh --proxy-mode -s vid-gpu", posix_proxy)
        self.assertIn("--identity /home/user/.ssh/comfy_colab_ed25519", posix_proxy)
        self.assertNotIn("--force", posix_proxy)

    def test_build_ssh_command_and_null_device(self) -> None:
        cmd = cli_ui.build_ssh_command(
            session="vid-gpu",
            identity_path="/home/user/.ssh/comfy_colab_ed25519",
            local_port=8189,
            remote_port=8188,
            bind_addr="127.0.0.1",
            colab_bin="/usr/local/bin/colab",
            ssh_bin="/usr/bin/ssh",
            platform="linux",
        )
        self.assertEqual(cmd[0], "/usr/bin/ssh")
        self.assertIn("-N", cmd)
        self.assertIn("-T", cmd)
        self.assertIn("ExitOnForwardFailure=yes", cmd)
        self.assertIn("IdentitiesOnly=yes", cmd)
        self.assertIn("UserKnownHostsFile=/dev/null", cmd)
        self.assertIn("-i", cmd)
        self.assertIn("127.0.0.1:8189:127.0.0.1:8188", cmd)
        self.assertEqual(cmd[-1], "root@colab-runtime")

        with tempfile.TemporaryDirectory() as tmp:
            msys_ssh = Path(tmp) / "ssh.exe"
            msys_ssh.write_bytes(b"")
            (Path(tmp) / "msys-2.0.dll").write_bytes(b"")
            self.assertEqual(cli_ui.ssh_null_device(platform="win32", ssh_path=str(msys_ssh)), "/dev/null")

        with tempfile.TemporaryDirectory() as tmp:
            win_ssh = Path(tmp) / "ssh.exe"
            win_ssh.write_bytes(b"")
            self.assertEqual(cli_ui.ssh_null_device(platform="win32", ssh_path=str(win_ssh)), "nul")

    def test_resolve_or_create_key_reuses_existing_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ssh_dir = Path(tmp) / ".ssh"
            ssh_dir.mkdir()
            priv = ssh_dir / cli_ui.DEFAULT_KEY_NAME
            pub = ssh_dir / f"{cli_ui.DEFAULT_KEY_NAME}.pub"
            priv.write_text("PRIVATE", encoding="utf-8")
            pub.write_text("ssh-ed25519 AAAA test", encoding="utf-8")

            self.assertEqual(cli_ui.resolve_or_create_key(home_dir=tmp), str(priv))
            self.assertEqual(cli_ui.resolve_or_create_key(identity=str(pub)), str(priv))

            with self.assertRaises(FileNotFoundError):
                cli_ui.resolve_or_create_key(identity=str(ssh_dir / "does_not_exist"))

    def test_format_system_stats(self) -> None:
        stats = {
            "system": {"comfyui_version": "0.3.20"},
            "devices": [{"name": "NVIDIA L4", "vram_total": 24 * 1024 ** 3}],
        }
        self.assertEqual(cli_ui.format_system_stats(stats), "NVIDIA L4 (24.0 GB VRAM)")
        self.assertEqual(cli_ui.format_system_stats({"system": {"comfyui_version": "0.3.20"}}), "ComfyUI 0.3.20")
        self.assertEqual(cli_ui.format_system_stats({}), "")


if __name__ == "__main__":
    unittest.main()
