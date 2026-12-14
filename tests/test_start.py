"""Offline stdlib-only unit tests for cli/start.py bilingual smart launcher."""

from __future__ import annotations

import importlib.util
import io
import sys
import tempfile
import types
import unittest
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


cli_start = _load_module("comfy_cli_start", "cli/start.py")


class TestCliStart(unittest.TestCase):
    """Tests for bilingual strings, env parsing, secret masking, and command builders."""

    def test_i18n_keys_match_between_zh_and_en(self) -> None:
        zh_keys = set(cli_start.STRINGS["zh"].keys())
        en_keys = set(cli_start.STRINGS["en"].keys())
        self.assertEqual(zh_keys, en_keys)
        self.assertTrue(len(zh_keys) > 30)

    def test_load_dotenv_parses_quotes_and_comments(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            env_file.write_text(
                "# comment\nHF_TOKEN='hf_demo_123'\nCIVITAI_TOKEN=\"civ_demo_456\"\nEMPTY=\n",
                encoding="utf-8",
            )
            parsed = cli_start.load_dotenv(env_file)
            self.assertEqual(parsed["HF_TOKEN"], "hf_demo_123")
            self.assertEqual(parsed["CIVITAI_TOKEN"], "civ_demo_456")
            self.assertEqual(parsed["EMPTY"], "")

    def test_mask_command_redacts_tokens(self) -> None:
        raw = [
            "colab",
            "exec",
            "--env",
            "HF_TOKEN=hf_real_secret",
            "--env",
            "CIVITAI_TOKEN=civ_real_secret",
            "-f",
            "colab/download_video_models.py",
        ]
        masked = cli_start.mask_command(raw)
        joined = " ".join(masked)
        self.assertNotIn("hf_real_secret", joined)
        self.assertNotIn("civ_real_secret", joined)
        self.assertIn("HF_TOKEN=***", masked)
        self.assertIn("CIVITAI_TOKEN=***", masked)

    def test_parse_colab_sessions(self) -> None:
        sample = (
            "Name        GPU   Status\n"
            "--------------------------\n"
            "vid-gpu     L4    running\n"
            "model-dl    CPU   running\n"
        )
        self.assertEqual(cli_start.parse_colab_sessions(sample), ["vid-gpu", "model-dl"])
        self.assertEqual(cli_start.parse_colab_sessions("No active sessions found.\n"), [])

    def test_build_download_commands_manga_pack(self) -> None:
        steps = cli_start.build_download_commands(
            "1",
            session="model-dl",
            hf_token="hf_tok",
            civitai_token="civ_tok",
            already_running=False,
        )
        labels = [lbl for lbl, _ in steps]
        self.assertEqual(labels[0], "colab new (CPU)")
        self.assertEqual(labels[1], "colab drivemount")
        self.assertIn("Manga", labels[2])
        self.assertEqual(labels[-1], "colab stop (save CU)")

        dl_cmd = steps[2][1]
        self.assertIn("DL_MINIMAX_H3=0", dl_cmd)
        self.assertIn("DL_WAN22_14B_I2V=0", dl_cmd)
        self.assertTrue(any(arg.startswith("CIVITAI_SPEC=") and "Manga-Vision-IL-V1" in arg for arg in dl_cmd))

    def test_build_boot_commands_skips_new_when_already_running(self) -> None:
        cold = cli_start.build_boot_commands(session="vid-gpu", gpu="L4", preload="manga", already_running=False)
        self.assertEqual([cmd[1] for _, cmd in cold], ["new", "drivemount", "exec"])
        self.assertIn("PRELOAD=manga", cold[2][1])

        warm = cli_start.build_boot_commands(session="vid-gpu", gpu="L4", preload="manga,qwen", already_running=True)
        self.assertEqual([cmd[1] for _, cmd in warm], ["drivemount", "exec"])
        self.assertIn("PRELOAD=manga,qwen", warm[1][1])

    def test_main_language_switch_and_exit(self) -> None:
        fake_env = {
            "colab_found": True,
            "sessions": ["vid-gpu"],
            "has_hf_token": True,
            "has_civitai_token": False,
            "manga_projects": 1,
            "assets_images": 0,
            "train_images": 0,
        }
        buf = io.StringIO()
        with (
            mock.patch.object(cli_start, "detect_environment", return_value=fake_env),
            mock.patch("builtins.input", side_effect=["L", "0"]),
            mock.patch("sys.stdout", buf),
        ):
            rc = cli_start.main(["--lang", "zh"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Comfy Colab CLI · 智能引导启动器", out)
        self.assertIn("Comfy Colab CLI · Smart Guided Launcher", out)


if __name__ == "__main__":
    unittest.main()
