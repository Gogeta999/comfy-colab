"""Offline stdlib-only unit tests for manga workflow CLI, Colab renderer, and Web Studio."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path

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


cli_manga = _load_module("comfy_cli_manga", "cli/manga.py")
cli_manga_web = _load_module("comfy_cli_manga_web", "cli/manga_web.py")
render_manga = _load_module("comfy_render_manga", "colab/render_manga.py")
colab_server = _load_module("comfy_colab_server", "colab/server.py")


class TestMangaProjectAndPresets(unittest.TestCase):
    """Tests for Project -> Episode -> Page CRUD, slug security, and preset composition."""

    def test_validate_slug_rejects_traversal_and_invalid_names(self) -> None:
        for ok in ("cyber_noir", "ep01", "p001", "My-Manga_2026"):
            self.assertEqual(cli_manga.validate_slug(ok), ok)

        for bad in ("", " ", "../evil", "a/b", r"a\b", ".hidden", "-leading-dash", "has space"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    cli_manga.validate_slug(bad)

    def test_project_episode_page_lifecycle_and_history_backup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = cli_manga.init_project("tokyo_noir", title="Tokyo Noir", projects_root=root)
            self.assertEqual(proj["name"], "tokyo_noir")
            self.assertEqual(proj["checkpoint"], cli_manga.DEFAULT_CHECKPOINT)
            self.assertTrue((root / "tokyo_noir" / "characters").is_dir())

            # Duplicate project fails cleanly
            with self.assertRaises(FileExistsError):
                cli_manga.init_project("tokyo_noir", projects_root=root)

            ep = cli_manga.create_episode("tokyo_noir", "ep01", title="Rainy Night", pages=2, projects_root=root)
            self.assertEqual([p["id"] for p in ep["pages"]], ["p001", "p002"])

            p3 = cli_manga.add_page(
                "tokyo_noir",
                "ep01",
                prompt="heroine draws sword",
                preset="spot_color",
                accent_color="crimson katana",
                projects_root=root,
            )
            self.assertEqual(p3["id"], "p003")

            updated = cli_manga.update_page(
                "tokyo_noir",
                "ep01",
                "p001",
                {"prompt": "city skyline in rain", "status": "done", "output": "outputs/p001.png"},
                projects_root=root,
            )
            self.assertEqual(updated["prompt"], "city skyline in rain")

            # Backup existing PNG to outputs/_history/
            out_png = cli_manga.get_episode_dir("tokyo_noir", "ep01", root) / "outputs" / "p001.png"
            out_png.write_bytes(b"png-v1")
            b1 = cli_manga.backup_existing_output(out_png)
            self.assertIsNotNone(b1)
            assert b1 is not None
            self.assertTrue(b1.is_file())
            self.assertEqual(b1.parent.name, "_history")

            hist = cli_manga.list_page_history("tokyo_noir", "ep01", "p001", root)
            self.assertEqual(len(hist), 1)
            self.assertTrue(hist[0].startswith("outputs/_history/p001_"))

            # Delete page with output removal
            cli_manga.delete_page("tokyo_noir", "ep01", "p001", delete_output=True, projects_root=root)
            self.assertFalse(out_png.exists())
            reloaded = cli_manga.load_episode("tokyo_noir", "ep01", root)
            self.assertEqual([p["id"] for p in reloaded["pages"]], ["p002", "p003"])

    def test_compose_presets_and_spot_color_anti_bleed_guard(self) -> None:
        project = cli_manga.default_project_data("demo", engine="illustrious")
        # Deliberately include 'color' and 'chromatic' in base_negative to verify spot_color strips them.
        project["base_negative"] = "lowres, color, chromatic, watermark"
        project["characters"] = {
            "akira": {
                "trigger": "1girl, short black hair, leather jacket",
                "lora": "akira_char_il.safetensors",
                "lora_strength": 0.85,
            }
        }

        # 1. Pure B&W preset: strong color suppression + auto m4ng4 trigger + character LoRA injection
        bw_page = cli_manga.default_page_data(
            "p001",
            prompt="standing under neon rain, m4ng4, monochrome",
            preset="bw",
            characters=["akira"],
        )
        bw_spec = cli_manga.compose_render_spec(project, bw_page)
        pos_tags = [t.strip().lower() for t in bw_spec["positive"].split(",")]
        neg_tags = [t.strip().lower() for t in bw_spec["negative"].split(",")]

        self.assertEqual(pos_tags.count("m4ng4"), 1)
        self.assertEqual(pos_tags.count("monochrome"), 1)
        self.assertIn("short black hair", pos_tags)
        self.assertIn("color", neg_tags)
        self.assertIn("full color", neg_tags)
        lora_names = [item["name"] for item in bw_spec["loras"]]
        self.assertIn("Manga_Mode_Illustrious.safetensors", lora_names)
        self.assertIn("akira_char_il.safetensors", lora_names)

        # 2. Spot Color preset: MUST NOT contain standalone 'color', 'colorful', or 'chromatic' in negative
        spot_page = cli_manga.default_page_data(
            "p002",
            prompt="close-up dramatic gaze",
            preset="spot_color",
            accent_color="glowing red eyes, crimson scarf",
            characters=["akira"],
        )
        spot_spec = cli_manga.compose_render_spec(project, spot_page)
        spot_pos = [t.strip().lower() for t in spot_spec["positive"].split(",")]
        spot_neg = [t.strip().lower() for t in spot_spec["negative"].split(",")]

        self.assertIn("spot color", spot_pos)
        self.assertIn("glowing red eyes", spot_pos)
        self.assertIn("everything else black and white", spot_pos)
        self.assertIn("full color", spot_neg)
        self.assertIn("multicolored", spot_neg)
        self.assertNotIn("color", spot_neg)
        self.assertNotIn("colorful", spot_neg)
        self.assertNotIn("chromatic", spot_neg)

        # 3. Comic Page preset: multi-panel layout keywords + gibberish text suppression
        comic_page = cli_manga.default_page_data("p003", prompt="chase scene across rooftops", preset="comic_page")
        comic_spec = cli_manga.compose_render_spec(project, comic_page)
        self.assertIn("split panels", comic_spec["positive"].lower())
        self.assertIn("gibberish text", comic_spec["negative"].lower())

    def test_compose_qwen21_manga_engine_with_char_refs_and_hq_mode(self) -> None:
        project = cli_manga.default_project_data("qwen_demo", engine="qwen21")
        project["characters"] = {
            "ren": {
                "trigger": "young woman with short black hair and cheek scar",
                "ref_image": "ren_sheet.png",
                "lora": "should_not_leak_sdxl_lora.safetensors",
            }
        }
        page = cli_manga.default_page_data(
            "p001",
            prompt="standing on a rainy Tokyo rooftop drawing a katana",
            preset="spot_color",
            accent_color="glowing crimson eyes",
            characters=["ren"],
        )
        # Default 8-step turbo mode
        spec = cli_manga.compose_render_spec(project, page)
        self.assertEqual(spec["engine"], "qwen21")
        self.assertTrue(spec["turbo"])
        self.assertEqual(spec["steps"], 8)
        self.assertEqual(spec["cfg"], 1.0)
        self.assertEqual(spec["ref_images"], ["ren_sheet.png"])
        self.assertEqual(spec["loras"], [])
        self.assertIn("reference image", spec["positive"].lower())
        self.assertIn("glowing crimson eyes", spec["positive"].lower())
        neg_parts = [t.strip().lower() for t in spec["negative"].split(",")]
        self.assertNotIn("color", neg_parts)
        self.assertNotIn("chromatic", neg_parts)

        # HQ 25-step non-turbo mode
        hq_spec = cli_manga.compose_render_spec(project, page, hq_override=True)
        self.assertFalse(hq_spec["turbo"])
        self.assertEqual(hq_spec["steps"], 25)
        self.assertEqual(hq_spec["cfg"], 4.0)


class TestRenderMangaGraph(unittest.TestCase):
    """Tests for colab/render_manga.py workflow graph builder and server preload pack."""

    def test_build_manga_graph_txt2img_multi_lora_chaining(self) -> None:
        job = {
            "prompt": "m4ng4, monochrome, samurai in snow",
            "negative_prompt": "color, lowres",
            "width": 895,
            "height": 1150,
            "steps": 28,
            "cfg": 6.0,
            "sampler": "euler_ancestral",
            "scheduler": "normal",
            "clip_skip": -2,
            "seed": 424242,
        }
        loras = [
            {"name": "Illustrious/Manga_Mode_Illustrious.safetensors", "strength": 0.85},
            {"name": "SDXL/BandW-Manga.safetensors", "strength": 0.6},
        ]
        graph, seed, width, height = render_manga.build_manga_graph(
            job,
            "Illustrious/Manga-Vision-IL-V1.safetensors",
            resolved_loras=loras,
        )
        self.assertEqual(seed, 424242)
        self.assertEqual((width, height), (896, 1152))
        self.assertEqual(graph["clip_skip"]["inputs"]["stop_at_clip_layer"], -2)
        # LoRA 1 receives ckpt model + clip_skip clip; LoRA 2 chains from LoRA 1
        self.assertEqual(graph["lora_1"]["inputs"]["model"], ["ckpt", 0])
        self.assertEqual(graph["lora_1"]["inputs"]["clip"], ["clip_skip", 0])
        self.assertEqual(graph["lora_2"]["inputs"]["model"], ["lora_1", 0])
        self.assertEqual(graph["lora_2"]["inputs"]["clip"], ["lora_1", 1])
        # Prompts and KSampler read from final LoRA node
        self.assertEqual(graph["pos"]["inputs"]["clip"], ["lora_2", 1])
        self.assertEqual(graph["neg"]["inputs"]["clip"], ["lora_2", 1])
        self.assertEqual(graph["ks"]["inputs"]["model"], ["lora_2", 0])
        self.assertEqual(graph["ks"]["inputs"]["latent_image"], ["latent", 0])
        self.assertEqual(graph["ks"]["inputs"]["denoise"], 1.0)

    def test_build_manga_graph_img2img_uses_vae_encode(self) -> None:
        job = {
            "prompt": "monochrome ink polish",
            "negative_prompt": "color",
            "init_image": "manga_init_p001.png",
            "denoise": 0.55,
            "seed": 99,
        }
        graph, _, _, _ = render_manga.build_manga_graph(job, "Manga-Vision-IL-V1.safetensors", [])
        self.assertIn("init_img", graph)
        self.assertIn("vae_enc", graph)
        self.assertNotIn("latent", graph)
        self.assertEqual(graph["ks"]["inputs"]["latent_image"], ["vae_enc", 0])
        self.assertAlmostEqual(graph["ks"]["inputs"]["denoise"], 0.55)

    def test_pick_model_and_server_manga_preload_pack(self) -> None:
        choices = [
            r"Illustrious\Manga-Vision-IL-V1.safetensors",
            "SDXL/BandW-Manga.safetensors",
        ]
        self.assertEqual(
            render_manga.pick_model(choices, "Manga-Vision-IL-V1.safetensors", "Checkpoint"),
            choices[0],
        )
        self.assertIn("manga", colab_server.PRELOAD_PACKS)
        self.assertIn(
            "checkpoints/Illustrious/Manga-Vision-IL-V1.safetensors",
            colab_server.PRELOAD_PACKS["manga"],
        )
        self.assertIn("loras/SDXL/BandW-Manga.safetensors", colab_server.PRELOAD_HF_URLS)


class TestMangaWebApi(unittest.TestCase):
    """End-to-end offline HTTP tests against cli/manga_web.py ThreadingHTTPServer."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.server, self.state = cli_manga_web.create_server(
            host="127.0.0.1",
            port=0,
            session="test-gpu",
            projects_root=self.root,
        )
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.state.close()
        self.server.server_close()
        self._thread.join(timeout=3)
        self._td.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_studio_rest_crud_preview_and_path_traversal_guard(self) -> None:
        # Health + HTML index
        code, health = self._req("GET", "/api/health")
        self.assertEqual(code, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["session"], "test-gpu")

        with urllib.request.urlopen(f"{self.base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("Manga Studio", html)

        # Create project -> episode -> add page -> update page -> preview prompt
        code, created_p = self._req(
            "POST", "/api/projects", {"name": "noir_one", "title": "Noir One", "engine": "qwen21"}
        )
        self.assertEqual(code, 201)
        self.assertEqual(created_p["project"]["name"], "noir_one")
        self.assertEqual(created_p["project"]["engine"], "qwen21")

        # Upload character reference image via base64 JSON API
        code, uploaded = self._req(
            "POST",
            "/api/projects/noir_one/characters/upload",
            {"filename": "heroine ref.png", "data_base64": "data:image/png;base64,iVBORw0KGgo="},
        )
        self.assertEqual(code, 201)
        self.assertEqual(uploaded["filename"], "heroine_ref.png")
        self.assertTrue((self.root / "noir_one" / "characters" / "heroine_ref.png").is_file())

        code, created_e = self._req(
            "POST",
            "/api/projects/noir_one/episodes",
            {"episode": "ep01", "title": "Act 1", "pages": 1, "preset": "spot_color"},
        )
        self.assertEqual(code, 201)
        self.assertEqual(len(created_e["episode"]["pages"]), 1)

        code, upd = self._req(
            "PUT",
            "/api/projects/noir_one/episodes/ep01/pages/p001",
            {"prompt": "detective holding umbrella", "preset": "spot_color", "accent_color": "red umbrella"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(upd["page"]["accent_color"], "red umbrella")

        code, prev = self._req(
            "POST",
            "/api/preview-prompt",
            {"project": "noir_one", "page": upd["page"]},
        )
        self.assertEqual(code, 200)
        self.assertIn("red umbrella", prev["spec"]["positive"].lower())
        neg_parts = [x.strip().lower() for x in prev["spec"]["negative"].split(",")]
        self.assertNotIn("color", neg_parts)

        # Queue status & stop endpoint
        code, qstat = self._req("GET", "/api/queue/status")
        self.assertEqual(code, 200)
        self.assertFalse(qstat["running"])

        # Path traversal attempt on /api/files/ must be rejected with 400
        code, err = self._req("GET", "/api/files/noir_one/ep01/..%2F..%2Fproject.json")
        self.assertEqual(code, 400)
        self.assertIn("error", err)


if __name__ == "__main__":
    unittest.main()
