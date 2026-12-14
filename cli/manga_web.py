"""Local lightweight Manga Web Studio (127.0.0.1 only) backed by remote Colab GPU."""

from __future__ import annotations

import argparse
import base64
import collections
import datetime
import json
import mimetypes
import os
import sys
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import manga

UI_HTML_PATH = Path(__file__).with_name("manga_web_ui.html")


class StudioState:
    """Thread-safe local render queue and log buffer for one Colab GPU."""

    def __init__(
        self,
        projects_root: Path | str = manga.DEFAULT_PROJECTS_ROOT,
        session: str = "vid-gpu",
    ) -> None:
        self.projects_root = Path(projects_root)
        self.default_session = session
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: collections.deque[dict] = collections.deque()
        self._current: dict | None = None
        self._stop_requested = False
        self._shutdown = False
        self._logs: collections.deque[str] = collections.deque(maxlen=500)
        self._seq = 0
        self._worker = threading.Thread(target=self._run_loop, name="manga-gpu-worker", daemon=True)
        self._worker.start()

    def append_log(self, line: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._logs.append(f"[{ts}] {line}")

    def enqueue(self, tasks: list[dict]) -> int:
        with self._cv:
            self._stop_requested = False
            for task in tasks:
                self._seq += 1
                item = dict(task)
                item["job_id"] = self._seq
                self._queue.append(item)
            count = len(tasks)
            self._cv.notify()
        self.append_log(f"Queued {count} render job(s).")
        return count

    def stop_queue(self) -> int:
        with self._cv:
            cleared = len(self._queue)
            self._queue.clear()
            self._stop_requested = True
        self.append_log(f"Stop requested. Cleared {cleared} pending job(s).")
        return cleared

    def close(self) -> None:
        with self._cv:
            self._shutdown = True
            self._queue.clear()
            self._cv.notify_all()

    def status_snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self._current is not None,
                "current": dict(self._current) if self._current else None,
                "pending": [dict(x) for x in self._queue],
                "pending_count": len(self._queue),
                "stop_requested": self._stop_requested,
                "logs": list(self._logs),
            }

    def _run_loop(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._shutdown:
                    self._cv.wait(timeout=0.5)
                if self._shutdown:
                    return
                if self._stop_requested:
                    self._queue.clear()
                    self._stop_requested = False
                    continue
                job = self._queue.popleft()
                self._current = job

            try:
                kind = job.get("kind", "render")
                sess = str(job.get("session") or self.default_session).strip() or self.default_session
                if kind == "refine":
                    manga.refine_page_qwen(
                        job["project"],
                        job["episode"],
                        job["page_id"],
                        job["instruction"],
                        session=sess,
                        steps=int(job.get("steps") or 8),
                        save_drive=bool(job.get("save_drive", False)),
                        projects_root=self.projects_root,
                        log_cb=self.append_log,
                    )
                else:
                    manga.render_page(
                        job["project"],
                        job["episode"],
                        job["page_id"],
                        session=sess,
                        force=bool(job.get("force", False)),
                        seed_override=job.get("seed"),
                        reroll=bool(job.get("reroll", False)),
                        save_drive=bool(job.get("save_drive", False)),
                        engine_override=str(job.get("engine") or ""),
                        hq_override=bool(job.get("hq", False)),
                        projects_root=self.projects_root,
                        log_cb=self.append_log,
                    )
            except Exception as exc:
                self.append_log(f"ERROR [{job.get('project')}/{job.get('episode')}/{job.get('page_id')}]: {exc}")
            finally:
                with self._lock:
                    self._current = None


def _enrich_episode(project_name: str, episode_name: str, ep: dict, projects_root: Path) -> dict:
    ep_dir = manga.get_episode_dir(project_name, episode_name, projects_root)
    enriched_pages = []
    for pg in ep.get("pages") or []:
        item = dict(pg)
        out_rel = str(pg.get("output") or "")
        out_exists = bool(out_rel) and (ep_dir / out_rel).is_file()
        item["file_exists"] = out_exists
        item["file_mtime"] = int((ep_dir / out_rel).stat().st_mtime) if out_exists else 0
        item["history"] = manga.list_page_history(project_name, episode_name, pg["id"], projects_root)
        enriched_pages.append(item)
    out = dict(ep)
    out["pages"] = enriched_pages
    return out


def _make_handler(state: StudioState):
    class MangaStudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            # Keep terminal quiet except startup banner and errors.
            return

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            if length > 16 * 1024 * 1024:
                raise ValueError("Request body too large.")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _serve_file_under(self, base_dir: Path, rel_path: str) -> None:
            if not rel_path:
                self._send_json({"error": "Missing file path"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                target = manga.safe_resolve_under(base_dir, rel_path)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            if not target.is_file():
                self._send_json({"error": "File not found"}, HTTPStatus.NOT_FOUND)
                return
            ctype, _ = mimetypes.guess_type(str(target))
            self._send_bytes(target.read_bytes(), ctype or "application/octet-stream")

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            parts = [urllib.parse.unquote(seg) for seg in path.strip("/").split("/") if seg]

            try:
                if path == "/" or path == "/index.html":
                    html = UI_HTML_PATH.read_bytes()
                    self._send_bytes(html, "text/html; charset=utf-8")
                    return

                if path == "/api/health":
                    self._send_json(
                        {
                            "ok": True,
                            "session": state.default_session,
                            "engines": list(manga.ENGINES),
                            "default_engine": manga.DEFAULT_ENGINE,
                            "presets": manga.PRESETS,
                            "qwen_presets": manga.QWEN_PRESETS,
                            "known_checkpoints": manga.KNOWN_CHECKPOINTS,
                            "default_loras": manga.DEFAULT_LORAS,
                        }
                    )
                    return

                if path == "/api/colab-status":
                    sess = (query.get("session") or [state.default_session])[0].strip() or state.default_session
                    self._send_json(manga.check_colab_status(sess))
                    return

                if path == "/api/queue/status":
                    self._send_json(state.status_snapshot())
                    return

                if parts == ["api", "projects"]:
                    self._send_json({"projects": manga.list_projects(state.projects_root)})
                    return

                if len(parts) == 3 and parts[:2] == ["api", "projects"]:
                    proj_name = parts[2]
                    proj = manga.load_project(proj_name, state.projects_root)
                    char_dir = manga.get_project_dir(proj_name, state.projects_root) / "characters"
                    char_files = (
                        sorted(p.name for p in char_dir.iterdir() if p.is_file() and not p.name.startswith("."))
                        if char_dir.is_dir()
                        else []
                    )
                    self._send_json(
                        {
                            "project": proj,
                            "episodes": manga.list_episodes(proj_name, state.projects_root),
                            "character_files": char_files,
                        }
                    )
                    return

                if len(parts) == 5 and parts[:2] == ["api", "projects"] and parts[3] == "episodes":
                    proj_name, ep_name = parts[2], parts[4]
                    ep = manga.load_episode(proj_name, ep_name, state.projects_root)
                    self._send_json({"episode": _enrich_episode(proj_name, ep_name, ep, state.projects_root)})
                    return

                if len(parts) >= 5 and parts[:2] == ["api", "files"]:
                    proj_name, ep_name = parts[2], parts[3]
                    rel_path = "/".join(parts[4:])
                    ep_dir = manga.get_episode_dir(proj_name, ep_name, state.projects_root)
                    self._serve_file_under(ep_dir, rel_path)
                    return

                if len(parts) >= 4 and parts[:2] == ["api", "char-files"]:
                    proj_name = parts[2]
                    rel_path = "/".join(parts[3:])
                    char_dir = manga.get_project_dir(proj_name, state.projects_root) / "characters"
                    self._serve_file_under(char_dir, rel_path)
                    return

                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            parts = [urllib.parse.unquote(seg) for seg in path.strip("/").split("/") if seg]

            try:
                body = self._read_json_body()

                if parts == ["api", "projects"]:
                    proj = manga.init_project(
                        body.get("name", ""),
                        title=body.get("title", ""),
                        checkpoint=body.get("checkpoint") or manga.DEFAULT_CHECKPOINT,
                        engine=body.get("engine") or manga.DEFAULT_ENGINE,
                        projects_root=state.projects_root,
                    )
                    self._send_json({"project": proj}, HTTPStatus.CREATED)
                    return

                if (
                    len(parts) == 5
                    and parts[:2] == ["api", "projects"]
                    and parts[3] == "characters"
                    and parts[4] == "upload"
                ):
                    proj_name = parts[2]
                    filename = str(body.get("filename") or "").strip()
                    raw_b64 = str(body.get("data_base64") or "").strip()
                    if "," in raw_b64 and raw_b64.startswith("data:"):
                        raw_b64 = raw_b64.split(",", 1)[1]
                    img_bytes = base64.b64decode(raw_b64, validate=True)
                    saved_name = manga.save_character_image(
                        proj_name, filename, img_bytes, projects_root=state.projects_root
                    )
                    self._send_json({"filename": saved_name}, HTTPStatus.CREATED)
                    return

                if len(parts) == 4 and parts[:2] == ["api", "projects"] and parts[3] == "episodes":
                    ep = manga.create_episode(
                        parts[2],
                        body.get("episode", ""),
                        title=body.get("title", ""),
                        pages=int(body.get("pages", 1)),
                        preset=body.get("preset", "bw"),
                        projects_root=state.projects_root,
                    )
                    self._send_json({"episode": ep}, HTTPStatus.CREATED)
                    return

                if (
                    len(parts) == 6
                    and parts[:2] == ["api", "projects"]
                    and parts[3] == "episodes"
                    and parts[5] == "pages"
                ):
                    pg = manga.add_page(
                        parts[2],
                        parts[4],
                        prompt=body.get("prompt", ""),
                        preset=body.get("preset", "bw"),
                        accent_color=body.get("accent_color", ""),
                        page_id=body.get("id", ""),
                        title=body.get("title", ""),
                        characters=body.get("characters") or [],
                        projects_root=state.projects_root,
                    )
                    self._send_json({"page": pg}, HTTPStatus.CREATED)
                    return

                if path == "/api/preview-prompt":
                    proj_name = body.get("project", "")
                    proj = manga.load_project(proj_name, state.projects_root)
                    page_data = body.get("page") or {}
                    spec = manga.compose_render_spec(proj, page_data)
                    self._send_json({"spec": spec})
                    return

                if path == "/api/render":
                    proj_name = manga.validate_slug(body.get("project", ""), "project")
                    ep_name = manga.validate_slug(body.get("episode", ""), "episode")
                    sess = str(body.get("session") or state.default_session).strip() or state.default_session
                    page_id = str(body.get("page_id") or "").strip()
                    force = bool(body.get("force", False))
                    reroll = bool(body.get("reroll", False))
                    seed = body.get("seed")
                    save_drive = bool(body.get("save_drive", False))
                    engine_ov = str(body.get("engine") or "").strip()
                    hq_ov = bool(body.get("hq", False))

                    ep = manga.load_episode(proj_name, ep_name, state.projects_root)
                    if page_id:
                        pid = manga.validate_slug(page_id, "page id")
                        if not any(p.get("id") == pid for p in ep.get("pages") or []):
                            raise KeyError(f"Page '{pid}' not found in {proj_name}/{ep_name}")
                        tasks = [
                            {
                                "kind": "render",
                                "project": proj_name,
                                "episode": ep_name,
                                "page_id": pid,
                                "session": sess,
                                "force": force or reroll or (seed is not None),
                                "reroll": reroll,
                                "seed": int(seed) if seed is not None and str(seed).strip() != "" else None,
                                "save_drive": save_drive,
                                "engine": engine_ov,
                                "hq": hq_ov,
                            }
                        ]
                    else:
                        tasks = [
                            {
                                "kind": "render",
                                "project": proj_name,
                                "episode": ep_name,
                                "page_id": pg["id"],
                                "session": sess,
                                "force": force,
                                "reroll": reroll,
                                "seed": None,
                                "save_drive": save_drive,
                                "engine": engine_ov,
                                "hq": hq_ov,
                            }
                            for pg in ep.get("pages") or []
                        ]
                    if not tasks:
                        raise ValueError("Episode has no pages to render.")
                    queued = state.enqueue(tasks)
                    self._send_json({"queued": queued, "status": state.status_snapshot()}, HTTPStatus.ACCEPTED)
                    return

                if path == "/api/refine":
                    proj_name = manga.validate_slug(body.get("project", ""), "project")
                    ep_name = manga.validate_slug(body.get("episode", ""), "episode")
                    pid = manga.validate_slug(body.get("page_id", ""), "page id")
                    instruction = str(body.get("instruction") or "").strip()
                    if not instruction:
                        raise ValueError("Refinement instruction is required.")
                    sess = str(body.get("session") or state.default_session).strip() or state.default_session
                    tasks = [
                        {
                            "kind": "refine",
                            "project": proj_name,
                            "episode": ep_name,
                            "page_id": pid,
                            "instruction": instruction,
                            "steps": int(body.get("steps") or 8),
                            "session": sess,
                            "save_drive": bool(body.get("save_drive", False)),
                        }
                    ]
                    queued = state.enqueue(tasks)
                    self._send_json({"queued": queued, "status": state.status_snapshot()}, HTTPStatus.ACCEPTED)
                    return

                if path == "/api/queue/stop":
                    cleared = state.stop_queue()
                    self._send_json({"cleared": cleared, "status": state.status_snapshot()})
                    return

                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except FileExistsError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_PUT(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            parts = [urllib.parse.unquote(seg) for seg in path.strip("/").split("/") if seg]

            try:
                body = self._read_json_body()

                if len(parts) == 3 and parts[:2] == ["api", "projects"]:
                    saved = manga.save_project(parts[2], body, state.projects_root)
                    self._send_json({"project": saved})
                    return

                if len(parts) == 5 and parts[:2] == ["api", "projects"] and parts[3] == "episodes":
                    saved = manga.save_episode(parts[2], parts[4], body, state.projects_root)
                    self._send_json({"episode": _enrich_episode(parts[2], parts[4], saved, state.projects_root)})
                    return

                if (
                    len(parts) == 7
                    and parts[:2] == ["api", "projects"]
                    and parts[3] == "episodes"
                    and parts[5] == "pages"
                ):
                    saved = manga.update_page(parts[2], parts[4], parts[6], body, state.projects_root)
                    self._send_json({"page": saved})
                    return

                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            parts = [urllib.parse.unquote(seg) for seg in path.strip("/").split("/") if seg]

            try:
                if (
                    len(parts) == 7
                    and parts[:2] == ["api", "projects"]
                    and parts[3] == "episodes"
                    and parts[5] == "pages"
                ):
                    del_out = (query.get("delete_output") or ["0"])[0] in ("1", "true", "yes")
                    manga.delete_page(parts[2], parts[4], parts[6], delete_output=del_out, projects_root=state.projects_root)
                    self._send_json({"deleted": True, "page_id": parts[6]})
                    return

                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return MangaStudioHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8788,
    session: str = "vid-gpu",
    projects_root: Path | str = manga.DEFAULT_PROJECTS_ROOT,
) -> tuple[ThreadingHTTPServer, StudioState]:
    """Create a configured ThreadingHTTPServer and StudioState (testable on port 0)."""
    state = StudioState(projects_root=projects_root, session=session)
    server = ThreadingHTTPServer((host, int(port)), _make_handler(state))
    return server, state


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Launch local lightweight Manga Web Studio (127.0.0.1) backed by remote Colab GPU."
    )
    p.add_argument("-s", "--session", default="vid-gpu", help="Default Colab session name (default: vid-gpu)")
    p.add_argument("--port", type=int, default=8788, help="Local HTTP port (default: 8788)")
    p.add_argument("--bind", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not UI_HTML_PATH.is_file():
        print(f"ERROR: Missing UI template {UI_HTML_PATH}", file=sys.stderr)
        return 1

    manga.DEFAULT_PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    server, state = create_server(host=args.bind, port=args.port, session=args.session)
    actual_port = server.server_address[1]
    url = f"http://{args.bind}:{actual_port}/"

    print(f"Comfy Colab Manga Studio running at: {url}", flush=True)
    print(f"Target Colab session: {args.session}", flush=True)
    print("Tip: Start Colab GPU first with:", flush=True)
    print(f"  colab exec -s {args.session} --env PRELOAD=manga --timeout 0 -f colab/server.py", flush=True)
    print("Press Ctrl+C to stop the local studio server.", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Manga Studio...", flush=True)
    finally:
        state.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
