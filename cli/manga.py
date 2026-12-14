"""Local CLI and project manager for Colab-backed Qwen-Image-2.1 & Illustrious manga workflows."""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from notify import notify

DEFAULT_PROJECTS_ROOT = Path(REPO_ROOT) / "manga_projects"
REMOTE_MANGA_WORKER = os.path.join(REPO_ROOT, "colab", "render_manga.py")
REMOTE_QWEN_WORKER = os.path.join(REPO_ROOT, "colab", "render_image.py")

SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_CHAR_IMAGE_BYTES = 10 * 1024 * 1024

ENGINES = ("qwen21", "illustrious")
DEFAULT_ENGINE = "qwen21"

DEFAULT_CHECKPOINT = "Manga-Vision-IL-V1.safetensors"
KNOWN_CHECKPOINTS = [
    "Manga-Vision-IL-V1.safetensors",
    "Illustrious-XL-v2.0.safetensors",
]
DEFAULT_LORAS = [
    {"name": "Manga_Mode_Illustrious.safetensors", "strength": 0.8, "enabled": True},
    {"name": "Monochrome_Comic_IL2.0.safetensors", "strength": 0.75, "enabled": False},
    {"name": "BandW-Manga.safetensors", "strength": 0.7, "enabled": False},
]

DEFAULT_BASE_POSITIVE = "masterpiece, best quality, detailed manga illustration"
DEFAULT_BASE_NEGATIVE = (
    "lowres, worst quality, bad quality, bad anatomy, bad hands, extra digits, watermark, signature"
)

PRESETS = {
    "bw": {
        "label": "Pure B&W Manga",
        "label_zh": "纯黑白原稿",
        "positive": (
            "monochrome, greyscale, black and white, manga, ink drawing, "
            "screentone, clean bold lineart, high contrast"
        ),
        "negative": (
            "color, colorful, full color, chromatic, watercolor, painterly, "
            "3d render, photo, photorealistic"
        ),
    },
    "spot_color": {
        "label": "Selective Color (Spot Color)",
        "label_zh": "黑白局部上色",
        "positive": (
            "monochrome, greyscale, black and white, spot color, limited palette, "
            "manga, ink drawing, screentone, clean lineart"
        ),
        "negative": (
            "full color, multicolored, rainbow, oversaturated, color background, "
            "painterly, 3d render, photo, photorealistic"
        ),
    },
    "comic_page": {
        "label": "Multi-Panel Comic Page",
        "label_zh": "多格分镜页",
        "positive": (
            "comic, manga page, multiple views, split panels, panel borders, "
            "monochrome, greyscale, black and white, screentone, ink lineart"
        ),
        "negative": (
            "color, colorful, full color, chromatic, gibberish text, blurry text, "
            "3d render, photo"
        ),
    },
}

SPOT_COLOR_BLOCKED_NEGATIVES = {"color", "colorful", "chromatic"}

QWEN_PRESETS = {
    "bw": {
        "label": "Pure B&W Seinen Manga",
        "label_zh": "纯黑白青年漫原稿",
        "positive": (
            "Japanese seinen black-and-white manga illustration, pure black ink G-pen lineart, "
            "crisp screentone shading, high contrast monochrome ink drawing, dramatic shadows, "
            "no color, no painterly shading, no 3D render"
        ),
        "negative": (
            "color, colorful, full color, painterly, watercolor, oil painting, "
            "3D render, photorealistic, blurry, watermark"
        ),
    },
    "spot_color": {
        "label": "Selective Color (Spot Color)",
        "label_zh": "黑白局部上色",
        "positive": (
            "Japanese seinen black-and-white manga illustration, pure black ink G-pen lineart, "
            "crisp screentone shading, high contrast monochrome ink drawing"
        ),
        "negative": (
            "full color, multicolored, rainbow, oversaturated, color background, "
            "painterly, 3D render, photorealistic, blurry, watermark"
        ),
    },
    "comic_page": {
        "label": "Multi-Panel Comic Page",
        "label_zh": "多格分镜页",
        "positive": (
            "Japanese seinen black-and-white manga page with dynamic split panels and crisp black panel borders, "
            "pure black ink G-pen lineart, screentone shading, high contrast monochrome, "
            "clean sequential layout, no color, no 3D render"
        ),
        "negative": (
            "color, colorful, full color, gibberish text, blurry text, "
            "3D render, painterly, watermark"
        ),
    },
}


def now_iso() -> str:
    """Return local ISO-8601 timestamp without microseconds."""
    return datetime.datetime.now().replace(microsecond=0).isoformat()


def validate_slug(value: str, label: str = "name") -> str:
    """Validate project, episode, page, or character identifier against path traversal."""
    cleaned = str(value or "").strip()
    if not cleaned or not SLUG_RE.match(cleaned):
        raise ValueError(
            f"Invalid {label} '{value}'. Use 1-64 chars: letters, digits, '_' or '-' (must start with letter/digit)."
        )
    return cleaned


def safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside base_dir, raising ValueError on escape."""
    root = base_dir.resolve()
    target = (root / rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes base directory: {rel_path}") from exc
    return target


def get_project_dir(project_name: str, projects_root: Path | str = DEFAULT_PROJECTS_ROOT) -> Path:
    slug = validate_slug(project_name, "project")
    return Path(projects_root) / slug


def get_episode_dir(
    project_name: str, episode_name: str, projects_root: Path | str = DEFAULT_PROJECTS_ROOT
) -> Path:
    ep_slug = validate_slug(episode_name, "episode")
    return get_project_dir(project_name, projects_root) / "episodes" / ep_slug


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def default_project_data(
    name: str,
    title: str = "",
    checkpoint: str = DEFAULT_CHECKPOINT,
    engine: str = DEFAULT_ENGINE,
) -> dict:
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine '{engine}'. Choose from: {', '.join(ENGINES)}")
    ts = now_iso()
    return {
        "name": name,
        "title": title.strip() or name,
        "engine": engine,
        "qwen_turbo": True,
        "qwen_loras": [],
        "qwen_base_positive": "",
        "qwen_base_negative": "",
        "created_at": ts,
        "updated_at": ts,
        "checkpoint": checkpoint.strip() or DEFAULT_CHECKPOINT,
        "loras": [dict(item) for item in DEFAULT_LORAS],
        "base_positive": DEFAULT_BASE_POSITIVE,
        "base_negative": DEFAULT_BASE_NEGATIVE,
        "width": 896,
        "height": 1152,
        "steps": 26,
        "cfg": 5.5,
        "sampler": "euler_ancestral",
        "scheduler": "normal",
        "clip_skip": -2,
        "characters": {},
    }


def default_page_data(
    page_id: str,
    prompt: str = "",
    preset: str = "bw",
    accent_color: str = "",
    title: str = "",
    characters: list[str] | None = None,
) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {', '.join(PRESETS)}")
    return {
        "id": validate_slug(page_id, "page id"),
        "title": title.strip() or page_id,
        "engine": "",
        "qwen_turbo": None,
        "qwen_loras": None,
        "preset": preset,
        "prompt": prompt.strip(),
        "accent_color": accent_color.strip(),
        "negative_extra": "",
        "characters": list(characters or []),
        "checkpoint": "",
        "loras": None,
        "seed": None,
        "width": None,
        "height": None,
        "steps": None,
        "cfg": None,
        "denoise": None,
        "init_image": "",
        "status": "pending",
        "output": "",
        "last_seed": None,
        "updated_at": now_iso(),
    }


def init_project(
    project_name: str,
    title: str = "",
    checkpoint: str = DEFAULT_CHECKPOINT,
    engine: str = DEFAULT_ENGINE,
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
) -> dict:
    """Create a new manga project directory and project.json."""
    slug = validate_slug(project_name, "project")
    proj_dir = get_project_dir(slug, projects_root)
    proj_file = proj_dir / "project.json"
    if proj_file.exists():
        raise FileExistsError(f"Project already exists: {slug}")
    (proj_dir / "characters").mkdir(parents=True, exist_ok=True)
    (proj_dir / "episodes").mkdir(parents=True, exist_ok=True)
    data = default_project_data(slug, title=title, checkpoint=checkpoint, engine=engine)
    _write_json_atomic(proj_file, data)
    return data


def save_character_image(
    project_name: str,
    filename: str,
    raw_bytes: bytes,
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
) -> str:
    """Save an uploaded character reference image into <project>/characters/ safely."""
    load_project(project_name, projects_root)
    if not raw_bytes:
        raise ValueError("Uploaded image is empty.")
    if len(raw_bytes) > MAX_CHAR_IMAGE_BYTES:
        raise ValueError(f"Image exceeds {MAX_CHAR_IMAGE_BYTES // (1024 * 1024)} MB limit.")
    base = Path(str(filename or "")).name
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(base).stem).strip("_-") or "char_ref"
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        raise ValueError(f"Unsupported image format '{ext}'. Use: {', '.join(sorted(ALLOWED_IMAGE_EXTS))}")
    char_dir = get_project_dir(project_name, projects_root) / "characters"
    char_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{stem[:48]}{ext}"
    dest = safe_resolve_under(char_dir, safe_name)
    dest.write_bytes(raw_bytes)
    return safe_name


def load_project(project_name: str, projects_root: Path | str = DEFAULT_PROJECTS_ROOT) -> dict:
    proj_file = get_project_dir(project_name, projects_root) / "project.json"
    if not proj_file.is_file():
        raise FileNotFoundError(f"Project not found: {project_name}")
    return _read_json(proj_file)


def save_project(project_name: str, data: dict, projects_root: Path | str = DEFAULT_PROJECTS_ROOT) -> dict:
    slug = validate_slug(project_name, "project")
    proj_dir = get_project_dir(slug, projects_root)
    if not proj_dir.is_dir():
        raise FileNotFoundError(f"Project not found: {slug}")
    merged = dict(data)
    merged["name"] = slug
    merged["updated_at"] = now_iso()
    _write_json_atomic(proj_dir / "project.json", merged)
    return merged


def list_projects(projects_root: Path | str = DEFAULT_PROJECTS_ROOT) -> list[dict]:
    root = Path(projects_root)
    if not root.is_dir():
        return []
    result = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        pfile = entry / "project.json"
        if not pfile.is_file():
            continue
        try:
            proj = _read_json(pfile)
        except Exception:
            continue
        eps = list_episodes(entry.name, projects_root)
        result.append(
            {
                "name": entry.name,
                "title": proj.get("title") or entry.name,
                "checkpoint": proj.get("checkpoint") or DEFAULT_CHECKPOINT,
                "episode_count": len(eps),
                "episodes": eps,
                "updated_at": proj.get("updated_at") or "",
            }
        )
    return result


def create_episode(
    project_name: str,
    episode_name: str,
    title: str = "",
    pages: int = 1,
    preset: str = "bw",
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
) -> dict:
    """Create a new episode under an existing project."""
    load_project(project_name, projects_root)
    ep_slug = validate_slug(episode_name, "episode")
    ep_dir = get_episode_dir(project_name, ep_slug, projects_root)
    ep_file = ep_dir / "episode.json"
    if ep_file.exists():
        raise FileExistsError(f"Episode already exists: {project_name}/{ep_slug}")
    (ep_dir / "outputs").mkdir(parents=True, exist_ok=True)
    ts = now_iso()
    page_list = [
        default_page_data(f"p{idx:03d}", prompt="", preset=preset, title=f"Page {idx}")
        for idx in range(1, max(0, int(pages)) + 1)
    ]
    data = {
        "id": ep_slug,
        "title": title.strip() or ep_slug,
        "created_at": ts,
        "updated_at": ts,
        "pages": page_list,
    }
    _write_json_atomic(ep_file, data)
    return data


def load_episode(
    project_name: str, episode_name: str, projects_root: Path | str = DEFAULT_PROJECTS_ROOT
) -> dict:
    ep_file = get_episode_dir(project_name, episode_name, projects_root) / "episode.json"
    if not ep_file.is_file():
        raise FileNotFoundError(f"Episode not found: {project_name}/{episode_name}")
    return _read_json(ep_file)


def save_episode(
    project_name: str,
    episode_name: str,
    data: dict,
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
) -> dict:
    ep_slug = validate_slug(episode_name, "episode")
    ep_dir = get_episode_dir(project_name, ep_slug, projects_root)
    if not ep_dir.is_dir():
        raise FileNotFoundError(f"Episode not found: {project_name}/{ep_slug}")
    merged = dict(data)
    merged["id"] = ep_slug
    merged["updated_at"] = now_iso()
    _write_json_atomic(ep_dir / "episode.json", merged)
    return merged


def list_episodes(project_name: str, projects_root: Path | str = DEFAULT_PROJECTS_ROOT) -> list[dict]:
    ep_root = get_project_dir(project_name, projects_root) / "episodes"
    if not ep_root.is_dir():
        return []
    result = []
    for entry in sorted(ep_root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        efile = entry / "episode.json"
        if not efile.is_file():
            continue
        try:
            ep = _read_json(efile)
        except Exception:
            continue
        pages = ep.get("pages") or []
        done = sum(1 for pg in pages if pg.get("output") and (entry / pg["output"]).is_file())
        result.append(
            {
                "id": entry.name,
                "title": ep.get("title") or entry.name,
                "page_count": len(pages),
                "rendered_count": done,
                "updated_at": ep.get("updated_at") or "",
            }
        )
    return result


def next_page_id(episode: dict) -> str:
    """Compute the next sequential page id such as p001, p002, ..."""
    existing = {str(p.get("id", "")) for p in episode.get("pages") or []}
    max_num = 0
    for pid in existing:
        m = re.match(r"^p(\d+)$", pid)
        if m:
            max_num = max(max_num, int(m.group(1)))
    cand_num = max_num + 1
    while f"p{cand_num:03d}" in existing:
        cand_num += 1
    return f"p{cand_num:03d}"


def add_page(
    project_name: str,
    episode_name: str,
    prompt: str = "",
    preset: str = "bw",
    accent_color: str = "",
    page_id: str = "",
    title: str = "",
    characters: list[str] | None = None,
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
) -> dict:
    """Append a new page/panel entry to an episode and persist episode.json."""
    ep = load_episode(project_name, episode_name, projects_root)
    pid = validate_slug(page_id, "page id") if page_id else next_page_id(ep)
    if any(p.get("id") == pid for p in ep.get("pages") or []):
        raise FileExistsError(f"Page '{pid}' already exists in {project_name}/{episode_name}")
    page = default_page_data(
        pid,
        prompt=prompt,
        preset=preset,
        accent_color=accent_color,
        title=title or f"Page {len(ep.get('pages') or []) + 1}",
        characters=characters,
    )
    ep.setdefault("pages", []).append(page)
    save_episode(project_name, episode_name, ep, projects_root)
    return page


def update_page(
    project_name: str,
    episode_name: str,
    page_id: str,
    updates: dict,
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
) -> dict:
    """Update fields on an existing page entry and persist episode.json."""
    pid = validate_slug(page_id, "page id")
    ep = load_episode(project_name, episode_name, projects_root)
    for idx, pg in enumerate(ep.get("pages") or []):
        if pg.get("id") == pid:
            if "preset" in updates and updates["preset"] not in PRESETS:
                raise ValueError(f"Unknown preset: {updates['preset']}")
            merged = dict(pg)
            for key, val in updates.items():
                if key == "id":
                    continue
                merged[key] = val
            merged["updated_at"] = now_iso()
            ep["pages"][idx] = merged
            save_episode(project_name, episode_name, ep, projects_root)
            return merged
    raise KeyError(f"Page '{pid}' not found in {project_name}/{episode_name}")


def delete_page(
    project_name: str,
    episode_name: str,
    page_id: str,
    delete_output: bool = False,
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
) -> bool:
    """Delete a page entry from an episode (optionally removing its rendered PNG)."""
    pid = validate_slug(page_id, "page id")
    ep_dir = get_episode_dir(project_name, episode_name, projects_root)
    ep = load_episode(project_name, episode_name, projects_root)
    pages = ep.get("pages") or []
    kept = []
    removed = None
    for pg in pages:
        if pg.get("id") == pid:
            removed = pg
        else:
            kept.append(pg)
    if removed is None:
        raise KeyError(f"Page '{pid}' not found in {project_name}/{episode_name}")
    if delete_output and removed.get("output"):
        out_path = safe_resolve_under(ep_dir, removed["output"])
        if out_path.is_file():
            out_path.unlink()
    ep["pages"] = kept
    save_episode(project_name, episode_name, ep, projects_root)
    return True


def merge_tags(*chunks: str, exclude_lower: set[str] | None = None) -> str:
    """Join comma-separated prompt fragments while deduplicating case-insensitively."""
    seen: set[str] = set()
    blocked = {t.strip().lower() for t in (exclude_lower or set())}
    out: list[str] = []
    for chunk in chunks:
        if not chunk:
            continue
        normalized = str(chunk).replace("\uff0c", ",")
        for raw in normalized.split(","):
            tag = raw.strip()
            if not tag:
                continue
            low = tag.lower()
            if low in blocked or low in seen:
                continue
            seen.add(low)
            out.append(tag)
    return ", ".join(out)


def resolve_effective_loras(project: dict, page: dict, engine: str = "illustrious") -> list[dict]:
    """Combine project/page LoRAs and referenced character LoRAs for the chosen engine."""
    if engine == "qwen21":
        raw_loras = page["qwen_loras"] if page.get("qwen_loras") is not None else (project.get("qwen_loras") or [])
        char_lora_key = "qwen_lora"
    else:
        raw_loras = page["loras"] if page.get("loras") is not None else (project.get("loras") or [])
        char_lora_key = "lora"

    active: list[dict] = []
    seen_names: set[str] = set()

    for item in raw_loras:
        if isinstance(item, str):
            name, strength, enabled = item.strip(), 0.8, True
        else:
            name = str(item.get("name") or "").strip()
            strength = float(item.get("strength", 0.8))
            enabled = item.get("enabled", True) is not False
        if not name or not enabled or strength == 0.0:
            continue
        low = name.replace("\\", "/").lower()
        if low in seen_names:
            continue
        seen_names.add(low)
        active.append({"name": name, "strength": strength, "enabled": True})

    char_map = project.get("characters") or {}
    for cid in page.get("characters") or []:
        cdata = char_map.get(cid)
        if not isinstance(cdata, dict):
            continue
        clora = str(cdata.get(char_lora_key) or "").strip()
        if not clora:
            continue
        low = clora.replace("\\", "/").lower()
        if low in seen_names:
            continue
        seen_names.add(low)
        active.append(
            {
                "name": clora,
                "strength": float(cdata.get("lora_strength", 0.85)),
                "enabled": True,
            }
        )
    return active


def compose_render_spec(
    project: dict,
    page: dict,
    engine_override: str = "",
    hq_override: bool = False,
) -> dict:
    """Resolve prompts, anti-color-bleed rules, refs, LoRAs, and sampling params."""
    preset_key = str(page.get("preset") or "bw").strip()
    if preset_key not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_key}'. Choose from: {', '.join(PRESETS)}")

    engine = str(engine_override or page.get("engine") or project.get("engine") or DEFAULT_ENGINE).strip().lower()
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine '{engine}'. Choose from: {', '.join(ENGINES)}")

    char_map = project.get("characters") or {}
    char_triggers: list[str] = []
    ref_images: list[str] = []
    seen_refs: set[str] = set()
    for cid in page.get("characters") or []:
        cdata = char_map.get(cid)
        if not isinstance(cdata, dict):
            continue
        trig = str(cdata.get("trigger") or "").strip()
        if trig:
            char_triggers.append(trig)
        ref = str(cdata.get("ref_image") or "").strip()
        if ref and ref not in seen_refs:
            seen_refs.add(ref)
            ref_images.append(ref)

    width = int(page.get("width") or project.get("width") or 896)
    height = int(page.get("height") or project.get("height") or 1152)
    accent = str(page.get("accent_color") or "").strip()
    exclude_neg = SPOT_COLOR_BLOCKED_NEGATIVES if preset_key == "spot_color" else None

    if engine == "qwen21":
        q_preset = QWEN_PRESETS[preset_key]
        active_loras = resolve_effective_loras(project, page, engine="qwen21")
        qwen_turbo = (
            False
            if hq_override
            else (
                bool(page["qwen_turbo"])
                if page.get("qwen_turbo") is not None
                else bool(project.get("qwen_turbo", True))
            )
        )
        steps = int(page.get("steps")) if page.get("steps") else (8 if qwen_turbo else 25)
        cfg = (
            float(page["cfg"])
            if page.get("cfg") is not None
            else (1.0 if qwen_turbo else 4.0)
        )

        sections: list[str] = []
        if ref_images:
            sections.append(
                "Keep the exact face, hairstyle, outfit, and identity of the character(s) from the reference image(s)."
            )
        sections.append(q_preset["positive"] + ".")
        base_q = str(project.get("qwen_base_positive") or "").strip()
        if base_q:
            sections.append(base_q)
        if char_triggers:
            sections.append("Characters: " + "; ".join(char_triggers) + ".")
        scene = str(page.get("prompt") or "").strip()
        if scene:
            sections.append(scene)
        if preset_key == "spot_color" and accent:
            sections.append(
                f"Selective spot color: ONLY {accent} is vividly colored, everything else strictly pure black and white ink."
            )
        elif accent:
            sections.append(f"Accent color: {accent}.")

        positive = " ".join(s.strip() for s in sections if s and s.strip())
        negative = merge_tags(
            q_preset["negative"],
            str(project.get("qwen_base_negative") or ""),
            str(page.get("negative_extra") or ""),
            exclude_lower=exclude_neg,
        )
        return {
            "engine": "qwen21",
            "preset": preset_key,
            "checkpoint": "Qwen-Image-2.1 Omni",
            "turbo": qwen_turbo,
            "loras": active_loras,
            "ref_images": ref_images,
            "positive": positive,
            "negative": negative,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "sampler": "euler",
            "scheduler": "simple",
            "clip_skip": -1,
            "denoise": 1.0,
            "seed": page.get("seed"),
            "init_image": str(page.get("init_image") or "").strip(),
        }

    preset = PRESETS[preset_key]
    active_loras = resolve_effective_loras(project, page, engine="illustrious")
    has_manga_mode = any("manga_mode" in item["name"].lower() for item in active_loras)

    pos_chunks = []
    if has_manga_mode:
        pos_chunks.append("m4ng4")
    pos_chunks.append(preset["positive"])
    pos_chunks.append(str(project.get("base_positive") or ""))
    pos_chunks.extend(char_triggers)
    pos_chunks.append(str(page.get("prompt") or ""))

    if preset_key == "spot_color" and accent:
        pos_chunks.append(accent)
        pos_chunks.append("everything else black and white")
    elif accent:
        pos_chunks.append(accent)

    negative = merge_tags(
        preset["negative"],
        str(project.get("base_negative") or ""),
        str(page.get("negative_extra") or ""),
        exclude_lower=exclude_neg,
    )
    positive = merge_tags(*pos_chunks)

    checkpoint = str(page.get("checkpoint") or project.get("checkpoint") or DEFAULT_CHECKPOINT).strip()
    steps = int(page.get("steps") or project.get("steps") or 26)
    cfg = float(page.get("cfg") if page.get("cfg") is not None else (project.get("cfg") if project.get("cfg") is not None else 5.5))
    sampler = str(page.get("sampler") or project.get("sampler") or "euler_ancestral").strip()
    scheduler = str(page.get("scheduler") or project.get("scheduler") or "normal").strip()
    clip_skip = int(project.get("clip_skip") if project.get("clip_skip") is not None else -2)

    return {
        "engine": "illustrious",
        "preset": preset_key,
        "checkpoint": checkpoint,
        "turbo": False,
        "loras": active_loras,
        "ref_images": [],
        "positive": positive,
        "negative": negative,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "sampler": sampler,
        "scheduler": scheduler,
        "clip_skip": clip_skip,
        "denoise": page.get("denoise"),
        "seed": page.get("seed"),
        "init_image": str(page.get("init_image") or "").strip(),
    }


def backup_existing_output(output_path: Path) -> Path | None:
    """Copy an existing rendered page PNG to outputs/_history/ before overwriting."""
    if not output_path.is_file():
        return None
    hist_dir = output_path.parent / "_history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = output_path.stem
    ext = output_path.suffix or ".png"
    dest = hist_dir / f"{stem}_{ts}{ext}"
    suffix = 2
    while dest.exists():
        dest = hist_dir / f"{stem}_{ts}_{suffix}{ext}"
        suffix += 1
    shutil.copy2(output_path, dest)
    return dest


def list_page_history(
    project_name: str,
    episode_name: str,
    page_id: str,
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
) -> list[str]:
    """Return relative paths under episode_dir for historical renders of page_id (newest first)."""
    pid = validate_slug(page_id, "page id")
    ep_dir = get_episode_dir(project_name, episode_name, projects_root)
    hist_dir = ep_dir / "outputs" / "_history"
    if not hist_dir.is_dir():
        return []
    matches = [
        p
        for p in hist_dir.iterdir()
        if p.is_file() and p.name.startswith(f"{pid}_") and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    ]
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [f"outputs/_history/{p.name}" for p in matches]


def check_colab_status(session: str = "vid-gpu") -> dict:
    """Inspect local `colab sessions` output to check whether session is active."""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        return {
            "cli_found": False,
            "session": session,
            "active": False,
            "raw": "",
            "message": "google-colab-cli (`colab`) not found on PATH.",
        }
    utf8_env = {**os.environ, "PYTHONUTF8": "1"}
    try:
        proc = subprocess.run(
            [colab_bin, "sessions"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=12,
            env=utf8_env,
        )
        raw = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        active = bool(re.search(rf"(?<!\S){re.escape(session)}(?!\S)", raw)) and proc.returncode == 0
        return {
            "cli_found": True,
            "session": session,
            "active": active,
            "raw": raw.strip(),
            "message": f"Session '{session}' is active." if active else f"Session '{session}' not listed in `colab sessions`.",
        }
    except Exception as exc:
        return {
            "cli_found": True,
            "session": session,
            "active": False,
            "raw": "",
            "message": f"Failed to query `colab sessions`: {exc}",
        }


def _upload_file_to_colab(session: str, local_path: Path, remote_path: str, utf8_env: dict, log_cb) -> None:
    log_cb(f"Uploading {local_path.name} -> {session}:{remote_path} ...")
    subprocess.run(["colab", "upload", "-s", session, str(local_path), remote_path], check=True, env=utf8_env)


def run_colab_worker(
    session: str,
    worker_path: str,
    job: dict,
    log_cb=None,
    fallback_remote: str = "/content/last_manga.png",
) -> tuple[str, int | None]:
    """Dispatch a JOB_B64 worker script to Colab with 3x pre-submit disconnect retry."""
    emit = log_cb or (lambda msg: print(msg, flush=True))
    utf8_env = {**os.environ, "PYTHONUTF8": "1"}
    job_b64 = base64.b64encode(json.dumps(job, ensure_ascii=False).encode("utf-8")).decode("ascii")
    cmd = [
        "colab",
        "exec",
        "-s",
        session,
        "--timeout",
        "0",
        "--env",
        f"JOB_B64={job_b64}",
        "-f",
        worker_path,
    ]

    remote_out = None
    seed_used = None
    rc = 1
    for attempt in (1, 2, 3):
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=utf8_env,
        )
        remote_out = None
        seed_used = None
        submitted = False
        lost_conn = False
        transient_net_err = False
        assert proc.stdout is not None
        for line in proc.stdout:
            emit(line.rstrip("\r\n"))
            stripped = line.strip()
            if stripped.startswith("Submitted prompt_id="):
                submitted = True
            if stripped.startswith("OUTPUT_REMOTE="):
                remote_out = stripped.split("=", 1)[1].strip()
            if stripped.startswith("SEED_USED="):
                try:
                    seed_used = int(stripped.split("=", 1)[1].strip())
                except ValueError:
                    pass
            if "ReadTimeout" in line or "Read timed out." in line or "ConnectionError" in line:
                transient_net_err = True
            if "Connection was lost." in line:
                lost_conn = True
                if "RuntimeError: Connection was lost." in line:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    break
        try:
            proc.stdout.close()
        except OSError:
            pass
        rc = proc.wait()
        if rc == 0 and not lost_conn:
            break
        if (lost_conn or transient_net_err) and not submitted and attempt < 3:
            if lost_conn:
                emit(
                    f"[cli/manga] Colab WebSocket dropped before submit (attempt {attempt}/3); "
                    "restarting kernel and retrying..."
                )
                try:
                    subprocess.run(
                        ["colab", "restart-kernel", "-s", session],
                        check=False,
                        env=utf8_env,
                        timeout=30,
                    )
                except subprocess.TimeoutExpired:
                    emit("[cli/manga] restart-kernel timed out; continuing retry...")
                time.sleep(2)
            else:
                emit(f"[cli/manga] Transient proxy ReadTimeout before submit (attempt {attempt}/3); retrying in 3s...")
                time.sleep(3)
            continue
        if lost_conn and submitted:
            raise RuntimeError(
                f"Connection dropped AFTER submitting render to '{session}'. "
                f"Pull when done: colab download -s {session} {fallback_remote} out.png"
            )
        raise RuntimeError(f"colab exec failed with exit code {rc}")

    if rc != 0:
        raise RuntimeError(f"colab exec failed with exit code {rc}")
    if not remote_out:
        raise RuntimeError("Render finished without OUTPUT_REMOTE marker.")
    return remote_out, seed_used


def render_page(
    project_name: str,
    episode_name: str,
    page_id: str,
    session: str = "vid-gpu",
    force: bool = False,
    seed_override: int | None = None,
    reroll: bool = False,
    save_drive: bool = False,
    engine_override: str = "",
    hq_override: bool = False,
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
    log_cb=None,
) -> dict:
    """Render one manga page via Qwen-Image-2.1 or Illustrious on Colab and update episode.json."""
    emit = log_cb or (lambda msg: print(msg, flush=True))
    project = load_project(project_name, projects_root)
    ep = load_episode(project_name, episode_name, projects_root)
    proj_dir = get_project_dir(project_name, projects_root)
    ep_dir = get_episode_dir(project_name, episode_name, projects_root)
    pid = validate_slug(page_id, "page id")

    page = None
    for item in ep.get("pages") or []:
        if item.get("id") == pid:
            page = item
            break
    if page is None:
        raise KeyError(f"Page '{pid}' not found in {project_name}/{episode_name}")

    out_rel = f"outputs/{pid}.png"
    out_abs = ep_dir / out_rel
    if out_abs.is_file() and not force and not reroll and seed_override is None:
        emit(f"[SKIP] {project_name}/{episode_name}/{pid} already rendered: {out_abs}")
        return {"skipped": True, "page_id": pid, "output": out_rel, "path": str(out_abs)}

    spec = compose_render_spec(project, page, engine_override=engine_override, hq_override=hq_override)
    if reroll:
        seed = random.randint(1, 2**48 - 1)
    elif seed_override is not None:
        seed = int(seed_override)
    elif spec["seed"] is not None:
        seed = int(spec["seed"])
    else:
        seed = random.randint(1, 2**48 - 1)

    utf8_env = {**os.environ, "PYTHONUTF8": "1"}

    # Upload local LoRA files if any LoRA entry points to a local file path.
    remote_loras = []
    for item in spec["loras"]:
        name = item["name"]
        if os.path.isfile(name):
            abs_lora = Path(name).resolve()
            remote_path = f"/content/ComfyUI/models/loras/{abs_lora.name}"
            _upload_file_to_colab(session, abs_lora, remote_path, utf8_env, emit)
            remote_loras.append({"name": abs_lora.name, "strength": item["strength"], "enabled": True})
        else:
            remote_loras.append(item)

    if spec["engine"] == "qwen21":
        char_dir = proj_dir / "characters"
        remote_refs: list[str] = []
        stamp = datetime.datetime.now().strftime("%H%M%S_%f")[:11]
        for idx, ref_name in enumerate(spec.get("ref_images") or [], 1):
            local_ref = safe_resolve_under(char_dir, ref_name)
            if not local_ref.is_file():
                raise FileNotFoundError(f"Character reference image not found: {local_ref}")
            rname = f"manga_ref_{pid}_{stamp}_{idx}{local_ref.suffix or '.png'}"
            _upload_file_to_colab(session, local_ref, f"/content/ComfyUI/input/{rname}", utf8_env, emit)
            remote_refs.append(rname)

        if spec["init_image"]:
            cand_local = Path(spec["init_image"])
            if not cand_local.is_absolute():
                cand_local = safe_resolve_under(ep_dir, spec["init_image"])
            if not cand_local.is_file():
                raise FileNotFoundError(f"Init image not found: {cand_local}")
            rname = f"manga_init_{pid}_{stamp}{cand_local.suffix or '.png'}"
            _upload_file_to_colab(session, cand_local, f"/content/ComfyUI/input/{rname}", utf8_env, emit)
            remote_refs.append(rname)

        job = {
            "prompt": spec["positive"],
            "negative_prompt": spec["negative"],
            "image_names": remote_refs,
            "drive_images": [],
            "steps": spec["steps"],
            "cfg": spec["cfg"],
            "turbo": bool(spec["turbo"]),
            "loras": [{"name": item["name"], "strength": item["strength"]} for item in remote_loras],
            "resolution": 1024,
            "width": spec["width"],
            "height": spec["height"],
            "seed": seed,
            "save_drive": bool(save_drive),
        }
        worker_script = REMOTE_QWEN_WORKER
        fallback_remote = "/content/last_image.png"
        mode_desc = f"qwen21/{'turbo' if spec['turbo'] else 'hq'}, refs={len(remote_refs)}"
    else:
        remote_init_name = ""
        init_raw = spec["init_image"]
        if init_raw:
            cand_local = Path(init_raw)
            if not cand_local.is_absolute():
                cand_local = safe_resolve_under(ep_dir, init_raw)
            if not cand_local.is_file():
                raise FileNotFoundError(f"Init image not found: {cand_local}")
            stamp = datetime.datetime.now().strftime("%H%M%S_%f")[:11]
            remote_init_name = f"manga_init_{pid}_{stamp}{cand_local.suffix or '.png'}"
            _upload_file_to_colab(session, cand_local, f"/content/ComfyUI/input/{remote_init_name}", utf8_env, emit)

        job = {
            "checkpoint": spec["checkpoint"],
            "loras": remote_loras,
            "prompt": spec["positive"],
            "negative_prompt": spec["negative"],
            "width": spec["width"],
            "height": spec["height"],
            "steps": spec["steps"],
            "cfg": spec["cfg"],
            "sampler": spec["sampler"],
            "scheduler": spec["scheduler"],
            "clip_skip": spec["clip_skip"],
            "denoise": spec["denoise"],
            "seed": seed,
            "init_image": remote_init_name,
            "filename_prefix": f"{project_name}_{episode_name}_{pid}",
            "save_drive": bool(save_drive),
        }
        worker_script = REMOTE_MANGA_WORKER
        fallback_remote = "/content/last_manga.png"
        mode_desc = f"illustrious/{spec['checkpoint']}"

    update_page(project_name, episode_name, pid, {"status": "rendering"}, projects_root=projects_root)
    emit(f"Dispatching manga render {project_name}/{episode_name}/{pid} ({mode_desc}, preset={spec['preset']}, seed={seed}) ...")

    try:
        remote_out, seed_used = run_colab_worker(
            session,
            worker_script,
            job,
            log_cb=emit,
            fallback_remote=fallback_remote,
        )
        out_abs.parent.mkdir(parents=True, exist_ok=True)
        backed_up = backup_existing_output(out_abs)
        if backed_up:
            emit(f"Backed up previous render -> {backed_up.name}")
        emit(f"Downloading {session}:{remote_out} -> {out_abs} ...")
        subprocess.run(["colab", "download", "-s", session, remote_out, str(out_abs)], check=True, env=utf8_env)
        size_mb = out_abs.stat().st_size / (1024 * 1024)
        final_seed = seed_used if seed_used is not None else seed
        update_page(
            project_name,
            episode_name,
            pid,
            {"status": "done", "output": out_rel, "last_seed": final_seed},
            projects_root=projects_root,
        )
        emit(f"DONE {pid} ({size_mb:.2f} MB, seed={final_seed}): {out_abs}")
        return {
            "skipped": False,
            "page_id": pid,
            "engine": spec["engine"],
            "output": out_rel,
            "path": str(out_abs),
            "seed": final_seed,
        }
    except Exception:
        update_page(project_name, episode_name, pid, {"status": "error"}, projects_root=projects_root)
        raise


def refine_page_qwen(
    project_name: str,
    episode_name: str,
    page_id: str,
    instruction: str,
    session: str = "vid-gpu",
    steps: int = 8,
    save_drive: bool = False,
    projects_root: Path | str = DEFAULT_PROJECTS_ROOT,
    log_cb=None,
) -> dict:
    """Run optional Qwen-Image-2.1 local polish/edit on an already rendered manga page."""
    emit = log_cb or (lambda msg: print(msg, flush=True))
    prompt_text = str(instruction or "").strip()
    if not prompt_text:
        raise ValueError("Refinement instruction cannot be empty.")

    ep_dir = get_episode_dir(project_name, episode_name, projects_root)
    pid = validate_slug(page_id, "page id")
    out_rel = f"outputs/{pid}.png"
    out_abs = ep_dir / out_rel
    if not out_abs.is_file():
        raise FileNotFoundError(f"Page '{pid}' has no rendered PNG yet ({out_abs}). Render it first.")

    utf8_env = {**os.environ, "PYTHONUTF8": "1"}
    stamp = datetime.datetime.now().strftime("%H%M%S_%f")[:11]
    remote_in = f"manga_refine_{pid}_{stamp}.png"
    _upload_file_to_colab(session, out_abs, f"/content/ComfyUI/input/{remote_in}", utf8_env, emit)

    job = {
        "prompt": prompt_text,
        "negative_prompt": "",
        "image_names": [remote_in],
        "drive_images": [],
        "steps": int(steps),
        "cfg": 1.0 if int(steps) <= 8 else 5.0,
        "turbo": int(steps) <= 8,
        "loras": [],
        "resolution": 1024,
        "width": 0,
        "height": 0,
        "seed": None,
        "save_drive": bool(save_drive),
    }

    update_page(project_name, episode_name, pid, {"status": "rendering"}, projects_root=projects_root)
    emit(f"Dispatching Qwen-Image-2.1 refine on {project_name}/{episode_name}/{pid} ...")
    try:
        remote_out, _ = run_colab_worker(
            session,
            REMOTE_QWEN_WORKER,
            job,
            log_cb=emit,
            fallback_remote="/content/last_image.png",
        )
        backed_up = backup_existing_output(out_abs)
        if backed_up:
            emit(f"Backed up pre-refine page -> {backed_up.name}")
        emit(f"Downloading {session}:{remote_out} -> {out_abs} ...")
        subprocess.run(["colab", "download", "-s", session, remote_out, str(out_abs)], check=True, env=utf8_env)
        update_page(
            project_name,
            episode_name,
            pid,
            {"status": "done", "output": out_rel},
            projects_root=projects_root,
        )
        emit(f"DONE Qwen refine on {pid}: {out_abs}")
        return {"page_id": pid, "output": out_rel, "path": str(out_abs)}
    except Exception:
        update_page(project_name, episode_name, pid, {"status": "error"}, projects_root=projects_root)
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Manage serialized manga projects/episodes and render pages on no-UI Colab ComfyUI."
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-project", help="Create a new manga project under manga_projects/")
    p_init.add_argument("project", help="Project slug (letters, digits, _ or -)")
    p_init.add_argument("--title", default="", help="Display title")
    p_init.add_argument("--engine", choices=list(ENGINES), default=DEFAULT_ENGINE, help="Default engine (default: qwen21)")
    p_init.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Default Illustrious/SDXL checkpoint")

    p_ep = sub.add_parser("new-episode", help="Create a new episode inside a manga project")
    p_ep.add_argument("project", help="Project slug")
    p_ep.add_argument("episode", help="Episode slug (e.g. ep01)")
    p_ep.add_argument("--title", default="", help="Episode display title")
    p_ep.add_argument("--pages", type=int, default=1, help="Initial blank page count (default: 1)")
    p_ep.add_argument("--preset", choices=list(PRESETS), default="bw", help="Default preset for new pages")

    p_add = sub.add_parser("add-page", help="Add a page/panel script to an episode")
    p_add.add_argument("project", help="Project slug")
    p_add.add_argument("episode", help="Episode slug")
    p_add.add_argument("-p", "--prompt", required=True, help="Scene / panel prompt")
    p_add.add_argument("--preset", choices=list(PRESETS), default="bw", help="Style preset")
    p_add.add_argument("--accent", default="", help="Selective accent color (for spot_color preset)")
    p_add.add_argument("--id", dest="page_id", default="", help="Explicit page id (default: auto p001, p002...)")
    p_add.add_argument("--title", default="", help="Page display title")
    p_add.add_argument("--char", action="append", default=[], help="Character id from project.json (repeatable)")

    p_list = sub.add_parser("list", help="List projects, episodes, or pages")
    p_list.add_argument("project", nargs="?", default="", help="Optional project slug")
    p_list.add_argument("episode", nargs="?", default="", help="Optional episode slug")

    p_ren = sub.add_parser("render", help="Render one page or batch-render an entire episode on Colab GPU")
    p_ren.add_argument("project", help="Project slug")
    p_ren.add_argument("episode", help="Episode slug")
    p_ren.add_argument("--page", default="", help="Single page id to render (omit to render whole episode)")
    p_ren.add_argument("-s", "--session", default="vid-gpu", help="Colab session name (default: vid-gpu)")
    p_ren.add_argument("--force", action="store_true", help="Re-render even if output PNG already exists")
    p_ren.add_argument("--reroll", action="store_true", help="Force a brand-new random seed")
    p_ren.add_argument("--seed", type=int, default=None, help="Explicit seed override (single page)")
    p_ren.add_argument("--engine", choices=list(ENGINES), default="", help="Override engine for this run (qwen21 or illustrious)")
    p_ren.add_argument("--hq", action="store_true", help="High-quality 25-step non-Turbo Qwen-Image-2.1 pass")
    p_ren.add_argument("--refine", default="", help="Run Qwen-Image-2.1 refinement on an existing page with this instruction")
    p_ren.add_argument("--refine-steps", type=int, default=8, help="Steps for --refine Qwen pass (default: 8)")
    p_ren.add_argument("--save-drive", action="store_true", help="Also copy PNG to Drive AI_Model/outputs/manga/")
    p_ren.add_argument("--no-notify", action="store_true", help="Disable Windows desktop notification")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "init-project":
            proj = init_project(args.project, title=args.title, checkpoint=args.checkpoint, engine=args.engine)
            print(f"Created project '{proj['name']}' (engine={proj['engine']}) -> {get_project_dir(proj['name'])}")
            return 0

        if args.command == "new-episode":
            ep = create_episode(
                args.project,
                args.episode,
                title=args.title,
                pages=args.pages,
                preset=args.preset,
            )
            print(f"Created episode '{args.project}/{ep['id']}' with {len(ep['pages'])} page(s).")
            return 0

        if args.command == "add-page":
            pg = add_page(
                args.project,
                args.episode,
                prompt=args.prompt,
                preset=args.preset,
                accent_color=args.accent,
                page_id=args.page_id,
                title=args.title,
                characters=args.char,
            )
            print(f"Added page '{pg['id']}' ({pg['preset']}) to {args.project}/{args.episode}.")
            return 0

        if args.command == "list":
            if not args.project:
                projects = list_projects()
                if not projects:
                    print("No manga projects yet. Create one with: python cli/manga.py init-project my_manga")
                    return 0
                for item in projects:
                    print(f"- {item['name']} ({item['title']}) | ckpt={item['checkpoint']} | episodes={item['episode_count']}")
                return 0
            if not args.episode:
                eps = list_episodes(args.project)
                if not eps:
                    print(f"No episodes in '{args.project}'. Create one with: python cli/manga.py new-episode {args.project} ep01")
                    return 0
                for item in eps:
                    print(f"- {item['id']} ({item['title']}) | rendered {item['rendered_count']}/{item['page_count']}")
                return 0
            ep = load_episode(args.project, args.episode)
            for pg in ep.get("pages") or []:
                status = pg.get("status", "pending")
                out = pg.get("output") or "-"
                snippet = (pg.get("prompt") or "")[:60]
                print(f"- {pg['id']} [{pg.get('preset', 'bw')}] status={status} out={out} | {snippet}")
            return 0

        if args.command == "render":
            notify_on = not args.no_notify
            if args.refine:
                if not args.page:
                    print("ERROR: --refine requires --page <id>.", file=sys.stderr)
                    return 2
                res = refine_page_qwen(
                    args.project,
                    args.episode,
                    args.page,
                    args.refine,
                    session=args.session,
                    steps=args.refine_steps,
                    save_drive=args.save_drive,
                )
                notify("漫画精修完成", f"{args.project}/{args.episode}/{res['page_id']}", ok=True, enabled=notify_on)
                return 0

            ep = load_episode(args.project, args.episode)
            pages = ep.get("pages") or []
            if args.page:
                targets = [args.page]
            else:
                targets = [pg["id"] for pg in pages]
            if not targets:
                print(f"No pages to render in {args.project}/{args.episode}.")
                return 0

            rendered = 0
            skipped = 0
            for idx, pid in enumerate(targets, 1):
                if len(targets) > 1:
                    print(f"\n=== Page [{idx}/{len(targets)}] {pid} ===", flush=True)
                res = render_page(
                    args.project,
                    args.episode,
                    pid,
                    session=args.session,
                    force=args.force,
                    seed_override=args.seed if len(targets) == 1 else None,
                    reroll=args.reroll,
                    save_drive=args.save_drive,
                    engine_override=args.engine,
                    hq_override=args.hq,
                )
                if res.get("skipped"):
                    skipped += 1
                else:
                    rendered += 1

            notify(
                "漫画渲染完成",
                f"{args.project}/{args.episode}: 新渲染 {rendered} 页，跳过 {skipped} 页",
                ok=True,
                enabled=notify_on,
            )
            return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if getattr(args, "command", "") == "render":
            notify("漫画渲染失败", str(exc)[:120], ok=False, enabled=not getattr(args, "no_notify", False))
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
