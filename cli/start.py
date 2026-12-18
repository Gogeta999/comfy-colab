"""Interactive bilingual (ZH/EN) smart start wizard for Comfy Colab CLI."""

from __future__ import annotations

import argparse
import getpass
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = Path(os.path.dirname(SCRIPT_DIR))

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

MANGA_DOWNLOAD_SPEC = ";".join(
    [
        "checkpoints/Illustrious/Manga-Vision-IL-V1.safetensors=1435042",
        "loras/Illustrious/Manga_Mode_Illustrious.safetensors=1415781",
        "loras/Illustrious/Monochrome_Comic_IL2.0.safetensors=1708749",
        "loras/SDXL/BandW-Manga.safetensors="
        "https://huggingface.co/alvdansen/BandW-Manga/resolve/main/BW-000014.safetensors",
    ]
)

STRINGS: dict[str, dict[str, str]] = {
    "zh": {
        "banner": "Comfy Colab CLI · 智能引导启动器",
        "status_title": "当前环境状态",
        "colab_ok": "已安装",
        "colab_missing": "未安装（请先运行: uv tool install google-colab-cli 或 pip install -r requirements.txt）",
        "sessions_label": "活跃 Colab 会话",
        "sessions_none": "无（首次使用请选 [1] 下载模型，或选 [2] 启动 GPU）",
        "tokens_label": "本地 .env 密钥",
        "workspace_label": "本地工作区",
        "smart_tip_no_cli": "提示：请先安装并登录 google-colab-cli（运行 colab sessions 验证）。",
        "smart_tip_idle": "建议：首次使用先选 [1] 用便宜 CPU 机把模型下载进 Google Drive；已有模型则选 [2] 启动 GPU。",
        "smart_tip_active": "检测到活跃会话：{sessions}。可直接选 [3] 打开漫画工作台，或 [4]/[5] 开始出图/出视频。",
        "menu_title": "请选择要执行的操作（输入编号后回车）",
        "m1": "1. 首次上手 / 下载模型到 Google Drive（便宜 CPU 机，下完自动关机）",
        "m2": "2. 启动 Colab GPU 引擎并预热模型（开机 → 挂载 Drive → 启动服务）",
        "m3": "3. 打开本地漫画工作台（http://127.0.0.1:8788，挂远端 Colab GPU）",
        "m4": "4. 生图 / 改图（Qwen-Image-2.1 文生图 / 单图改图 / 批量目录）",
        "m5": "5. 生成视频（Wan 2.2 14B 图生视频 / MiniMax H3 带立体声）",
        "m6": "6. 角色 LoRA 微调训练（把 train_data/ 照片训成专属角色权重）",
        "m7": "7. 打开私密 ComfyUI 网页节点 UI（SSH 本地转发 :8188）",
        "m8": "8. 查看会话 / 算力点余额 / 一键关机省钱",
        "m9": "9. 启动无审查 LLM 对话 / OpenAI API 网关（Qwen4-35B-A3B :8080）",
        "m_lang": "L. 切换语言 / Switch to English",
        "m0": "0. 退出",
        "prompt_choice": "请输入选项",
        "invalid_choice": "无效选项，请重新输入。",
        "press_enter": "按回车键返回主菜单...",
        "bye": "已退出。用完 GPU 记得选 [8] 或运行 colab stop 关机省算力点！",
        # Step 1: Download
        "dl_title": "首次使用 · 下载模型到 Google Drive (MyDrive/AI_Model/)",
        "dl_guide": (
            "接下来会按顺序做 4 件事（只用最便宜的 CPU 运行时，几乎不扣 GPU 算力点）：\n"
            "  第 1 步：创建临时 CPU 会话 (model-dl)\n"
            "  第 2 步：挂载 Google Drive（按提示打开浏览器完成授权，回终端按回车直到出现 Mounted at /content/drive）\n"
            "  第 3 步：把选中的模型下载进 Google Drive 的 AI_Model/ 目录\n"
            "  第 4 步：下载完成后自动关机 (colab stop -s model-dl)"
        ),
        "dl_pick": (
            "请选择要下载的模型包：\n"
            "  1. 漫画创作全套 (~7.9 GB: Manga-Vision-IL-V1 底模 + 3 个漫画 LoRA，需 CIVITAI_TOKEN)\n"
            "  2. Qwen-Image-2.1 生图/改图模型 (~17.4 GB，免 Token 或可选 HF_TOKEN)\n"
            "  3. 视频模型包 (Wan 2.2 14B + MiniMax H3，~72.8 GB)\n"
            "  4. 基础全套 (Qwen-Image-2.1 + 视频模型)\n"
            "  5. 全部下载 (Qwen-Image-2.1 + 漫画全套 + 视频模型)\n"
            "  0. 返回主菜单"
        ),
        "need_civitai": (
            "漫画模型包含 Civitai 权重，需要 CIVITAI_TOKEN（可到 https://civitai.com/user/account -> API Keys 获取）。\n"
            "当前 .env 未检测到 CIVITAI_TOKEN，请输入（输入时隐藏，直接回车跳过仅打印命令）:"
        ),
        "exec_mode_pick": "执行方式：1. 立即自动执行（推荐）  2. 仅打印命令不执行  0. 返回",
        "cmds_header": "以下是可直接复制执行的命令（密钥已脱敏）：",
        "running_step": ">>> 正在执行：{step}",
        "drivemount_hint": "【操作提示】请留意下方弹出的 Google 授权链接，在浏览器点击允许后回到终端按回车，直到看到 Mounted at /content/drive。",
        "step_failed": "命令执行失败（退出码 {rc}），已中止后续步骤。",
        "dl_done": "模型下载流程已完成！现在回主菜单选 [2] 启动 GPU 即可开始创作。",
        # Step 2: Boot GPU
        "boot_title": "启动 Colab GPU 引擎并预热模型",
        "boot_gpu_pick": (
            "请选择 GPU 型号：\n"
            "  1. L4 (24 GB，推荐：漫画 / Qwen-Image-2.1 / Wan 2.2 性价比最高)\n"
            "  2. A100 (40/80 GB，极速出片 / MiniMax H3)\n"
            "  3. G4 (高端极速，需 Pro+ / AI Ultra)\n"
            "  0. 返回主菜单"
        ),
        "boot_preload_pick": (
            "请选择要预热到高速 SSD 的模型包（预热后出图无需走慢速 Drive）：\n"
            "  1. 漫画模型包 (PRELOAD=manga)\n"
            "  2. 漫画 + Qwen-2.1 精修 (PRELOAD=manga,qwen)\n"
            "  3. 生图 + 视频默认包 (PRELOAD=qwen,wan22)\n"
            "  4. 全套含 MiniMax H3 (PRELOAD=qwen,wan22,minimax)\n"
            "  5. 不预热，直接读取 Drive (PRELOAD=none)\n"
            "  0. 返回"
        ),
        "boot_session_prompt": "请输入会话名称 [默认: {default}]",
        "boot_already_active": "检测到会话 '{session}' 已在运行，将跳过创建新机，直接确认挂载并启动/刷新 ComfyUI 服务。",
        "boot_done": "Colab GPU 引擎已就绪！现在可选 [3] 打开漫画工作台，或 [4]/[5] 开始生成。",
        # Step 3: Manga Studio
        "manga_warn_offline": "提示：未在活跃会话中看到 '{session}'。你仍可先打开网页编辑分镜脚本，但点渲染前请先选 [2] 启动 GPU。",
        "manga_port_prompt": "本地网页端口 [默认: 8788]",
        "manga_launch_hint": "正在启动本地漫画工作台（按 Ctrl+C 可返回主菜单，不会关停远端 Colab GPU）...",
        # Step 4: Image
        "img_title": "Qwen-Image-2.1 生图 / 改图",
        "img_mode_pick": (
            "请选择模式：\n"
            "  1. 单图精准改图（上传本地图片 + 文字指令）\n"
            "  2. 纯文生图（输入提示词直接出图）\n"
            "  3. 批量处理 assets/ 文件夹中的所有图片\n"
            "  0. 返回"
        ),
        "prompt_img_path": "请输入本地图片路径 [默认: image.png]",
        "prompt_text": "请输入提示词 / 改图指令（支持中英文）",
        "prompt_required": "提示词不能为空。",
        # Step 5: Video
        "vid_title": "生成视频（Wan 2.2 / MiniMax H3）",
        "vid_mode_pick": (
            "请选择视频模型：\n"
            "  1. Wan 2.2 14B 图生视频（L4 24GB 可跑，4 步加速）\n"
            "  2. MiniMax H3 图生/文生视频 + 原生立体声（推荐 A100 / G4）\n"
            "  0. 返回"
        ),
        "vid_img_opt": "请输入参考图路径（MiniMax 文生视频可直接回车留空）",
        "vid_seconds": "视频时长秒数 [默认: 5]",
        # Step 6: LoRA Training
        "lora_title": "角色 LoRA 微调训练（Qwen-Image-2.1）",
        "lora_empty_warn": "当前 train_data/ 目录内没有图片。请先放入 8–15 张同一角色不同角度/光线的照片后再开始训练。",
        "lora_found": "检测到 train_data/ 中有 {count} 张训练照片。",
        "lora_name_prompt": "请输入 LoRA 名称（英文/数字/下划线，例如 my_char_v1）",
        "lora_trigger_prompt": "请输入角色触发词 [默认: ohwx woman]",
        "lora_steps_prompt": "训练步数 [默认: 500]",
        # Step 7: UI
        "ui_title": "打开私密 ComfyUI 网页节点 UI",
        "ui_port_prompt": "本地转发端口 [默认: 8188]",
        # Step 8: Sessions & Stop
        "ops_title": "会话状态 / 算力点余额 / 关机",
        "ops_usage": "正在查询 colab sessions 与 colab usage ...",
        "ops_stop_pick": "输入要关机的会话编号（0 返回）",
        "ops_no_active": "当前没有运行中的 Colab 会话，无需关机。",
        "ops_stopped": "已关闭会话 '{session}'，停止计费并清理 /content/ 临时盘。",
        # Step 9: LLM API & Chat
        "llm_title": "无审查 LLM 对话 / OpenAI API 网关（llama-server）",
        "llm_mode_pick": (
            "请选择要执行的操作：\n"
            "  1. 开机并启动 Colab LLM 服务（L4 / A100 → 挂载 Drive → 运行 colab/llm_server.py）\n"
            "  2. 打开本地纯 API 网关隧道（http://127.0.0.1:8080/v1，不弹浏览器）\n"
            "  3. 打开本地网页聊天 + API 隧道（http://127.0.0.1:8080，自动弹浏览器）\n"
            "  0. 返回主菜单"
        ),
        "llm_port_prompt": "本地 API / 聊天端口 [默认: 8080]",
        "llm_boot_done": "Colab LLM 服务已就绪！接下来可在菜单 [9] 里选 [2] 开 API 网关或 [3] 开网页聊天。",
    },
    "en": {
        "banner": "Comfy Colab CLI · Smart Guided Launcher",
        "status_title": "Environment Status",
        "colab_ok": "Installed",
        "colab_missing": "Missing (run: uv tool install google-colab-cli or pip install -r requirements.txt)",
        "sessions_label": "Active Colab sessions",
        "sessions_none": "None (pick [1] for first-time model download, or [2] to boot GPU)",
        "tokens_label": "Local .env tokens",
        "workspace_label": "Local workspaces",
        "smart_tip_no_cli": "Tip: Install and sign in to google-colab-cli first (verify with `colab sessions`).",
        "smart_tip_idle": "Tip: First time here? Pick [1] to download models into Google Drive on a cheap CPU runtime; otherwise pick [2] to boot a GPU.",
        "smart_tip_active": "Active session(s) detected: {sessions}. You can jump straight to [3] Manga Studio or [4]/[5] Image/Video.",
        "menu_title": "Choose an action (enter number + Enter)",
        "m1": "1. First-Time Setup / Download Models to Google Drive (cheap CPU runtime + auto-stop)",
        "m2": "2. Boot Colab GPU & Preload Models (new session -> drivemount -> server.py)",
        "m3": "3. Open Local Manga Web Studio (http://127.0.0.1:8788 -> remote Colab GPU)",
        "m4": "4. Generate / Edit Images (Qwen-Image-2.1 T2I / I2I Edit / Batch Folder)",
        "m5": "5. Generate Videos (Wan 2.2 14B I2V / MiniMax H3 + Stereo Audio)",
        "m6": "6. Train Character LoRA (fine-tune photos in train_data/)",
        "m7": "7. Open Private ComfyUI Node Web UI (SSH local forward :8188)",
        "m8": "8. Check Sessions, Compute Units & Stop GPU",
        "m9": "9. Uncensored LLM Chat & OpenAI API Gateway (Qwen4-35B-A3B :8080)",
        "m_lang": "L. Switch Language / 切换为简体中文",
        "m0": "0. Exit",
        "prompt_choice": "Enter choice",
        "invalid_choice": "Invalid choice, please try again.",
        "press_enter": "Press Enter to return to main menu...",
        "bye": "Goodbye! Remember to stop idle GPUs via [8] or `colab stop` to save compute units.",
        # Step 1: Download
        "dl_title": "First-Time Setup · Download Models to Google Drive (MyDrive/AI_Model/)",
        "dl_guide": (
            "This guided flow runs 4 steps on an inexpensive CPU runtime (minimal compute unit cost):\n"
            "  Step 1: Create temporary CPU session (model-dl)\n"
            "  Step 2: Mount Google Drive (complete browser OAuth, then press Enter until `Mounted at /content/drive`)\n"
            "  Step 3: Download selected model pack into Google Drive AI_Model/\n"
            "  Step 4: Automatically stop the CPU runtime (`colab stop -s model-dl`)"
        ),
        "dl_pick": (
            "Choose a model pack to download:\n"
            "  1. Manga Creation Pack (~7.9 GB: Manga-Vision-IL-V1 + 3 Manga LoRAs, needs CIVITAI_TOKEN)\n"
            "  2. Qwen-Image-2.1 Image / Edit Pack (~17.4 GB, optional HF_TOKEN)\n"
            "  3. Video Pack (Wan 2.2 14B + MiniMax H3, ~72.8 GB)\n"
            "  4. Base Bundle (Qwen-Image-2.1 + Video Pack)\n"
            "  5. Everything (Qwen-Image-2.1 + Manga Pack + Video Pack)\n"
            "  0. Back to main menu"
        ),
        "need_civitai": (
            "The Manga Pack includes Civitai weights and requires CIVITAI_TOKEN (https://civitai.com/user/account -> API Keys).\n"
            "CIVITAI_TOKEN not found in .env. Paste token (hidden; press Enter to skip and print commands only):"
        ),
        "exec_mode_pick": "Mode: 1. Run automatically now (Recommended)  2. Print commands only  0. Back",
        "cmds_header": "Commands ready to inspect or copy (tokens masked):",
        "running_step": ">>> Running: {step}",
        "drivemount_hint": "[ACTION NEEDED] Open the Google OAuth URL printed below, approve Drive access, then return here and press Enter until `Mounted at /content/drive`.",
        "step_failed": "Command failed (exit code {rc}); stopping remaining steps.",
        "dl_done": "Model download finished! Return to the main menu and pick [2] to boot your GPU.",
        # Step 2: Boot GPU
        "boot_title": "Boot Colab GPU Engine & Preload Models",
        "boot_gpu_pick": (
            "Select GPU tier:\n"
            "  1. L4 (24 GB, Recommended: best value for Manga / Qwen-Image-2.1 / Wan 2.2)\n"
            "  2. A100 (40/80 GB, fastest renders / MiniMax H3)\n"
            "  3. G4 (High-end speed, requires Pro+ / AI Ultra)\n"
            "  0. Back to main menu"
        ),
        "boot_preload_pick": (
            "Select SSD preload pack (fast local NVMe loading instead of slow Drive reads):\n"
            "  1. Manga Pack (PRELOAD=manga)\n"
            "  2. Manga + Qwen-2.1 Refine (PRELOAD=manga,qwen)\n"
            "  3. Default Image + Video (PRELOAD=qwen,wan22)\n"
            "  4. Full Bundle incl. MiniMax H3 (PRELOAD=qwen,wan22,minimax)\n"
            "  5. Skip preload / read Drive directly (PRELOAD=none)\n"
            "  0. Back"
        ),
        "boot_session_prompt": "Session name [default: {default}]",
        "boot_already_active": "Session '{session}' is already active; skipping `colab new` and verifying Drive mount + ComfyUI server.",
        "boot_done": "Colab GPU server is ready! Pick [3] for Manga Studio or [4]/[5] for Image/Video.",
        # Step 3: Manga Studio
        "manga_warn_offline": "Note: '{session}' is not listed as active. You can still edit scripts locally, then pick [2] to boot GPU before rendering.",
        "manga_port_prompt": "Local web port [default: 8788]",
        "manga_launch_hint": "Launching local Manga Studio (press Ctrl+C to return here; your remote Colab GPU stays running)...",
        # Step 4: Image
        "img_title": "Qwen-Image-2.1 Image Generation & Editing",
        "img_mode_pick": (
            "Select mode:\n"
            "  1. Single-image precision edit (local photo + prompt)\n"
            "  2. Text-to-Image (prompt only)\n"
            "  3. Batch process all images in assets/\n"
            "  0. Back"
        ),
        "prompt_img_path": "Local image path [default: image.png]",
        "prompt_text": "Enter prompt / edit instruction (English or Chinese)",
        "prompt_required": "Prompt cannot be empty.",
        # Step 5: Video
        "vid_title": "Video Generation (Wan 2.2 / MiniMax H3)",
        "vid_mode_pick": (
            "Select video model:\n"
            "  1. Wan 2.2 14B Image-to-Video (runs on L4 24GB, 4-step turbo)\n"
            "  2. MiniMax H3 I2V/T2V + Native Stereo Audio (best on A100 / G4)\n"
            "  0. Back"
        ),
        "vid_img_opt": "Reference image path (press Enter to leave blank for MiniMax T2V)",
        "vid_seconds": "Duration in seconds [default: 5]",
        # Step 6: LoRA Training
        "lora_title": "Character LoRA Fine-Tuning (Qwen-Image-2.1)",
        "lora_empty_warn": "No images found in train_data/. Place 8-15 varied photos of your subject into train_data/ first.",
        "lora_found": "Found {count} training image(s) in train_data/.",
        "lora_name_prompt": "LoRA name (letters/digits/underscore, e.g. my_char_v1)",
        "lora_trigger_prompt": "Character trigger phrase [default: ohwx woman]",
        "lora_steps_prompt": "Training steps [default: 500]",
        # Step 7: UI
        "ui_title": "Open Private ComfyUI Node Web UI",
        "ui_port_prompt": "Local port [default: 8188]",
        # Step 8: Sessions & Stop
        "ops_title": "Sessions, Compute Units & Stop GPU",
        "ops_usage": "Querying `colab sessions` and `colab usage` ...",
        "ops_stop_pick": "Enter session number to stop (0 to go back)",
        "ops_no_active": "No active Colab sessions to stop.",
        "ops_stopped": "Stopped session '{session}' (billing stopped and /content/ wiped).",
        # Step 9: LLM API & Chat
        "llm_title": "Uncensored LLM Chat & OpenAI API Gateway (llama-server)",
        "llm_mode_pick": (
            "Choose an action:\n"
            "  1. Boot Colab GPU & start llama-server (L4 / A100 -> drivemount -> colab/llm_server.py)\n"
            "  2. Open local OpenAI API Gateway tunnel only (http://127.0.0.1:8080/v1, no browser)\n"
            "  3. Open local Web Chat + API tunnel (http://127.0.0.1:8080, auto-open browser)\n"
            "  0. Back to main menu"
        ),
        "llm_port_prompt": "Local API / chat port [default: 8080]",
        "llm_boot_done": "Colab LLM server is ready! Pick [9] -> [2] for API Gateway or [3] for Web Chat.",
    },
}


def t(lang: str, key: str, **kwargs) -> str:
    table = STRINGS.get(lang, STRINGS["zh"])
    text = table.get(key, STRINGS["en"].get(key, key))
    return text.format(**kwargs) if kwargs else text


def load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Parse local .env KEY=VALUE pairs safely without ever printing values."""
    path = env_path or (REPO_ROOT / ".env")
    result: dict[str, str] = {}
    if not path.is_file():
        return result
    try:
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key:
                result[key] = val
    except OSError:
        return {}
    return result


def parse_colab_sessions(raw_output: str) -> list[str]:
    """Extract session names from `colab sessions` table/text output."""
    sessions: list[str] = []
    if not raw_output:
        return sessions
    skip_tokens = {"name", "session", "sessions", "status", "gpu", "runtime", "no", "active", "id", "created", "state"}
    for line in raw_output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("-") or stripped.startswith("="):
            continue
        low = stripped.lower()
        if "no active" in low or "no session" in low:
            continue
        # Remove box drawing pipes if present
        cleaned = stripped.strip("|").strip()
        if not cleaned:
            continue
        first = re.split(r"[\s|]+", cleaned)[0].strip()
        if not first or first.lower() in skip_tokens:
            continue
        if re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$", first) and first not in sessions:
            sessions.append(first)
    return sessions


def _count_files(directory: Path, exts: set[str] | None = None, dirs_only: bool = False) -> int:
    if not directory.is_dir():
        return 0
    count = 0
    for entry in directory.iterdir():
        if entry.name.startswith("."):
            continue
        if dirs_only:
            if entry.is_dir():
                count += 1
        elif entry.is_file():
            if exts is None or entry.suffix.lower() in exts:
                count += 1
    return count


def detect_environment(repo_root: Path = REPO_ROOT) -> dict:
    """Inspect local CLI, active Colab sessions, .env token flags, and workspace counts."""
    colab_bin = shutil.which("colab")
    sessions: list[str] = []
    if colab_bin:
        try:
            proc = subprocess.run(
                [colab_bin, "sessions"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                env={**os.environ, "PYTHONUTF8": "1"},
            )
            if proc.returncode == 0:
                sessions = parse_colab_sessions(proc.stdout or "")
        except Exception:
            sessions = []

    dotenv = load_dotenv(repo_root / ".env")
    hf_set = bool((os.environ.get("HF_TOKEN") or dotenv.get("HF_TOKEN") or "").strip())
    civ_set = bool((os.environ.get("CIVITAI_TOKEN") or dotenv.get("CIVITAI_TOKEN") or "").strip())

    return {
        "colab_found": bool(colab_bin),
        "sessions": sessions,
        "has_hf_token": hf_set,
        "has_civitai_token": civ_set,
        "manga_projects": _count_files(repo_root / "manga_projects", dirs_only=True),
        "assets_images": _count_files(repo_root / "assets", exts=IMAGE_EXTS),
        "train_images": _count_files(repo_root / "train_data", exts=IMAGE_EXTS),
    }


def mask_command(cmd: list[str]) -> list[str]:
    """Return a copy of cmd with secret token values masked for safe terminal display."""
    masked: list[str] = []
    secret_prefixes = ("HF_TOKEN=", "CIVITAI_TOKEN=")
    for arg in cmd:
        replaced = arg
        for pref in secret_prefixes:
            if arg.startswith(pref):
                val = arg[len(pref) :]
                replaced = f"{pref}***" if val else f"{pref}YOUR_{pref[:-1]}"
                break
        masked.append(replaced)
    return masked


def format_cmd_for_display(cmd: list[str]) -> str:
    """Format a masked command cleanly for Windows CMD / POSIX copy-paste."""
    safe = mask_command(cmd)
    parts: list[str] = []
    for tok in safe:
        if os.name == "nt":
            if any(ch in tok for ch in (" ", ";", "&", "|", "^")):
                parts.append(f'"{tok}"')
            else:
                parts.append(tok)
        else:
            parts.append(shlex.quote(tok))
    return " ".join(parts)


def build_download_commands(
    pack_choice: str,
    session: str = "model-dl",
    hf_token: str = "",
    civitai_token: str = "",
    already_running: bool = False,
) -> list[tuple[str, list[str]]]:
    """Build ordered (label, argv) steps for first-time model download into Google Drive."""
    steps: list[tuple[str, list[str]]] = []
    if not already_running:
        steps.append(("colab new (CPU)", ["colab", "new", "-s", session]))
    steps.append(("colab drivemount", ["colab", "drivemount", "-s", session]))

    def _hf_env() -> list[str]:
        return ["--env", f"HF_TOKEN={hf_token}"] if hf_token else []

    if pack_choice in ("2", "4", "5"):
        cmd = ["colab", "exec", "-s", session, "--timeout", "0", *_hf_env(), "-f", "colab/download_qwen21.py"]
        steps.append(("download Qwen-Image-2.1", cmd))

    if pack_choice in ("1", "5"):
        cmd = [
            "colab",
            "exec",
            "-s",
            session,
            "--timeout",
            "0",
            "--env",
            "DL_MINIMAX_H3=0",
            "--env",
            "DL_WAN22_14B_I2V=0",
            *_hf_env(),
            "--env",
            f"CIVITAI_TOKEN={civitai_token or ''}",
            "--env",
            f"CIVITAI_SPEC={MANGA_DOWNLOAD_SPEC}",
            "-f",
            "colab/download_video_models.py",
        ]
        steps.append(("download Manga Pack (Illustrious + LoRAs)", cmd))

    if pack_choice in ("3", "4", "5"):
        cmd = ["colab", "exec", "-s", session, "--timeout", "0", *_hf_env(), "-f", "colab/download_video_models.py"]
        steps.append(("download Video Pack (Wan 2.2 + MiniMax H3)", cmd))

    steps.append(("colab stop (save CU)", ["colab", "stop", "-s", session]))
    return steps


def build_boot_commands(
    session: str = "vid-gpu",
    gpu: str = "L4",
    preload: str = "manga",
    already_running: bool = False,
    hf_token: str = "",
) -> list[tuple[str, list[str]]]:
    """Build ordered (label, argv) steps to boot Colab GPU and launch no-UI ComfyUI."""
    steps: list[tuple[str, list[str]]] = []
    if not already_running:
        steps.append((f"colab new ({gpu})", ["colab", "new", "-s", session, "--gpu", gpu]))
    steps.append(("colab drivemount", ["colab", "drivemount", "-s", session]))
    srv_cmd = [
        "colab",
        "exec",
        "-s",
        session,
        "--timeout",
        "0",
        "--env",
        f"PRELOAD={preload}",
    ]
    if hf_token:
        srv_cmd.extend(["--env", f"HF_TOKEN={hf_token}"])
    srv_cmd.extend(["-f", "colab/server.py"])
    steps.append((f"start colab/server.py (PRELOAD={preload})", srv_cmd))
    return steps


def _prompt(label: str, default: str = "") -> str:
    raw = input(f"{label}: ").strip()
    return raw if raw else default


def _run_steps(steps: list[tuple[str, list[str]]], lang: str) -> bool:
    utf8_env = {**os.environ, "PYTHONUTF8": "1"}
    for label, cmd in steps:
        print()
        print(t(lang, "running_step", step=label))
        print(f"  $ {format_cmd_for_display(cmd)}")
        if len(cmd) >= 2 and cmd[0] == "colab" and cmd[1] == "drivemount":
            print(t(lang, "drivemount_hint"))
        try:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=utf8_env)
        except KeyboardInterrupt:
            print()
            return False
        except FileNotFoundError:
            print(t(lang, "colab_missing"))
            return False
        if proc.returncode != 0:
            print(t(lang, "step_failed", rc=proc.returncode))
            return False
    return True


def _print_commands_only(steps: list[tuple[str, list[str]]], lang: str) -> None:
    print()
    print(t(lang, "cmds_header"))
    for idx, (label, cmd) in enumerate(steps, 1):
        print(f"  # {idx}. {label}")
        print(f"  {format_cmd_for_display(cmd)}")


def _get_tokens() -> tuple[str, str]:
    dotenv = load_dotenv(REPO_ROOT / ".env")
    hf = (os.environ.get("HF_TOKEN") or dotenv.get("HF_TOKEN") or "").strip()
    civ = (os.environ.get("CIVITAI_TOKEN") or dotenv.get("CIVITAI_TOKEN") or "").strip()
    return hf, civ


def flow_download(lang: str, env: dict) -> None:
    print("\n" + "=" * 60)
    print(t(lang, "dl_title"))
    print("=" * 60)
    print(t(lang, "dl_guide"))
    print()
    print(t(lang, "dl_pick"))
    pick = _prompt(t(lang, "prompt_choice"))
    if pick not in ("1", "2", "3", "4", "5"):
        return

    hf_token, civitai_token = _get_tokens()
    force_print_only = False
    if pick in ("1", "5") and not civitai_token:
        print()
        entered = getpass.getpass(t(lang, "need_civitai") + " ").strip()
        if entered:
            civitai_token = entered
        else:
            force_print_only = True

    already = "model-dl" in env["sessions"]
    steps = build_download_commands(
        pick,
        session="model-dl",
        hf_token=hf_token,
        civitai_token=civitai_token,
        already_running=already,
    )

    if force_print_only:
        _print_commands_only(steps, lang)
        return

    print()
    print(t(lang, "exec_mode_pick"))
    mode = _prompt(t(lang, "prompt_choice"), "1")
    if mode == "2":
        _print_commands_only(steps, lang)
    elif mode == "1":
        if _run_steps(steps, lang):
            print("\n" + t(lang, "dl_done"))


def flow_boot(lang: str, env: dict) -> None:
    print("\n" + "=" * 60)
    print(t(lang, "boot_title"))
    print("=" * 60)
    print(t(lang, "boot_gpu_pick"))
    gpu_pick = _prompt(t(lang, "prompt_choice"), "1")
    gpu_map = {"1": "L4", "2": "A100", "3": "G4"}
    if gpu_pick not in gpu_map:
        return
    gpu = gpu_map[gpu_pick]

    print()
    print(t(lang, "boot_preload_pick"))
    pre_pick = _prompt(t(lang, "prompt_choice"), "1")
    pre_map = {
        "1": "manga",
        "2": "manga,qwen",
        "3": "qwen,wan22",
        "4": "qwen,wan22,minimax",
        "5": "none",
    }
    if pre_pick not in pre_map:
        return
    preload = pre_map[pre_pick]

    session = _prompt(t(lang, "boot_session_prompt", default="vid-gpu"), "vid-gpu")
    already = session in env["sessions"]
    if already:
        print(t(lang, "boot_already_active", session=session))

    hf_token, _ = _get_tokens()
    steps = build_boot_commands(
        session=session,
        gpu=gpu,
        preload=preload,
        already_running=already,
        hf_token=hf_token,
    )

    print()
    print(t(lang, "exec_mode_pick"))
    mode = _prompt(t(lang, "prompt_choice"), "1")
    if mode == "2":
        _print_commands_only(steps, lang)
    elif mode == "1":
        if _run_steps(steps, lang):
            print("\n" + t(lang, "boot_done"))


def flow_manga_studio(lang: str, env: dict) -> None:
    default_sess = env["sessions"][0] if env["sessions"] else "vid-gpu"
    session = _prompt(t(lang, "boot_session_prompt", default=default_sess), default_sess)
    if session not in env["sessions"]:
        print(t(lang, "manga_warn_offline", session=session))
    port = _prompt(t(lang, "manga_port_prompt"), "8788")
    print(t(lang, "manga_launch_hint"))
    cmd = [sys.executable, str(REPO_ROOT / "cli" / "manga_web.py"), "-s", session, "--port", port]
    try:
        subprocess.run(cmd, cwd=str(REPO_ROOT))
    except KeyboardInterrupt:
        print()


def flow_image(lang: str, env: dict) -> None:
    print("\n" + "=" * 60)
    print(t(lang, "img_title"))
    print("=" * 60)
    print(t(lang, "img_mode_pick"))
    mode = _prompt(t(lang, "prompt_choice"))
    if mode not in ("1", "2", "3"):
        return
    default_sess = env["sessions"][0] if env["sessions"] else "vid-gpu"
    session = _prompt(t(lang, "boot_session_prompt", default=default_sess), default_sess)
    cmd = [sys.executable, str(REPO_ROOT / "cli" / "image.py"), "-s", session]
    if mode == "1":
        img = _prompt(t(lang, "prompt_img_path"), "image.png")
        cmd.extend(["--image", img])
    elif mode == "3":
        cmd.extend(["--input-dir", "assets"])
    prompt = _prompt(t(lang, "prompt_text"))
    if not prompt:
        print(t(lang, "prompt_required"))
        return
    cmd.extend(["--prompt", prompt])
    _run_steps([("cli/image.py", cmd)], lang)


def flow_video(lang: str, env: dict) -> None:
    print("\n" + "=" * 60)
    print(t(lang, "vid_title"))
    print("=" * 60)
    print(t(lang, "vid_mode_pick"))
    mode = _prompt(t(lang, "prompt_choice"))
    if mode not in ("1", "2"):
        return
    default_sess = env["sessions"][0] if env["sessions"] else "vid-gpu"
    session = _prompt(t(lang, "boot_session_prompt", default=default_sess), default_sess)
    pipeline = "wan22" if mode == "1" else "minimax"
    img = _prompt(t(lang, "vid_img_opt"), "image.png" if mode == "1" else "")
    prompt = _prompt(t(lang, "prompt_text"))
    if not prompt:
        print(t(lang, "prompt_required"))
        return
    seconds = _prompt(t(lang, "vid_seconds"), "5")
    cmd = [
        sys.executable,
        str(REPO_ROOT / "cli" / "video.py"),
        "-s",
        session,
        "--mode",
        pipeline,
        "--seconds",
        seconds,
        "--prompt",
        prompt,
    ]
    if img:
        cmd.extend(["--image", img])
    _run_steps([("cli/video.py", cmd)], lang)


def flow_train_lora(lang: str, env: dict) -> None:
    print("\n" + "=" * 60)
    print(t(lang, "lora_title"))
    print("=" * 60)
    if env["train_images"] == 0:
        print(t(lang, "lora_empty_warn"))
        return
    print(t(lang, "lora_found", count=env["train_images"]))
    name = _prompt(t(lang, "lora_name_prompt"), "my_char_v1")
    trigger = _prompt(t(lang, "lora_trigger_prompt"), "ohwx woman")
    steps_n = _prompt(t(lang, "lora_steps_prompt"), "500")
    session = _prompt(t(lang, "boot_session_prompt", default="train-gpu"), "train-gpu")
    steps: list[tuple[str, list[str]]] = []
    if session not in env["sessions"]:
        steps.append(("colab new (L4)", ["colab", "new", "-s", session, "--gpu", "L4"]))
        steps.append(("colab drivemount", ["colab", "drivemount", "-s", session]))
    steps.append(
        (
            "cli/train_lora.py",
            [
                sys.executable,
                str(REPO_ROOT / "cli" / "train_lora.py"),
                "-s",
                session,
                "--data-dir",
                "train_data",
                "--name",
                name,
                "--trigger",
                trigger,
                "--steps",
                steps_n,
            ],
        )
    )
    print()
    print(t(lang, "exec_mode_pick"))
    mode = _prompt(t(lang, "prompt_choice"), "1")
    if mode == "2":
        _print_commands_only(steps, lang)
    elif mode == "1":
        _run_steps(steps, lang)


def flow_ui(lang: str, env: dict) -> None:
    print("\n" + "=" * 60)
    print(t(lang, "ui_title"))
    print("=" * 60)
    default_sess = env["sessions"][0] if env["sessions"] else "vid-gpu"
    session = _prompt(t(lang, "boot_session_prompt", default=default_sess), default_sess)
    port = _prompt(t(lang, "ui_port_prompt"), "8188")
    cmd = [sys.executable, str(REPO_ROOT / "cli" / "ui.py"), "-s", session, "--port", port]
    try:
        subprocess.run(cmd, cwd=str(REPO_ROOT))
    except KeyboardInterrupt:
        print()


def flow_sessions_and_stop(lang: str, env: dict) -> None:
    print("\n" + "=" * 60)
    print(t(lang, "ops_title"))
    print("=" * 60)
    print(t(lang, "ops_usage"))
    utf8_env = {**os.environ, "PYTHONUTF8": "1"}
    if shutil.which("colab"):
        subprocess.run(["colab", "sessions"], env=utf8_env)
        print()
        subprocess.run(["colab", "usage"], env=utf8_env)
    else:
        print(t(lang, "colab_missing"))
        return

    refreshed = detect_environment(REPO_ROOT)
    active = refreshed["sessions"]
    if not active:
        print("\n" + t(lang, "ops_no_active"))
        return
    print()
    for idx, sess in enumerate(active, 1):
        print(f"  {idx}. colab stop -s {sess}")
    pick = _prompt(t(lang, "ops_stop_pick"), "0")
    if pick.isdigit() and 1 <= int(pick) <= len(active):
        target = active[int(pick) - 1]
        if _run_steps([(f"stop {target}", ["colab", "stop", "-s", target])], lang):
            print(t(lang, "ops_stopped", session=target))


def flow_llm(lang: str, env: dict) -> None:
    print("\n" + "=" * 60)
    print(t(lang, "llm_title"))
    print("=" * 60)
    print(t(lang, "llm_mode_pick"))
    sub = _prompt(t(lang, "prompt_choice"), "2")
    if sub == "0":
        return

    default_sess = "llm-gpu" if "llm-gpu" in env["sessions"] else (env["sessions"][0] if env["sessions"] else "llm-gpu")
    if sub == "1":
        print()
        print(t(lang, "boot_gpu_pick"))
        gpu_pick = _prompt(t(lang, "prompt_choice"), "1")
        gpu_map = {"1": "L4", "2": "A100", "3": "G4"}
        if gpu_pick not in gpu_map:
            return
        session = _prompt(t(lang, "boot_session_prompt", default="llm-gpu"), "llm-gpu")
        already = session in env["sessions"]
        steps: list[tuple[str, list[str]]] = []
        if already:
            print("\n" + t(lang, "boot_already_active", session=session))
        else:
            steps.append((f"colab new ({gpu_map[gpu_pick]})", ["colab", "new", "-s", session, "--gpu", gpu_map[gpu_pick]]))
        steps.append(("colab drivemount", ["colab", "drivemount", "-s", session]))
        steps.append(("start llama-server", ["colab", "exec", "-s", session, "--timeout", "0", "-f", "colab/llm_server.py"]))
        print()
        print(t(lang, "exec_mode_pick"))
        mode = _prompt(t(lang, "prompt_choice"), "1")
        if mode == "2":
            _print_commands_only(steps, lang)
        elif mode == "1":
            if _run_steps(steps, lang):
                print("\n" + t(lang, "llm_boot_done"))
        return

    if sub in ("2", "3"):
        session = _prompt(t(lang, "boot_session_prompt", default=default_sess), default_sess)
        port = _prompt(t(lang, "llm_port_prompt"), "8080")
        cmd = [sys.executable, str(REPO_ROOT / "cli" / "llm.py"), "-s", session, "--port", port]
        if sub == "2":
            cmd.append("--api-only")
        try:
            subprocess.run(cmd, cwd=str(REPO_ROOT))
        except KeyboardInterrupt:
            print()


def render_dashboard(lang: str, env: dict) -> None:
    print("\n" + "=" * 64)
    print(f"  {t(lang, 'banner')}")
    print("=" * 64)
    cli_txt = t(lang, "colab_ok") if env["colab_found"] else t(lang, "colab_missing")
    sess_txt = ", ".join(env["sessions"]) if env["sessions"] else t(lang, "sessions_none")
    hf_mark = "OK" if env["has_hf_token"] else "--"
    civ_mark = "OK" if env["has_civitai_token"] else "--"
    print(f"  [{t(lang, 'status_title')}]")
    print(f"  • google-colab-cli : {cli_txt}")
    print(f"  • {t(lang, 'sessions_label')}: {sess_txt}")
    print(f"  • {t(lang, 'tokens_label')}: HF_TOKEN [{hf_mark}] | CIVITAI_TOKEN [{civ_mark}]")
    print(
        f"  • {t(lang, 'workspace_label')}: "
        f"manga_projects={env['manga_projects']} | assets={env['assets_images']} | train_data={env['train_images']}"
    )
    print("-" * 64)
    if not env["colab_found"]:
        print(f"  {t(lang, 'smart_tip_no_cli')}")
    elif env["sessions"]:
        print(f"  {t(lang, 'smart_tip_active', sessions=', '.join(env['sessions']))}")
    else:
        print(f"  {t(lang, 'smart_tip_idle')}")
    print("-" * 64)
    print(f"  {t(lang, 'menu_title')}:")
    for key in ("m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9", "m_lang", "m0"):
        print(f"    {t(lang, key)}")
    print("=" * 64)


def pick_initial_language(cli_lang: str | None) -> str:
    if cli_lang in ("zh", "en"):
        return cli_lang
    print("Select Language / 选择语言:")
    print("  1. 简体中文 (Default / 默认)")
    print("  2. English")
    ans = input("Choice / 选项 [1]: ").strip().lower()
    if ans in ("2", "en", "english"):
        return "en"
    return "zh"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Interactive bilingual (ZH/EN) smart start launcher for Comfy Colab CLI."
    )
    p.add_argument("--lang", choices=("zh", "en"), default=None, help="Start directly in zh or en")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        lang = pick_initial_language(args.lang)
        while True:
            env = detect_environment(REPO_ROOT)
            render_dashboard(lang, env)
            choice = _prompt(t(lang, "prompt_choice")).strip().lower()
            if choice == "0":
                print(t(lang, "bye"))
                return 0
            if choice in ("l", "lang"):
                lang = "en" if lang == "zh" else "zh"
                continue
            if choice == "1":
                flow_download(lang, env)
            elif choice == "2":
                flow_boot(lang, env)
            elif choice == "3":
                flow_manga_studio(lang, env)
            elif choice == "4":
                flow_image(lang, env)
            elif choice == "5":
                flow_video(lang, env)
            elif choice == "6":
                flow_train_lora(lang, env)
            elif choice == "7":
                flow_ui(lang, env)
            elif choice == "8":
                flow_sessions_and_stop(lang, env)
            elif choice == "9":
                flow_llm(lang, env)
            else:
                print(t(lang, "invalid_choice"))
                continue
            input("\n" + t(lang, "press_enter"))
    except (KeyboardInterrupt, EOFError):
        print()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
