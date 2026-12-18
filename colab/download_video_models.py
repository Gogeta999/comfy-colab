"""Download MiniMax H3, Wan 2.2, and optional Civitai models/LoRAs into Drive AI_Model via Colab CLI."""

import os
import select
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def _env_bool(name, default):
    """Parse boolean environment variable override."""
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# ======================== Configuration Toggles ========================
# True = download; False = skip (all toggles can also be overridden via --env NAME=0/1)
DL_MINIMAX_H3 = _env_bool("DL_MINIMAX_H3", True)
# Options:
#   "w6a8"         (14.89 GB, default: fits <15GB DriveFS sync & L4 24GB VRAM best)
#   "int8_convrot" (19.53 GB, official template default for A100/G4)
#   "fp8_scaled"   (19.52 GB, fallback if int8_convrot isn't supported)
MINIMAX_H3_QUANT = os.environ.get("MINIMAX_H3_QUANT", "w6a8").strip() or "w6a8"

DL_WAN22_14B_I2V = _env_bool("DL_WAN22_14B_I2V", True)  # Wan 2.2 I2V 14B FP8 + 4-step LoRAs (~35.4 GB)
DL_WAN22_14B_T2V = _env_bool("DL_WAN22_14B_T2V", False) # Wan 2.2 T2V 14B FP8 + 4-step LoRAs (~28.9 GB extra)
DL_WAN22_5B = _env_bool("DL_WAN22_5B", False)           # Wan 2.2 TI2V 5B (~16.9 GB total, lightweight L4 option)
FLUSH_AND_UNMOUNT = _env_bool("FLUSH_AND_UNMOUNT", True)

# Optional auth tokens passed via Colab CLI --env (never hardcode tokens in this file!):
#   --env HF_TOKEN=hf_xxx          (optional; avoids HF rate limits / enables gated repos)
#   --env CIVITAI_TOKEN=xxx        (required when downloading any civitai.com URL / version ID)
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
CIVITAI_TOKEN = os.environ.get("CIVITAI_TOKEN", "").strip()

# Optional extra Civitai models/LoRAs to download into Drive AI_Model/:
# Either add tuples below as (rel_path, "https://civitai.com/api/download/models/<VERSION_ID>", min_mb),
# or pass them at runtime without editing this file via:
#   --env CIVITAI_TOKEN=xxx
#   --env "CIVITAI_SPEC=loras/Wan2.2/my_lora.safetensors=1234567;loras/MiniMax-H3/other.safetensors=7654321"
CIVITAI_TASKS = [
    # Example:
    # ("loras/Wan2.2/NSFW-22-H-e8.safetensors", "https://civitai.com/api/download/models/<VERSION_ID>", 50),
    # ("loras/Wan2.2/NSFW-22-L-e8.safetensors", "https://civitai.com/api/download/models/<VERSION_ID>", 50),
    # ("loras/MiniMax-H3/M3_Unlocked_V3.2_B.safetensors", "https://civitai.com/api/download/models/<VERSION_ID>", 50),
]
# =======================================================================

DRIVE_ROOT = "/content/drive/MyDrive"
AI_MODEL_DIR = os.path.join(DRIVE_ROOT, "AI_Model")
TMP_DIR = "/content/dl_tmp"

MINIMAX_BASE = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main"
WAN22_BASE = "https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files"

MINIMAX_DIFFUSION_VARIANTS = {
    "w6a8": (
        "diffusion_models/MiniMax-H3/minimax_h3_fl2va_pruned_w6a8.safetensors",
        f"{MINIMAX_BASE}/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors",
        14000,
    ),
    "int8_convrot": (
        "diffusion_models/MiniMax-H3/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        f"{MINIMAX_BASE}/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        18500,
    ),
    "fp8_scaled": (
        "diffusion_models/MiniMax-H3/minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
        f"{MINIMAX_BASE}/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
        18500,
    ),
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Stop urllib from auto-following redirects so auth headers never leak cross-host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_hf_host(hostname):
    host = (hostname or "").lower()
    return host == "huggingface.co" or host.endswith(".huggingface.co")


def _is_civitai_host(hostname):
    host = (hostname or "").lower()
    return host == "civitai.com" or host.endswith(".civitai.com")


def _validate_rel_path(rel_path):
    """Ensure relative path stays safely inside AI_Model/."""
    cleaned = rel_path.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ":" in cleaned:
        raise ValueError(f"Invalid relative destination path: {rel_path!r}")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Path traversal not allowed in destination path: {rel_path!r}")
    return "/".join(parts)


def parse_civitai_spec(raw_spec):
    """Parse CIVITAI_SPEC env var ('rel_path=version_id_or_url;...') into download tasks."""
    tasks = []
    if not raw_spec or not raw_spec.strip():
        return tasks
    for entry in raw_spec.split(";"):
        item = entry.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid CIVITAI_SPEC entry {item!r}; expected 'rel_path=version_id_or_url'"
            )
        raw_rel, raw_target = item.split("=", 1)
        rel_path = _validate_rel_path(raw_rel)
        target = raw_target.strip()
        if target.isdigit():
            url = f"https://civitai.com/api/download/models/{target}"
        elif target.startswith("https://") or target.startswith("http://"):
            url = target
        else:
            raise ValueError(
                f"Invalid CIVITAI_SPEC target {target!r} for {rel_path}; "
                "expected numeric Civitai modelVersionId or https:// URL"
            )
        tasks.append((rel_path, url, 1))
    return tasks


def resolve_download_url(url, hf_token="", civitai_token=""):
    """Resolve authenticated HF/Civitai redirects into a clean CDN URL for aria2c.

    Civitai and HuggingFace redirect to presigned R2/B2/S3/Xet CDN URLs.
    Passing Authorization headers directly to aria2c causes 400 Bad Request on
    cloud storage redirects and risks exposing tokens in process/error logs.
    """
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname

    if _is_civitai_host(host):
        if not civitai_token:
            raise RuntimeError(
                "Civitai download requires CIVITAI_TOKEN.\n"
                "Create an API key at https://civitai.com/user/account (API Keys) and run:\n"
                "  colab exec -s video-dl --timeout 0 --env CIVITAI_TOKEN=YOUR_TOKEN -f colab/download_video_models.py"
            )
        token = civitai_token
        provider = "Civitai"
        same_host_fn = _is_civitai_host
    elif _is_hf_host(host) and hf_token:
        token = hf_token
        provider = "HuggingFace"
        same_host_fn = _is_hf_host
    else:
        return url, []

    opener = urllib.request.build_opener(_NoRedirectHandler())
    current = url
    for _ in range(6):
        req = urllib.request.Request(
            current,
            headers={
                "Authorization": f"Bearer {token}",
                "Range": "bytes=0-0",
                "User-Agent": "comfy-colab-downloader/1.0",
            },
        )
        try:
            with opener.open(req, timeout=30) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    raise RuntimeError(
                        f"{provider} returned an HTML page instead of model weights "
                        f"(check {provider.upper()}_TOKEN or model access permissions)."
                    )
                return current, [f"Authorization: Bearer {token}"]
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                loc = exc.headers.get("Location")
                if not loc:
                    raise RuntimeError(f"Redirect without Location header from {provider}") from None
                next_url = urllib.parse.urljoin(current, loc)
                next_host = urllib.parse.urlparse(next_url).hostname
                if same_host_fn(next_host):
                    current = next_url
                    continue
                # Cross-host presigned CDN URL: strip Authorization header
                return next_url, []
            if exc.code in (401, 403):
                env_name = "CIVITAI_TOKEN" if provider == "Civitai" else "HF_TOKEN"
                raise RuntimeError(
                    f"{provider} authentication failed (HTTP {exc.code}). "
                    f"Check {env_name} or model access / license permissions."
                ) from None
            raise RuntimeError(f"{provider} request failed (HTTP {exc.code})") from None

    raise RuntimeError(f"Too many redirects while resolving {provider} URL")


def verify_not_html_file(path, fname):
    """Guard against accidentally saving a Civitai/HF HTML error or login page as a model."""
    with open(path, "rb") as fh:
        head = fh.read(512).lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        raise RuntimeError(
            f"Downloaded {fname} is an HTML page instead of model weights "
            "(check CIVITAI_TOKEN / HF_TOKEN or download URL)."
        )


def build_tasks():
    """Build deduplicated list of (rel_path, url, min_mb) download tasks."""
    raw_tasks = []

    if DL_MINIMAX_H3:
        if MINIMAX_H3_QUANT not in MINIMAX_DIFFUSION_VARIANTS:
            raise ValueError(
                f"Invalid MINIMAX_H3_QUANT={MINIMAX_H3_QUANT!r}; "
                f"expected one of {list(MINIMAX_DIFFUSION_VARIANTS)}"
            )
        raw_tasks.extend([
            MINIMAX_DIFFUSION_VARIANTS[MINIMAX_H3_QUANT],
            (
                "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                f"{MINIMAX_BASE}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                13800,
            ),
            (
                "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                f"{MINIMAX_BASE}/vae/minimax_h3_video_vae_int8_convrot.safetensors",
                2400,
            ),
            (
                "vae/minimax_h3_audio_vae_fp32.safetensors",
                f"{MINIMAX_BASE}/vae/minimax_h3_audio_vae_fp32.safetensors",
                500,
            ),
            (
                "loras/MiniMax-H3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
                f"{MINIMAX_BASE}/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
                1700,
            ),
            (
                "loras/MiniMax-H3/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                f"{MINIMAX_BASE}/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                1700,
            ),
        ])

    if DL_WAN22_5B:
        raw_tasks.extend([
            (
                "diffusion_models/Wan2.2/wan2.2_ti2v_5B_fp16.safetensors",
                f"{WAN22_BASE}/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
                8800,
            ),
            (
                "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                f"{WAN22_BASE}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                5900,
            ),
            (
                "vae/wan2.2_vae.safetensors",
                f"{WAN22_BASE}/vae/wan2.2_vae.safetensors",
                1200,
            ),
        ])

    if DL_WAN22_14B_I2V:
        raw_tasks.extend([
            (
                "diffusion_models/Wan2.2/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                f"{WAN22_BASE}/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                12500,
            ),
            (
                "diffusion_models/Wan2.2/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                f"{WAN22_BASE}/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                12500,
            ),
            (
                "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                f"{WAN22_BASE}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                5900,
            ),
            (
                "vae/wan_2.1_vae.safetensors",
                f"{WAN22_BASE}/vae/wan_2.1_vae.safetensors",
                200,
            ),
            (
                "loras/Wan2.2/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                f"{WAN22_BASE}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                1050,
            ),
            (
                "loras/Wan2.2/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                f"{WAN22_BASE}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                1050,
            ),
        ])

    if DL_WAN22_14B_T2V:
        raw_tasks.extend([
            (
                "diffusion_models/Wan2.2/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
                f"{WAN22_BASE}/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
                12500,
            ),
            (
                "diffusion_models/Wan2.2/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
                f"{WAN22_BASE}/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
                12500,
            ),
            (
                "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                f"{WAN22_BASE}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                5900,
            ),
            (
                "vae/wan_2.1_vae.safetensors",
                f"{WAN22_BASE}/vae/wan_2.1_vae.safetensors",
                200,
            ),
            (
                "loras/Wan2.2/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
                f"{WAN22_BASE}/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
                1050,
            ),
            (
                "loras/Wan2.2/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
                f"{WAN22_BASE}/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
                1050,
            ),
        ])

    for rel_path, url, min_mb in CIVITAI_TASKS:
        raw_tasks.append((_validate_rel_path(rel_path), url, min_mb))

    raw_tasks.extend(parse_civitai_spec(os.environ.get("CIVITAI_SPEC", "")))

    seen = set()
    deduped = []
    for task in raw_tasks:
        if task[0] not in seen:
            seen.add(task[0])
            deduped.append(task)
    return deduped


def run_streaming(cmd, label=""):
    """Run subprocess while streaming progress and 15s heartbeats to Jupyter stdout."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )
    start = time.time()
    last_emit = start
    buf = b""

    def emit(line_bytes, force=False):
        nonlocal last_emit
        text = line_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            return
        now = time.time()
        if force or (now - last_emit >= 5.0):
            print(f"  {text}", flush=True)
            last_emit = now

    try:
        fd = proc.stdout.fileno()
        if hasattr(os, "set_blocking"):
            os.set_blocking(fd, False)

        while True:
            if os.name == "posix":
                ready, _, _ = select.select([fd], [], [], 1.0)
                chunk = os.read(fd, 4096) if ready else b""
            else:
                chunk = proc.stdout.read(4096) or b""

            if chunk:
                buf += chunk
                while b"\n" in buf or b"\r" in buf:
                    nl = buf.find(b"\n")
                    cr = buf.find(b"\r")
                    if cr != -1 and (nl == -1 or cr < nl):
                        is_crlf = cr + 1 < len(buf) and buf[cr + 1 : cr + 2] == b"\n"
                        line = buf[:cr]
                        buf = buf[cr + (2 if is_crlf else 1) :]
                        emit(line, force=is_crlf)
                    else:
                        line = buf[:nl]
                        buf = buf[nl + 1 :]
                        emit(line, force=True)
            elif proc.poll() is not None:
                # Drain any remaining buffered bytes after process exit
                while True:
                    tail = os.read(fd, 4096) if os.name == "posix" else (proc.stdout.read(4096) or b"")
                    if not tail:
                        break
                    buf += tail
                break
            else:
                now = time.time()
                if now - last_emit >= 15.0:
                    tag = f" {label}" if label else ""
                    print(f"  [still running{tag}... {int(now - start)}s]", flush=True)
                    last_emit = now
                if os.name != "posix":
                    time.sleep(0.5)

        if buf.strip():
            emit(buf, force=True)
    finally:
        proc.stdout.close()

    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit code {rc}): {label or cmd[0]}")


def ensure_tools():
    """Ensure aria2c and rsync are available."""
    missing = [pkg for cmd, pkg in [("aria2c", "aria2"), ("rsync", "rsync")] if not shutil.which(cmd)]
    if missing:
        print(f"Installing missing tools: {', '.join(missing)}...", flush=True)
        run_streaming(["apt-get", "update", "-qq"], "apt-get update")
        run_streaming(["apt-get", "install", "-y", "-qq", *missing], "apt-get install")


def wait_for_content_space(min_free_gb=22, max_wait_sec=900):
    """Wait for DriveFS writeback cache to drain if /content free space is low."""
    min_free_bytes = min_free_gb * 1024**3
    deadline = time.time() + max_wait_sec
    while True:
        free_bytes = shutil.disk_usage("/content").free
        if free_bytes >= min_free_bytes:
            return
        if time.time() >= deadline:
            raise RuntimeError(
                f"/content free space stayed below {min_free_gb} GB "
                f"({free_bytes / 1024**3:.2f} GB free) after {max_wait_sec}s"
            )
        print(
            f"[WAIT] /content free space is {free_bytes / 1024**3:.2f} GB "
            f"(< {min_free_gb} GB); waiting 10s for DriveFS upload flush...",
            flush=True,
        )
        os.sync()
        time.sleep(10)


def main():
    if not os.path.isdir(DRIVE_ROOT):
        print(
            f"ERROR: {DRIVE_ROOT} not found. Please mount Google Drive first:\n"
            "  colab drivemount -s video-dl",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(AI_MODEL_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    ensure_tools()

    tasks = build_tasks()
    if not tasks:
        print("No download toggles or CIVITAI_SPEC entries enabled. Nothing to do.")
        return

    # Fail fast before starting long downloads if any pending Civitai task lacks CIVITAI_TOKEN
    pending_civitai = [
        rel_path
        for rel_path, url, min_mb in tasks
        if _is_civitai_host(urllib.parse.urlparse(url).hostname)
        and not (
            os.path.isfile(os.path.join(AI_MODEL_DIR, rel_path))
            and os.path.getsize(os.path.join(AI_MODEL_DIR, rel_path)) >= min_mb * 1024 * 1024
        )
    ]
    if pending_civitai and not CIVITAI_TOKEN:
        print(
            "ERROR: Pending Civitai download(s) require CIVITAI_TOKEN:\n"
            + "\n".join(f"  - {p}" for p in pending_civitai)
            + "\nGet an API key at https://civitai.com/user/account (API Keys) and re-run with:\n"
            "  colab exec -s video-dl --timeout 0 --env CIVITAI_TOKEN=YOUR_TOKEN -f colab/download_video_models.py",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"Total tasks scheduled: {len(tasks)} "
        f"(HF_TOKEN={'set' if HF_TOKEN else 'not set'}, "
        f"CIVITAI_TOKEN={'set' if CIVITAI_TOKEN else 'not set'})",
        flush=True,
    )
    downloaded = []
    skipped = []

    for idx, (rel_path, url, min_mb) in enumerate(tasks, 1):
        dest_path = os.path.join(AI_MODEL_DIR, rel_path)
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        min_bytes = min_mb * 1024 * 1024

        if os.path.isfile(dest_path):
            size_bytes = os.path.getsize(dest_path)
            if size_bytes >= min_bytes:
                print(f"[{idx}/{len(tasks)}] [SKIP] {rel_path} ({size_bytes / 1024**3:.2f} GB)")
                skipped.append(rel_path)
                continue
            print(
                f"[{idx}/{len(tasks)}] Existing {rel_path} is too small "
                f"({size_bytes / 1024**2:.1f} MB < {min_mb} MB); re-downloading."
            )

        wait_for_content_space(min_free_gb=22, max_wait_sec=900)

        fname = os.path.basename(rel_path)
        tmp_path = os.path.join(TMP_DIR, fname)
        print(f"[{idx}/{len(tasks)}] Downloading {fname} -> {rel_path}", flush=True)
        dl_url, extra_headers = resolve_download_url(
            url, hf_token=HF_TOKEN, civitai_token=CIVITAI_TOKEN
        )
        aria_cmd = [
            "aria2c",
            "-c",
            "-x",
            "16",
            "-s",
            "16",
            "-k",
            "1M",
            "--file-allocation=none",
            "--summary-interval=10",
            "--console-log-level=notice",
        ]
        for hdr in extra_headers:
            aria_cmd.extend(["--header", hdr])
        aria_cmd.extend(["-d", TMP_DIR, "-o", fname, dl_url])

        try:
            run_streaming(aria_cmd, label=f"aria2c {fname}")
        except RuntimeError as exc:
            if not HF_TOKEN and _is_hf_host(urllib.parse.urlparse(url).hostname):
                raise RuntimeError(
                    f"{exc}\nHint: if HuggingFace rate-limited this Colab IP or the repo is gated, "
                    "pass --env HF_TOKEN=hf_xxx."
                ) from None
            raise

        dl_size = os.path.getsize(tmp_path)
        verify_not_html_file(tmp_path, fname)
        if dl_size < min_bytes:
            raise RuntimeError(
                f"Downloaded {fname} is {dl_size / 1024**2:.1f} MB (< {min_mb} MB expected)"
            )

        print(f"[{idx}/{len(tasks)}] Syncing {fname} ({dl_size / 1024**3:.2f} GB) to Drive...", flush=True)
        run_streaming(["rsync", "-ah", "--info=progress2", tmp_path, dest_path], label=f"rsync {fname}")
        os.remove(tmp_path)
        os.sync()
        downloaded.append((rel_path, dl_size))

    print("\n=== Download Summary ===", flush=True)
    print(f"Downloaded: {len(downloaded)}, Skipped: {len(skipped)}", flush=True)
    for rel_path, dl_size in downloaded:
        print(f"  + {rel_path} ({dl_size / 1024**3:.2f} GB)", flush=True)

    os.sync()
    if FLUSH_AND_UNMOUNT:
        print("Flushing Google Drive cache (drive.flush_and_unmount)...", flush=True)
        try:
            from google.colab import drive

            drive.flush_and_unmount()
            print("Google Drive flushed and unmounted cleanly.", flush=True)
        except Exception as exc:
            print(f"Note: flush_and_unmount skipped or raised ({exc}); os.sync() already ran.", flush=True)
    else:
        print("FLUSH_AND_UNMOUNT=False: skipped drive.flush_and_unmount() (os.sync completed).", flush=True)


if __name__ == "__main__":
    main()
