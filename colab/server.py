"""Setup, preload local SSD model cache, and launch no-UI ComfyUI on Colab GPU."""

import inspect
import json
import os
import select
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

COMFY_DIR = "/content/ComfyUI"
AI_MODEL_DIR = "/content/drive/MyDrive/AI_Model"
LOCAL_MODEL_DIR = "/content/local_models"
STAGING_DIR = "/content/local_models/.staging"
COMFY_URL = "http://127.0.0.1:8188"
COMFY_LOG = "/content/comfyui.log"
PRELOAD_LOG = "/content/preload.log"
PRELOAD_PID_FILE = "/content/local_models/.preload.pid"

MODEL_SUBDIRS = (
    "checkpoints",
    "diffusion_models",
    "loras",
    "text_encoders",
    "vae",
    "controlnet",
    "embeddings",
    "model_patches",
)

PRELOAD_PACKS = {
    "qwen": [
        "diffusion_models/Qwen-Image/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors",
        "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        "loras/Qwen-Image/chatrlabs-omni-turbo-8step-fp32.safetensors",
        "loras/Qwen-Image/chatrlabs-omni-turbo-4step-fp32.safetensors",
    ],
    "wan22": [
        "diffusion_models/Wan2.2/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        "diffusion_models/Wan2.2/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "vae/wan_2.1_vae.safetensors",
        "loras/Wan2.2/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "loras/Wan2.2/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "loras/Wan2.2/NSFW-22-H-e8.safetensors",
        "loras/Wan2.2/NSFW-22-L-e8.safetensors",
    ],
    "minimax": [
        "diffusion_models/MiniMax-H3/minimax_h3_fl2va_pruned_w6a8.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "loras/MiniMax-H3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "loras/MiniMax-H3/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "loras/MiniMax-H3/M3_Unlocked_V3.2_B.safetensors",
    ],
    "manga": [
        "checkpoints/Illustrious/Manga-Vision-IL-V1.safetensors",
        "loras/Illustrious/Manga_Mode_Illustrious.safetensors",
        "loras/Illustrious/Monochrome_Comic_IL2.0.safetensors",
        "loras/SDXL/BandW-Manga.safetensors",
    ],
}

CHATR_Q = "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/resolve/main"
CHATR_L = "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/resolve/main"
COMFY_Q = "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main"
WAN22_HF = "https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files"
MINIMAX_HF = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main"

PRELOAD_HF_URLS = {
    "diffusion_models/Qwen-Image/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors": (
        f"{CHATR_Q}/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors"
    ),
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors": f"{COMFY_Q}/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "vae/qwen_image_2.1_vae_bf16.safetensors": f"{COMFY_Q}/vae/qwen_image_2.1_vae_bf16.safetensors",
    "loras/Qwen-Image/chatrlabs-omni-turbo-8step-fp32.safetensors": f"{CHATR_L}/chatrlabs-omni-turbo-8step-fp32.safetensors",
    "loras/Qwen-Image/chatrlabs-omni-turbo-4step-fp32.safetensors": f"{CHATR_Q}/chatrlabs-omni-turbo-4step-fp32.safetensors",
    "diffusion_models/Wan2.2/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors": (
        f"{WAN22_HF}/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
    ),
    "diffusion_models/Wan2.2/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors": (
        f"{WAN22_HF}/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
    ),
    "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors": f"{WAN22_HF}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "vae/wan_2.1_vae.safetensors": f"{WAN22_HF}/vae/wan_2.1_vae.safetensors",
    "loras/Wan2.2/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors": (
        f"{WAN22_HF}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
    ),
    "loras/Wan2.2/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors": (
        f"{WAN22_HF}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
    ),
    "diffusion_models/MiniMax-H3/minimax_h3_fl2va_pruned_w6a8.safetensors": (
        f"{MINIMAX_HF}/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors"
    ),
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": (
        f"{MINIMAX_HF}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    ),
    "vae/minimax_h3_video_vae_int8_convrot.safetensors": f"{MINIMAX_HF}/vae/minimax_h3_video_vae_int8_convrot.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors": f"{MINIMAX_HF}/vae/minimax_h3_audio_vae_fp32.safetensors",
    "loras/MiniMax-H3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors": (
        f"{MINIMAX_HF}/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    ),
    "loras/MiniMax-H3/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors": (
        f"{MINIMAX_HF}/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
    ),
    "loras/SDXL/BandW-Manga.safetensors": (
        "https://huggingface.co/alvdansen/BandW-Manga/resolve/main/BW-000014.safetensors"
    ),
}


def run_streaming(cmd, label="", cwd=None):
    """Run command while streaming output and 15s heartbeats to Jupyter stdout."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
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
        raise subprocess.CalledProcessError(rc, cmd)


def fetch_json(url, timeout=10):
    """Fetch and parse JSON from URL."""
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def write_extra_model_paths():
    """Register local NVMe SSD cache first (is_default: true), then Drive fallback."""
    for sub in MODEL_SUBDIRS:
        os.makedirs(os.path.join(LOCAL_MODEL_DIR, sub), exist_ok=True)
    os.makedirs(STAGING_DIR, exist_ok=True)

    yaml_text = f"""local_ssd:
  base_path: {LOCAL_MODEL_DIR}/
  is_default: true
  checkpoints: checkpoints/
  diffusion_models: diffusion_models/
  unet: diffusion_models/
  loras: loras/
  text_encoders: text_encoders/
  clip: text_encoders/
  vae: vae/
  controlnet: controlnet/
  embeddings: embeddings/
  model_patches: model_patches/

colab_drive:
  base_path: {AI_MODEL_DIR}/
  checkpoints: checkpoints/
  diffusion_models: diffusion_models/
  unet: diffusion_models/
  loras: loras/
  text_encoders: text_encoders/
  clip: text_encoders/
  vae: vae/
  controlnet: controlnet/
  embeddings: embeddings/
  model_patches: model_patches/
"""
    path = os.path.join(COMFY_DIR, "extra_model_paths.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(yaml_text)
    print(f"Wrote {path} (local_ssd priority -> colab_drive fallback)", flush=True)


def ensure_aria2():
    """Install aria2c if missing so HuggingFace CDN preloads run at ~400 MB/s."""
    if shutil.which("aria2c"):
        return True
    try:
        print("Installing aria2 for fast CDN preload...", flush=True)
        run_streaming(["apt-get", "update", "-qq"], "apt-get update")
        run_streaming(["apt-get", "install", "-y", "-qq", "aria2"], "apt-get install aria2")
        return bool(shutil.which("aria2c"))
    except Exception as exc:
        print(f"WARNING: aria2 install failed ({exc}); falling back to Drive copy.", flush=True)
        return False


def resolve_hf_url(url):
    """Resolve authenticated HuggingFace redirects into a clean CDN URL when HF_TOKEN is set."""
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if not (hf_token and (host == "huggingface.co" or host.endswith(".huggingface.co"))):
        return url, []

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = urllib.request.build_opener(_NoRedirect())
    current = url
    for _ in range(5):
        req = urllib.request.Request(
            current,
            headers={
                "Authorization": f"Bearer {hf_token}",
                "Range": "bytes=0-0",
                "User-Agent": "comfy-colab-preloader/1.0",
            },
        )
        try:
            with opener.open(req, timeout=30) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    raise RuntimeError("HuggingFace returned HTML instead of model weights")
                return current, [f"Authorization: Bearer {hf_token}"]
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                loc = exc.headers.get("Location")
                if not loc:
                    raise RuntimeError("HuggingFace redirect missing Location header") from None
                next_url = urllib.parse.urljoin(current, loc)
                nh = (urllib.parse.urlparse(next_url).hostname or "").lower()
                if nh == "huggingface.co" or nh.endswith(".huggingface.co"):
                    current = next_url
                    continue
                return next_url, []
            raise RuntimeError(f"HuggingFace HTTP {exc.code} while resolving preload URL") from None
    raise RuntimeError("Too many HuggingFace redirects")


def atomic_copy_to_local(
    rel_path,
    src_root=AI_MODEL_DIR,
    dst_root=LOCAL_MODEL_DIR,
    staging_dir=STAGING_DIR,
    min_headroom_gb=15,
    log_fn=print,
    hf_url=None,
):
    """Fetch model to local SSD (16-thread HF CDN via aria2c, or Drive copy fallback) atomically."""
    src = os.path.join(src_root, rel_path)
    dst = os.path.join(dst_root, rel_path)
    has_src = os.path.isfile(src)
    src_size = os.path.getsize(src) if has_src else 0

    if os.path.isfile(dst):
        dst_size = os.path.getsize(dst)
        if (has_src and dst_size == src_size) or (not has_src and dst_size > 100 * 1024 * 1024):
            log_fn(f"  [CACHE HIT] {rel_path} ({dst_size / 1024**3:.2f} GB)")
            return "cached"

    if not hf_url and not has_src:
        log_fn(f"  [SKIP missing] {rel_path}")
        return "missing"

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.makedirs(staging_dir, exist_ok=True)

    free_bytes = shutil.disk_usage(dst_root).free
    est_bytes = src_size if has_src else 15 * 1024**3
    need_bytes = est_bytes + min_headroom_gb * 1024**3
    if free_bytes < need_bytes:
        log_fn(
            f"  [SKIP low disk] {rel_path}: need {(need_bytes / 1024**3):.1f} GB "
            f"(incl. {min_headroom_gb} GB headroom), free {(free_bytes / 1024**3):.1f} GB"
        )
        return "low_disk"

    part_name = f"{os.path.basename(rel_path)}.{os.getpid()}.part"
    part = os.path.join(staging_dir, part_name)

    if hf_url and shutil.which("aria2c") and os.environ.get("PRELOAD_FROM_DRIVE") != "1":
        t0 = time.time()
        log_fn(f"  [HF CDN] {os.path.basename(rel_path)} -> local SSD ...")
        try:
            dl_url, extra_headers = resolve_hf_url(hf_url)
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
                "--summary-interval=5",
                "--console-log-level=notice",
            ]
            for hdr in extra_headers:
                aria_cmd.extend(["--header", hdr])
            aria_cmd.extend(["-d", staging_dir, "-o", part_name, dl_url])
            try:
                run_streaming(aria_cmd, label=f"aria2c {os.path.basename(rel_path)}")
            except subprocess.CalledProcessError as cpe:
                raise RuntimeError(f"aria2c exit code {cpe.returncode}") from None
            dl_size = os.path.getsize(part)
            if (has_src and dl_size == src_size) or (not has_src and dl_size > 100 * 1024 * 1024):
                os.replace(part, dst)
                dt = max(0.1, time.time() - t0)
                log_fn(
                    f"  [READY] {rel_path} ({dl_size / 1024**3:.2f} GB in {dt:.1f}s, "
                    f"{(dl_size / (1024 * 1024)) / dt:.0f} MB/s via HF)"
                )
                return "downloaded"
            raise IOError(f"Unexpected HF size for {rel_path}: {dl_size} (expected {src_size})")
        except Exception as exc:
            log_fn(f"  [HF WARN] {rel_path} ({exc}); falling back to Drive copy...")
            if os.path.exists(part):
                try:
                    os.remove(part)
                except OSError:
                    pass
            if not has_src:
                raise

    if not has_src:
        log_fn(f"  [SKIP missing] {rel_path}")
        return "missing"

    t0 = time.time()
    last_log = t0
    copied = 0
    chunk_size = 8 * 1024 * 1024
    try:
        with open(src, "rb") as fin, open(part, "wb") as fout:
            while True:
                buf = fin.read(chunk_size)
                if not buf:
                    break
                fout.write(buf)
                copied += len(buf)
                now = time.time()
                if now - last_log >= 5.0:
                    elapsed = max(0.1, now - t0)
                    mbps = (copied / (1024 * 1024)) / elapsed
                    log_fn(
                        f"  [DRIVE COPY] {os.path.basename(rel_path)}: "
                        f"{copied / 1024**3:.2f}/{src_size / 1024**3:.2f} GB ({mbps:.0f} MB/s)"
                    )
                    last_log = now
            fout.flush()
            os.fsync(fout.fileno())

        if copied != src_size:
            raise IOError(f"Short copy for {rel_path}: {copied} != {src_size}")

        os.replace(part, dst)
        dt = max(0.1, time.time() - t0)
        log_fn(
            f"  [READY] {rel_path} ({src_size / 1024**3:.2f} GB in {dt:.1f}s, "
            f"{(src_size / (1024 * 1024)) / dt:.0f} MB/s via Drive)"
        )
        return "copied"
    except Exception:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass
        raise


def is_bg_preloader_alive():
    """Return running PID if background preloader process is already active."""
    if not os.path.isfile(PRELOAD_PID_FILE):
        return None
    try:
        with open(PRELOAD_PID_FILE, "r", encoding="utf-8") as fh:
            pid = int(fh.read().strip())
        os.kill(pid, 0)
        cmdline_path = f"/proc/{pid}/cmdline"
        if os.path.isfile(cmdline_path):
            with open(cmdline_path, "rb") as cf:
                if b".bg_preload.py" not in cf.read():
                    return None
        return pid
    except Exception:
        return None


def spawn_background_preload(rel_paths):
    """Launch detached background worker to preload remaining model packs to local SSD."""
    if not rel_paths:
        return None
    existing_pid = is_bg_preloader_alive()
    if existing_pid:
        print(f"Background preloader already active (PID {existing_pid}).", flush=True)
        return existing_pid

    worker_path = os.path.join(LOCAL_MODEL_DIR, ".bg_preload.py")
    run_src = inspect.getsource(run_streaming)
    hf_src = inspect.getsource(resolve_hf_url)
    fn_src = inspect.getsource(atomic_copy_to_local)
    worker_code = f"""import os, select, shutil, subprocess, sys, time, urllib.error, urllib.parse, urllib.request

AI_MODEL_DIR = {AI_MODEL_DIR!r}
LOCAL_MODEL_DIR = {LOCAL_MODEL_DIR!r}
STAGING_DIR = {STAGING_DIR!r}
PID_FILE = {PRELOAD_PID_FILE!r}
PATHS = {rel_paths!r}
HF_URLS = {PRELOAD_HF_URLS!r}

def _log(msg):
    print(msg, flush=True)

{run_src}

{hf_src}

{fn_src}

def main():
    with open(PID_FILE, "w", encoding="utf-8") as pf:
        pf.write(str(os.getpid()))
    _log(f"Background preload started for {{len(PATHS)}} file(s)...")
    try:
        for idx, rp in enumerate(PATHS, 1):
            _log(f"[bg {{idx}}/{{len(PATHS)}}] {{rp}}")
            try:
                atomic_copy_to_local(
                    rp, AI_MODEL_DIR, LOCAL_MODEL_DIR, STAGING_DIR, 15, _log, HF_URLS.get(rp)
                )
            except Exception as exc:
                _log(f"  [BG WARN] {{rp}}: {{exc}}")
    finally:
        _log("Background preload finished.")
        try:
            os.remove(PID_FILE)
        except OSError:
            pass

if __name__ == "__main__":
    main()
"""
    with open(worker_path, "w", encoding="utf-8") as fh:
        fh.write(worker_code)

    log_f = open(PRELOAD_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, worker_path],
        cwd="/content",
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print(
        f"Started background preload (PID {proc.pid}) for {len(rel_paths)} file(s); "
        f"log -> {PRELOAD_LOG}",
        flush=True,
    )
    return proc.pid


def parse_preload_packs():
    """Parse PRELOAD env var into ordered pack names."""
    raw = os.environ.get("PRELOAD", "qwen,wan22").strip().lower()
    if raw in ("", "0", "none", "off", "false"):
        return []
    packs = []
    for token in raw.split(","):
        name = token.strip()
        if not name:
            continue
        if name not in PRELOAD_PACKS:
            print(f"WARNING: Unknown PRELOAD pack '{name}' (valid: {list(PRELOAD_PACKS)})", flush=True)
            continue
        if name not in packs:
            packs.append(name)
    return packs


def install_deps():
    """Install ComfyUI Python dependencies once per VM."""
    marker = os.path.join(COMFY_DIR, ".deps_ok")
    force_update = os.environ.get("UPDATE_COMFY") == "1"
    if os.path.isfile(marker) and not force_update:
        print("ComfyUI dependencies already installed (.deps_ok found).", flush=True)
        return

    req = os.path.join(COMFY_DIR, "requirements.txt")
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--system", "-q", "-r", req]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", req]
    print("Installing ComfyUI requirements...", flush=True)
    run_streaming(cmd, label="pip install")
    with open(marker, "w", encoding="utf-8") as fh:
        fh.write("ok\n")


def get_combo_choices(node_name):
    """Extract first COMBO list choices for a node's primary filename input."""
    try:
        info = fetch_json(f"{COMFY_URL}/object_info/{node_name}", timeout=10)
        req = info[node_name]["input"]["required"]
        for spec in req.values():
            if isinstance(spec, list) and spec and isinstance(spec[0], list):
                return spec[0]
            if isinstance(spec, list) and len(spec) >= 2 and isinstance(spec[1], dict) and "options" in spec[1]:
                return spec[1]["options"]
    except Exception:
        pass
    return []


def main():
    gpu = subprocess.getoutput("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    print(f"GPU: {gpu}", flush=True)

    if not os.path.isdir(AI_MODEL_DIR):
        print(
            f"ERROR: {AI_MODEL_DIR} not found. Run:\n"
            "  colab drivemount -s vid-gpu",
            file=sys.stderr,
        )
        sys.exit(1)

    force_update = os.environ.get("UPDATE_COMFY") == "1"
    if not os.path.isdir(os.path.join(COMFY_DIR, ".git")):
        print(f"Cloning ComfyUI into {COMFY_DIR}...", flush=True)
        run_streaming(
            ["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", COMFY_DIR],
            label="git clone",
        )
    elif force_update:
        print("Updating ComfyUI via git pull...", flush=True)
        run_streaming(["git", "pull", "--ff-only"], label="git pull", cwd=COMFY_DIR)
    else:
        print(f"ComfyUI already exists at {COMFY_DIR}.", flush=True)

    install_deps()
    write_extra_model_paths()
    os.makedirs(os.path.join(COMFY_DIR, "input"), exist_ok=True)
    os.makedirs(os.path.join(COMFY_DIR, "output"), exist_ok=True)

    already_up = False
    try:
        fetch_json(f"{COMFY_URL}/system_stats", timeout=3)
        already_up = True
        print("ComfyUI no-UI server is already running on :8188.", flush=True)
    except Exception:
        pass

    if not already_up:
        print("Starting ComfyUI no-UI server in background...", flush=True)
        log_f = open(COMFY_LOG, "w", encoding="utf-8")
        proc = subprocess.Popen(
            [
                sys.executable,
                "main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                "8188",
                "--disable-auto-launch",
                "--output-directory",
                os.path.join(COMFY_DIR, "output"),
                "--input-directory",
                os.path.join(COMFY_DIR, "input"),
            ],
            cwd=COMFY_DIR,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        deadline = time.time() + 180
        last_ping = 0.0
        while time.time() < deadline:
            if proc.poll() is not None:
                log_f.close()
                with open(COMFY_LOG, "r", encoding="utf-8", errors="replace") as fh:
                    tail = "".join(fh.readlines()[-60:])
                print(f"ERROR: ComfyUI exited early (code {proc.returncode}). Log tail:\n{tail}", file=sys.stderr)
                sys.exit(1)
            try:
                fetch_json(f"{COMFY_URL}/system_stats", timeout=3)
                print("ComfyUI API is READY at http://127.0.0.1:8188", flush=True)
                break
            except Exception:
                now = time.time()
                if now - last_ping >= 5.0:
                    print("  [waiting for ComfyUI server to boot...]", flush=True)
                    last_ping = now
                time.sleep(1.5)
        else:
            with open(COMFY_LOG, "r", encoding="utf-8", errors="replace") as fh:
                tail = "".join(fh.readlines()[-60:])
            print(f"ERROR: Timed out waiting for ComfyUI server. Log tail:\n{tail}", file=sys.stderr)
            sys.exit(1)

    packs = parse_preload_packs()
    sync_all = os.environ.get("PRELOAD_SYNC") == "1"
    sync_packs = packs if sync_all else packs[:1]
    bg_packs = [] if sync_all else packs[1:]

    seen = set()
    sync_paths = []
    for p in sync_packs:
        for rp in PRELOAD_PACKS[p]:
            if rp not in seen:
                seen.add(rp)
                sync_paths.append(rp)

    bg_paths = []
    for p in bg_packs:
        for rp in PRELOAD_PACKS[p]:
            if rp not in seen:
                seen.add(rp)
                bg_paths.append(rp)

    if sync_paths or bg_paths:
        if os.environ.get("PRELOAD_FROM_DRIVE") != "1":
            ensure_aria2()

    if sync_paths:
        print(f"\n=== Preloading {sync_packs} to fast local SSD ({LOCAL_MODEL_DIR}) ===", flush=True)
        for rp in sync_paths:
            atomic_copy_to_local(rp, hf_url=PRELOAD_HF_URLS.get(rp))
        print(f"READY NOW on local SSD: {sync_packs}", flush=True)

    if bg_paths:
        print(f"\n=== Scheduling background preload for {bg_packs} ===", flush=True)
        spawn_background_preload(bg_paths)

    ckpts = get_combo_choices("CheckpointLoaderSimple")
    unets = get_combo_choices("UNETLoader")
    loras = get_combo_choices("LoraLoaderModelOnly")
    wan_unets = [u for u in unets if "wan" in u.lower()]
    h3_unets = [u for u in unets if "minimax" in u.lower() or "h3" in u.lower()]
    qwen_unets = [u for u in unets if "qwen" in u.lower()]
    vid_loras = [l for l in loras if any(k in l.lower() for k in ("wan", "nsfw", "minimax", "h3", "chatrlabs"))]
    manga_loras = [l for l in loras if any(k in l.lower() for k in ("manga", "comic", "monochrome", "bandw"))]

    try:
        fetch_json(f"{COMFY_URL}/object_info/MiniMaxH3ImageToVideo", timeout=5)
        has_h3_node = True
    except Exception:
        has_h3_node = False
    try:
        fetch_json(f"{COMFY_URL}/object_info/TextEncodeQwenImage21", timeout=5)
        has_qwen21_node = True
    except Exception:
        has_qwen21_node = False

    print("\n=== Detected Models & Nodes ===", flush=True)
    print(f"MiniMax H3 node: {has_h3_node} | Qwen2.1 node: {has_qwen21_node}", flush=True)
    print(f"Checkpoints ({len(ckpts)}): {ckpts}", flush=True)
    print(f"Qwen UNETs ({len(qwen_unets)}): {qwen_unets}", flush=True)
    print(f"Wan UNETs ({len(wan_unets)}): {wan_unets}", flush=True)
    print(f"MiniMax UNETs ({len(h3_unets)}): {h3_unets}", flush=True)
    print(f"Video/Qwen LoRAs ({len(vid_loras)}): {vid_loras}", flush=True)
    print(f"Manga LoRAs ({len(manga_loras)}): {manga_loras}", flush=True)
    print("\nServer is ready! Run cli/image.py, cli/video.py, cli/manga.py, or cli/manga_web.py from your PC.", flush=True)


if __name__ == "__main__":
    main()
