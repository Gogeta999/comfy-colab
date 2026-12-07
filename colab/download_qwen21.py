"""Download Qwen-Image-2.1 Uncensored Omni + Text Encoder/VAE/Turbo LoRAs into Drive AI_Model."""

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


# ======================== Configuration ========================
# Options: "int8_convrot" (6.76 GB), "fp8" (6.63 GB), "bf16" (13.25 GB)
QWEN21_QUANT = os.environ.get("QWEN21_QUANT", "int8_convrot").strip() or "int8_convrot"
FLUSH_AND_UNMOUNT = _env_bool("FLUSH_AND_UNMOUNT", True)
# Optional HuggingFace token via env var (--env HF_TOKEN=hf_xxx) to avoid Colab IP rate limits
# or access gated repositories. Never hardcode tokens in this file.
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
# ===============================================================

DRIVE_ROOT = "/content/drive/MyDrive"
AI_MODEL_DIR = os.path.join(DRIVE_ROOT, "AI_Model")
TMP_DIR = "/content/dl_tmp"

CHATR_Q = "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/resolve/main"
CHATR_L = "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/resolve/main"
COMFY_Q = "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main"

DIFFUSION_VARIANTS = {
    "int8_convrot": (
        "diffusion_models/Qwen-Image/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors",
        f"{CHATR_Q}/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors",
        6400,
    ),
    "fp8": (
        "diffusion_models/Qwen-Image/qwen-image-2.1-step90000-FP8-comfy.safetensors",
        f"{CHATR_Q}/qwen-image-2.1-step90000-FP8-comfy.safetensors",
        6200,
    ),
    "bf16": (
        "diffusion_models/Qwen-Image/qwen-image-2.1-step90000-BF16.safetensors",
        f"{CHATR_Q}/qwen-image-2.1-step90000-BF16/diffusion_pytorch_model.safetensors",
        12500,
    ),
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Stop urllib from auto-following redirects so auth headers never leak cross-host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_hf_host(hostname):
    host = (hostname or "").lower()
    return host == "huggingface.co" or host.endswith(".huggingface.co")


def resolve_download_url(url, hf_token=""):
    """Resolve authenticated HuggingFace redirects into a clean CDN URL for aria2c.

    Passing Authorization headers directly to aria2c can cause 400 errors when
    redirected to presigned S3/Xet storage URLs, and risks exposing tokens in logs.
    """
    parsed = urllib.parse.urlparse(url)
    if not (hf_token and _is_hf_host(parsed.hostname)):
        return url, []

    opener = urllib.request.build_opener(_NoRedirectHandler())
    current = url
    for _ in range(5):
        req = urllib.request.Request(
            current,
            headers={
                "Authorization": f"Bearer {hf_token}",
                "Range": "bytes=0-0",
                "User-Agent": "comfy-colab-downloader/1.0",
            },
        )
        try:
            with opener.open(req, timeout=30) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    raise RuntimeError(
                        "HuggingFace returned an HTML page instead of model weights "
                        "(check HF_TOKEN or gated repo access)."
                    )
                return current, [f"Authorization: Bearer {hf_token}"]
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                loc = exc.headers.get("Location")
                if not loc:
                    raise RuntimeError(f"Redirect without Location header for {current}") from None
                next_url = urllib.parse.urljoin(current, loc)
                next_host = urllib.parse.urlparse(next_url).hostname
                if _is_hf_host(next_host):
                    current = next_url
                    continue
                return next_url, []
            if exc.code in (401, 403):
                raise RuntimeError(
                    f"HuggingFace authentication failed (HTTP {exc.code}). "
                    "Check HF_TOKEN or accept the model license on HuggingFace."
                ) from None
            raise RuntimeError(f"HuggingFace request failed (HTTP {exc.code}) for {current}") from None

    raise RuntimeError(f"Too many redirects while resolving {url}")


def build_tasks():
    """Return list of (rel_path, url, min_mb) download tasks."""
    if QWEN21_QUANT not in DIFFUSION_VARIANTS:
        raise ValueError(
            f"Invalid QWEN21_QUANT={QWEN21_QUANT!r}; expected one of {list(DIFFUSION_VARIANTS)}"
        )
    return [
        DIFFUSION_VARIANTS[QWEN21_QUANT],
        (
            "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            f"{COMFY_Q}/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            8200,
        ),
        (
            "vae/qwen_image_2.1_vae_bf16.safetensors",
            f"{COMFY_Q}/vae/qwen_image_2.1_vae_bf16.safetensors",
            550,
        ),
        (
            "loras/Qwen-Image/chatrlabs-omni-turbo-8step-fp32.safetensors",
            f"{CHATR_L}/chatrlabs-omni-turbo-8step-fp32.safetensors",
            550,
        ),
        (
            "loras/Qwen-Image/chatrlabs-omni-turbo-4step-fp32.safetensors",
            f"{CHATR_Q}/chatrlabs-omni-turbo-4step-fp32.safetensors",
            550,
        ),
    ]


def run_streaming(cmd, label=""):
    """Run subprocess while streaming output and 15s heartbeats to Jupyter stdout."""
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


def wait_for_content_space(min_free_gb=18, max_wait_sec=900):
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
            "  colab drivemount -s qwen-dl",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(AI_MODEL_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    ensure_tools()

    tasks = build_tasks()
    print(
        f"Total Qwen-Image-2.1 tasks scheduled: {len(tasks)} "
        f"(HF_TOKEN={'set' if HF_TOKEN else 'not set'})",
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
                print(f"[{idx}/{len(tasks)}] [SKIP] {rel_path} ({size_bytes / 1024**3:.2f} GB)", flush=True)
                skipped.append(rel_path)
                continue
            print(
                f"[{idx}/{len(tasks)}] Existing {rel_path} is too small "
                f"({size_bytes / 1024**2:.1f} MB < {min_mb} MB); re-downloading.",
                flush=True,
            )

        wait_for_content_space(min_free_gb=18, max_wait_sec=900)

        fname = os.path.basename(rel_path)
        tmp_path = os.path.join(TMP_DIR, fname)
        print(f"[{idx}/{len(tasks)}] Downloading {fname} -> {rel_path}", flush=True)
        dl_url, extra_headers = resolve_download_url(url, hf_token=HF_TOKEN)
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


if __name__ == "__main__":
    main()
