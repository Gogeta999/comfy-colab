"""Setup prebuilt CUDA llama-server, cache GGUF on local SSD, and serve OpenAI API on Colab GPU."""

import json
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

DRIVE_ROOT = "/content/drive/MyDrive"
AI_MODEL_DIR = os.path.join(DRIVE_ROOT, "AI_Model")
DEFAULT_MODEL_REL = "llm/Qwen4-35B-A3B-Uncensored-v6"
LOCAL_MODEL_DIR = "/content/llm_models"
LLAMA_BIN_ROOT = "/content/llama_bin"
LLAMA_LOG = "/content/llama_server.log"
LLAMA_PID_FILE = "/content/llama_server.pid"

DEFAULT_LLAMA_TAG = "b13465"
DEFAULT_CUDA_VER = "12.8"
DEFAULT_PORT = 8080

SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def _env_bool(name, default):
    """Parse boolean environment variable override."""
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name, default):
    """Parse integer environment variable override."""
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    return int(val.strip())


def run_streaming(cmd, label="", cwd=None):
    """Run command while streaming progress and 15s heartbeats to Jupyter stdout."""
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
        raise RuntimeError(f"Command failed (exit code {rc}): {label or cmd[0]}")


def query_gpu_info():
    """Return dict with name, total_mb, used_mb, free_mb from nvidia-smi (or None)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
    except Exception:
        return None
    if not out:
        return None
    first = out.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 4:
        return None
    try:
        return {
            "name": parts[0],
            "total_mb": int(float(parts[1])),
            "used_mb": int(float(parts[2])),
            "free_mb": int(float(parts[3])),
        }
    except ValueError:
        return None


def resolve_model_dir(raw_dir=""):
    """Resolve LLM model directory from env override or default AI_Model/llm path."""
    val = (raw_dir or "").strip()
    if not val:
        return os.path.join(AI_MODEL_DIR, DEFAULT_MODEL_REL)
    if os.path.isabs(val):
        return val
    return os.path.join(AI_MODEL_DIR, val.replace("\\", "/"))


def discover_model_assets(model_dir, model_file="", lora_file="auto", mmproj_file="auto"):
    """Discover primary GGUF, sibling shards, optional Repair LoRA, and mmproj in model_dir."""
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    all_ggufs = sorted(
        f for f in os.listdir(model_dir) if f.lower().endswith(".gguf") and os.path.isfile(os.path.join(model_dir, f))
    )
    if not all_ggufs:
        raise FileNotFoundError(f"No .gguf files found in {model_dir}")

    # 1. Pick primary GGUF model (shard 00001 or standalone)
    if model_file and model_file.strip():
        chosen = os.path.basename(model_file.strip())
        if chosen not in all_ggufs:
            raise FileNotFoundError(f"Configured LLM_MODEL_FILE '{chosen}' not found in {model_dir}")
        primary = chosen
    else:
        candidates = []
        for name in all_ggufs:
            low = name.lower()
            if low.startswith("mmproj") or "lora" in low:
                continue
            m = SHARD_RE.match(name)
            if m and int(m.group("idx")) != 1:
                continue
            candidates.append(name)
        if not candidates:
            raise FileNotFoundError(
                f"No primary model GGUF (non-mmproj, non-LoRA, shard 1) found in {model_dir}. "
                f"Files present: {all_ggufs}"
            )
        # Prefer shard-1 files if multiple exist, else largest file
        shard1 = [c for c in candidates if SHARD_RE.match(c)]
        pool = shard1 if shard1 else candidates
        primary = max(pool, key=lambda n: os.path.getsize(os.path.join(model_dir, n)))

    # 2. Collect all sibling shards for primary model
    m_primary = SHARD_RE.match(primary)
    if m_primary:
        stem = m_primary.group("stem")
        total = int(m_primary.group("total"))
        shards = []
        for idx in range(1, total + 1):
            expected = f"{stem}-{idx:05d}-of-{total:05d}.gguf"
            if expected not in all_ggufs:
                raise FileNotFoundError(
                    f"Missing GGUF shard '{expected}' in {model_dir} (expected {total} shards for {primary})"
                )
            shards.append(expected)
    else:
        shards = [primary]

    # 3. Pick optional Repair LoRA (auto prefers *repair*lora*, ignores non-repair BF16 lora)
    lora_opt = (lora_file or "auto").strip()
    resolved_lora = None
    if lora_opt.lower() in ("none", "0", "false", "off"):
        resolved_lora = None
    elif lora_opt.lower() == "auto":
        repair_loras = [f for f in all_ggufs if "repair" in f.lower() and "lora" in f.lower()]
        if repair_loras:
            resolved_lora = repair_loras[0]
    else:
        chosen_lora = os.path.basename(lora_opt)
        if chosen_lora not in all_ggufs:
            raise FileNotFoundError(f"Configured LLM_LORA_FILE '{chosen_lora}' not found in {model_dir}")
        resolved_lora = chosen_lora

    # 4. Pick optional multimodal projector (mmproj)
    mmproj_opt = (mmproj_file or "auto").strip()
    resolved_mmproj = None
    if mmproj_opt.lower() in ("none", "0", "false", "off"):
        resolved_mmproj = None
    elif mmproj_opt.lower() == "auto":
        mmprojs = [f for f in all_ggufs if f.lower().startswith("mmproj")]
        if mmprojs:
            bf16 = [f for f in mmprojs if "bf16" in f.lower()]
            f16 = [f for f in mmprojs if "f16" in f.lower() and "bf16" not in f.lower()]
            resolved_mmproj = bf16[0] if bf16 else (f16[0] if f16 else mmprojs[0])
    else:
        chosen_mm = os.path.basename(mmproj_opt)
        if chosen_mm not in all_ggufs:
            raise FileNotFoundError(f"Configured LLM_MMPROJ_FILE '{chosen_mm}' not found in {model_dir}")
        resolved_mmproj = chosen_mm

    return {
        "primary": primary,
        "shards": shards,
        "lora": resolved_lora,
        "mmproj": resolved_mmproj,
        "is_split": len(shards) > 1,
    }


def resolve_llama_release_urls(tag=DEFAULT_LLAMA_TAG, cuda_ver=DEFAULT_CUDA_VER):
    """Return (bin_url, cudart_url) for official ggml-org/llama.cpp Ubuntu CUDA builds."""
    clean_tag = (tag or DEFAULT_LLAMA_TAG).strip()
    clean_cuda = (cuda_ver or DEFAULT_CUDA_VER).strip()
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{clean_tag}"
    bin_name = f"llama-{clean_tag}-bin-ubuntu-cuda-{clean_cuda}-x64.tar.gz"
    cudart_name = f"cudart-llama-{clean_tag}-bin-ubuntu-cuda-{clean_cuda}-x64.tar.gz"
    return f"{base}/{bin_name}", f"{base}/{cudart_name}"


def download_file(url, dest_path, label=""):
    """Download file with curl/wget or urllib streaming."""
    tmp_path = f"{dest_path}.part"
    if shutil.which("curl"):
        run_streaming(
            ["curl", "-fL", "--retry", "3", "--connect-timeout", "20", "-o", tmp_path, url],
            label=label or os.path.basename(dest_path),
        )
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "comfy-colab-llm/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    os.replace(tmp_path, dest_path)


def locate_llama_binary(root_dir):
    """Locate llama-server executable and shared library directories inside root_dir."""
    server_bin = None
    lib_dirs = []
    seen_dirs = set()
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            if fn == "llama-server" and os.path.isfile(full):
                server_bin = full
            if ".so" in fn and os.path.isfile(full) and dirpath not in seen_dirs:
                seen_dirs.add(dirpath)
                lib_dirs.append(dirpath)
    return server_bin, lib_dirs


def ensure_llama_server(tag=DEFAULT_LLAMA_TAG, cuda_ver=DEFAULT_CUDA_VER, bin_root=LLAMA_BIN_ROOT):
    """Ensure prebuilt CUDA llama-server + cudart libraries are installed locally."""
    install_dir = os.path.join(bin_root, f"{tag}-cuda-{cuda_ver}")
    marker = os.path.join(install_dir, ".ready")

    if os.path.isfile(marker):
        server_bin, lib_dirs = locate_llama_binary(install_dir)
        if server_bin:
            print(f"Prebuilt llama-server already installed at {server_bin}.", flush=True)
            return server_bin, lib_dirs

    os.makedirs(install_dir, exist_ok=True)
    bin_url, cudart_url = resolve_llama_release_urls(tag=tag, cuda_ver=cuda_ver)

    for label, url in [("llama-server CUDA bundle", bin_url), ("CUDA runtime libs", cudart_url)]:
        archive_path = os.path.join(install_dir, os.path.basename(url))
        print(f"Downloading {label}: {os.path.basename(url)} ...", flush=True)
        download_file(url, archive_path, label=label)
        print(f"Extracting {os.path.basename(url)} ...", flush=True)
        if shutil.which("tar"):
            run_streaming(["tar", "-xzf", archive_path, "-C", install_dir], label=f"tar {os.path.basename(url)}")
        else:
            with tarfile.open(archive_path, "r:gz") as tf:
                tf.extractall(path=install_dir)
        try:
            os.remove(archive_path)
        except OSError:
            pass

    server_bin, lib_dirs = locate_llama_binary(install_dir)
    if not server_bin:
        raise RuntimeError(f"llama-server executable not found after extracting into {install_dir}")
    os.chmod(server_bin, 0o755)
    with open(marker, "w", encoding="utf-8") as fh:
        fh.write(f"{tag}\n")
    print(f"Installed llama-server at {server_bin} ({len(lib_dirs)} lib dir(s)).", flush=True)
    return server_bin, lib_dirs


def copy_assets_to_ssd(src_dir, dst_dir, filenames):
    """Copy GGUF files from Google Drive to fast /content SSD with size-based skip."""
    os.makedirs(dst_dir, exist_ok=True)
    needed_bytes = 0
    for fn in filenames:
        src = os.path.join(src_dir, fn)
        dst = os.path.join(dst_dir, fn)
        src_size = os.path.getsize(src)
        if not (os.path.isfile(dst) and os.path.getsize(dst) == src_size):
            needed_bytes += src_size

    if needed_bytes > 0:
        free_bytes = shutil.disk_usage(dst_dir).free
        if free_bytes < needed_bytes + 2 * 1024**3:
            print(
                f"WARNING: Local SSD free space ({free_bytes / 1024**3:.1f} GB) is tight for "
                f"{needed_bytes / 1024**3:.1f} GB of model files.",
                flush=True,
            )

    has_rsync = bool(shutil.which("rsync"))
    for idx, fn in enumerate(filenames, 1):
        src = os.path.join(src_dir, fn)
        dst = os.path.join(dst_dir, fn)
        src_size = os.path.getsize(src)
        if os.path.isfile(dst) and os.path.getsize(dst) == src_size:
            print(f"[{idx}/{len(filenames)}] [SKIP] {fn} ({src_size / 1024**3:.2f} GB already on SSD)", flush=True)
            continue
        tmp = os.path.join(dst_dir, f".{fn}.part")
        print(f"[{idx}/{len(filenames)}] Copying {fn} ({src_size / 1024**3:.2f} GB) to local SSD...", flush=True)
        if has_rsync:
            run_streaming(["rsync", "-ah", "--info=progress2", src, tmp], label=f"rsync {fn}")
            os.replace(tmp, dst)
        else:
            copied = 0
            last_emit = time.time()
            with open(src, "rb") as fin, open(tmp, "wb") as fout:
                while True:
                    buf = fin.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    fout.write(buf)
                    copied += len(buf)
                    now = time.time()
                    if now - last_emit >= 5.0:
                        pct = (copied / src_size * 100.0) if src_size else 100.0
                        print(f"  {copied / 1024**3:.2f} / {src_size / 1024**3:.2f} GB ({pct:.0f}%)", flush=True)
                        last_emit = now
            os.replace(tmp, dst)


def should_offload_ple(offload_setting, primary_name, is_split):
    """Decide whether to pass -ot per_layer_token_embd=CPU."""
    val = (offload_setting or "auto").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return is_split or ("qwen4" in primary_name.lower())


def choose_ctx_size(raw_ctx, gpu_info):
    """Select context length: explicit int override or VRAM-aware default."""
    val = (raw_ctx or "auto").strip().lower()
    if val and val != "auto":
        return int(val)
    if gpu_info and gpu_info.get("total_mb", 0) >= 36000:
        return 65536
    return 32768


def build_llama_server_cmd(
    server_bin,
    model_path,
    lora_path=None,
    mmproj_path=None,
    alias="qwen4-35b-a3b-uncensored",
    host="127.0.0.1",
    port=DEFAULT_PORT,
    ctx_size=32768,
    ngl=999,
    parallel=1,
    offload_ple=True,
    flash_attn="on",
    cache_k="q8_0",
    cache_v="q8_0",
    temp="0.7",
    top_k="20",
    top_p="0.9",
    min_p="0",
    repeat_penalty="1",
    api_key="",
    extra_args="",
):
    """Build llama-server CLI argument list."""
    cmd = [
        server_bin,
        "-m",
        model_path,
        "--alias",
        alias,
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        str(ngl),
        "--ctx-size",
        str(ctx_size),
        "-np",
        str(parallel),
        "--jinja",
        "--temp",
        str(temp),
        "--top-k",
        str(top_k),
        "--top-p",
        str(top_p),
        "--min-p",
        str(min_p),
        "--repeat-penalty",
        str(repeat_penalty),
    ]
    if offload_ple:
        cmd.extend(["-ot", "per_layer_token_embd=CPU"])
    if flash_attn and flash_attn.lower() not in ("0", "false", "none"):
        cmd.extend(["--flash-attn", flash_attn])
    if cache_k:
        cmd.extend(["--cache-type-k", cache_k])
    if cache_v:
        cmd.extend(["--cache-type-v", cache_v])
    if lora_path:
        cmd.extend(["--lora", lora_path])
    if mmproj_path:
        cmd.extend(["--mmproj", mmproj_path])
    if api_key:
        cmd.extend(["--api-key", api_key])
    if extra_args and extra_args.strip():
        cmd.extend(shlex.split(extra_args.strip()))
    return cmd


def probe_health(port, api_key="", timeout=3.0):
    """Return (status_code, payload_dict_or_str) for llama-server /health, or (0, '') if down."""
    url = f"http://127.0.0.1:{port}/health"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body)
            except ValueError:
                return resp.status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            return exc.code, json.loads(body)
        except ValueError:
            return exc.code, body
    except Exception:
        return 0, ""


def fetch_models(port, api_key="", timeout=5.0):
    """Return list of model IDs from /v1/models."""
    url = f"http://127.0.0.1:{port}/v1/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            items = data.get("data") or []
            return [m.get("id", "") for m in items if isinstance(m, dict) and m.get("id")]
    except Exception:
        return []


def stop_existing_server(pid_file=LLAMA_PID_FILE):
    """Terminate previously launched llama-server recorded in pid_file, if running."""
    if not os.path.isfile(pid_file):
        return False
    try:
        pid = int(open(pid_file, "r", encoding="utf-8").read().strip())
    except Exception:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return False
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.5)
        except OSError:
            return True
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    return True


def tail_log(path, lines=60):
    """Return last N lines of a log file."""
    if not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return "".join(fh.readlines()[-lines:])


def main():
    port = _env_int("LLM_PORT", DEFAULT_PORT)
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    restart = _env_bool("LLM_RESTART", False)

    gpu_info = query_gpu_info()
    if gpu_info:
        print(
            f"GPU: {gpu_info['name']} "
            f"(total={gpu_info['total_mb']} MiB, used={gpu_info['used_mb']} MiB, free={gpu_info['free_mb']} MiB)",
            flush=True,
        )
    else:
        print("WARNING: No NVIDIA GPU detected via nvidia-smi. CPU fallback will be very slow.", flush=True)

    status, _ = probe_health(port, api_key=api_key, timeout=2.5)
    if status == 200 and not restart:
        models = fetch_models(port, api_key=api_key)
        print(f"llama-server is ALREADY running and ready on http://127.0.0.1:{port}", flush=True)
        print(f"OpenAI API Base URL (on Colab): http://127.0.0.1:{port}/v1", flush=True)
        if models:
            print(f"Loaded model(s): {models}", flush=True)
        print("Pass --env LLM_RESTART=1 to restart with updated settings.", flush=True)
        return

    if restart:
        if stop_existing_server():
            print("Stopped previous llama-server instance.", flush=True)
            time.sleep(1.5)

    # Warn early if VRAM is heavily occupied (e.g., ComfyUI running on same L4 24GB)
    gpu_info = query_gpu_info()
    if gpu_info and gpu_info["total_mb"] <= 28000 and gpu_info["used_mb"] >= 4000:
        print(
            f"WARNING: {gpu_info['used_mb']} MiB VRAM is already in use on {gpu_info['name']} "
            f"(only {gpu_info['free_mb']} MiB free). "
            "If ComfyUI is running in this same Colab session, use a dedicated session "
            "(`colab new -s llm-gpu --gpu L4`) to avoid OOM.",
            flush=True,
        )

    model_dir = resolve_model_dir(os.environ.get("LLM_MODEL_DIR", ""))
    if not os.path.isdir(model_dir):
        print(
            f"ERROR: Model directory not found: {model_dir}\n"
            "Make sure Google Drive is mounted (`colab drivemount -s llm-gpu`) and the GGUF files exist.",
            file=sys.stderr,
        )
        sys.exit(1)

    assets = discover_model_assets(
        model_dir,
        model_file=os.environ.get("LLM_MODEL_FILE", ""),
        lora_file=os.environ.get("LLM_LORA_FILE", "auto"),
        mmproj_file=os.environ.get("LLM_MMPROJ_FILE", "auto"),
    )
    print(f"Source directory: {model_dir}", flush=True)
    print(f"Primary GGUF    : {assets['primary']} ({len(assets['shards'])} shard(s))", flush=True)
    print(f"Repair LoRA     : {assets['lora'] or 'disabled'}", flush=True)
    print(f"Vision mmproj   : {assets['mmproj'] or 'disabled'}", flush=True)

    tag = os.environ.get("LLAMA_CPP_TAG", DEFAULT_LLAMA_TAG).strip() or DEFAULT_LLAMA_TAG
    cuda_ver = os.environ.get("LLAMA_CUDA_VER", DEFAULT_CUDA_VER).strip() or DEFAULT_CUDA_VER
    server_bin, lib_dirs = ensure_llama_server(tag=tag, cuda_ver=cuda_ver)

    copy_to_ssd = _env_bool("LLM_COPY_TO_SSD", True)
    files_to_stage = list(assets["shards"])
    if assets["lora"]:
        files_to_stage.append(assets["lora"])
    if assets["mmproj"]:
        files_to_stage.append(assets["mmproj"])

    if copy_to_ssd:
        local_subdir = os.path.join(LOCAL_MODEL_DIR, os.path.basename(os.path.normpath(model_dir)))
        print(f"\n=== Staging {len(files_to_stage)} file(s) to fast local SSD ({local_subdir}) ===", flush=True)
        copy_assets_to_ssd(model_dir, local_subdir, files_to_stage)
        run_dir = local_subdir
    else:
        print("LLM_COPY_TO_SSD=0: reading directly from Drive (may be slow for PLE mmap).", flush=True)
        run_dir = model_dir

    default_alias = os.path.basename(os.path.normpath(model_dir)).lower()
    if default_alias == "qwen4-35b-a3b-uncensored-v6":
        default_alias = "qwen4-35b-a3b-uncensored"
    alias = os.environ.get("LLM_ALIAS", default_alias).strip() or default_alias

    ctx_size = choose_ctx_size(os.environ.get("LLM_CTX_SIZE", "auto"), gpu_info)
    ngl = _env_int("LLM_NGL", 999)
    parallel = _env_int("LLM_PARALLEL", 1)
    offload_ple = should_offload_ple(os.environ.get("LLM_OFFLOAD_PLE", "auto"), assets["primary"], assets["is_split"])

    cmd = build_llama_server_cmd(
        server_bin=server_bin,
        model_path=os.path.join(run_dir, assets["primary"]),
        lora_path=os.path.join(run_dir, assets["lora"]) if assets["lora"] else None,
        mmproj_path=os.path.join(run_dir, assets["mmproj"]) if assets["mmproj"] else None,
        alias=alias,
        host="127.0.0.1",
        port=port,
        ctx_size=ctx_size,
        ngl=ngl,
        parallel=parallel,
        offload_ple=offload_ple,
        flash_attn=os.environ.get("LLM_FLASH_ATTN", "on").strip(),
        cache_k=os.environ.get("LLM_CACHE_K", "q8_0").strip(),
        cache_v=os.environ.get("LLM_CACHE_V", "q8_0").strip(),
        temp=os.environ.get("LLM_TEMP", "0.7").strip(),
        top_k=os.environ.get("LLM_TOP_K", "20").strip(),
        top_p=os.environ.get("LLM_TOP_P", "0.9").strip(),
        min_p=os.environ.get("LLM_MIN_P", "0").strip(),
        repeat_penalty=os.environ.get("LLM_REPEAT_PENALTY", "1").strip(),
        api_key=api_key,
        extra_args=os.environ.get("LLM_EXTRA_ARGS", ""),
    )

    env = dict(os.environ)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    ld_parts = list(lib_dirs)
    if existing_ld:
        ld_parts.append(existing_ld)
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    # Print redacted command for transparency
    safe_cmd = []
    skip_next = False
    for tok in cmd:
        if skip_next:
            safe_cmd.append("***")
            skip_next = False
            continue
        safe_cmd.append(tok)
        if tok == "--api-key":
            skip_next = True

    print("\n=== Starting llama-server in background ===", flush=True)
    print(f"Command: {' '.join(safe_cmd)}", flush=True)
    print(f"Log    : {LLAMA_LOG}", flush=True)

    log_f = open(LLAMA_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=os.path.dirname(server_bin),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    with open(LLAMA_PID_FILE, "w", encoding="utf-8") as pf:
        pf.write(f"{proc.pid}\n")

    boot_timeout = _env_int("LLM_BOOT_TIMEOUT", 300)
    start_ts = time.time()
    deadline = start_ts + boot_timeout
    last_ping = 0.0

    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            tail = tail_log(LLAMA_LOG, 80)
            print(
                f"ERROR: llama-server exited early (code {proc.returncode}). Log tail:\n{tail}",
                file=sys.stderr,
            )
            sys.exit(1)

        code, payload = probe_health(port, api_key=api_key, timeout=3.0)
        if code == 200:
            elapsed = int(time.time() - start_ts)
            models = fetch_models(port, api_key=api_key)
            gpu_after = query_gpu_info()
            print(f"\nLLM API & Web UI are READY on Colab : {port} (loaded in {elapsed}s)", flush=True)
            print(f"  Model alias : {alias}", flush=True)
            if models:
                print(f"  /v1/models  : {models}", flush=True)
            if gpu_after:
                print(
                    f"  GPU VRAM    : {gpu_after['used_mb']} / {gpu_after['total_mb']} MiB used "
                    f"({gpu_after['free_mb']} MiB free)",
                    flush=True,
                )
            print(f"  Auth        : {'API key enabled' if api_key else 'none (localhost-only)'}", flush=True)
            print("\nNext step on your PC (CMD):", flush=True)
            print(f"  API mode : python cli\\llm.py -s llm-gpu --api-only --port {port}", flush=True)
            print(f"  Web + API: python cli\\llm.py -s llm-gpu --port {port}", flush=True)
            return

        now = time.time()
        if now - last_ping >= 5.0:
            state = "loading model weights into GPU/RAM" if code == 503 else "starting llama-server"
            print(f"  [{state}... {int(now - start_ts)}s]", flush=True)
            last_ping = now
        time.sleep(1.5)

    tail = tail_log(LLAMA_LOG, 80)
    print(f"ERROR: Timed out after {boot_timeout}s waiting for llama-server /health. Log tail:\n{tail}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
