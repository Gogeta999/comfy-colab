"""No-UI Qwen-Image-2.1 Character LoRA trainer for Google Colab GPU via ostris/ai-toolkit."""

import base64
import csv
import glob
import json
import os
import re
import select
import shutil
import subprocess
import sys
import time
import zipfile

AITK_DIR = "/content/ai-toolkit"
VENV_DIR = "/content/ai-toolkit/.venv"
VENV_PY = "/content/ai-toolkit/.venv/bin/python"
DEPS_MARKER = "/content/ai-toolkit/.deps_ok_v1"

LOCAL_MODELS_DIR = "/content/local_models"
STAGING_DIR = "/content/local_models/.staging"

TRAIN_DATA_ROOT = "/content/train_data"
TRAIN_OUT_ROOT = "/content/train_out"
UPLOAD_ZIP = "/content/train_upload.zip"
BUNDLE_ZIP = "/content/train_bundle.zip"

AI_MODEL_DIR = "/content/drive/MyDrive/AI_Model"
DRIVE_LORA_DIR = "/content/drive/MyDrive/AI_Model/loras/Qwen-Image"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

COMFY_Q = "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main"
CHATR_Q = "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/resolve/main"

BASE_WEIGHTS_MAP = {
    "common": [
        (
            "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            f"{COMFY_Q}/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        ),
        (
            "vae/qwen_image_2.1_vae_bf16.safetensors",
            f"{COMFY_Q}/vae/qwen_image_2.1_vae_bf16.safetensors",
        ),
    ],
    "official": [
        (
            "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
            f"{COMFY_Q}/diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
        ),
    ],
    "uncensored": [
        (
            "diffusion_models/Qwen-Image/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors",
            f"{CHATR_Q}/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors",
        ),
    ],
}

SAMPLE_FILE_RE = re.compile(r"_(\d{9})_(\d+)\.(png|jpg|jpeg|webp)$", re.IGNORECASE)
LOSS_VAL_RE = re.compile(r"\bloss[:=]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", re.IGNORECASE)
STEP_BAR_RE = re.compile(r"(?:^|\s)(\d+)\s*/\s*\d+\s*\[")
STEP_KV_RE = re.compile(r"\bstep[:=]\s*(\d+)", re.IGNORECASE)


def run_streaming(cmd, label="", cwd=None, env=None, on_line=None):
    """Run command while streaming stdout lines and 15s heartbeats to Jupyter stdout."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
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
        if on_line is not None:
            on_line(text)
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


def _yaml_scalar(val):
    """Format a Python scalar into valid YAML."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if val is None:
        return "null"
    if isinstance(val, (int, float)):
        return repr(val)
    return json.dumps(str(val), ensure_ascii=True)


def dump_yaml(obj, indent=0):
    """Pure-Python YAML serializer for ai-toolkit config dicts and lists."""
    pad = "  " * indent
    lines = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, dict) and val:
                lines.append(f"{pad}{key}:")
                lines.append(dump_yaml(val, indent + 1))
            elif isinstance(val, list) and val:
                lines.append(f"{pad}{key}:")
                lines.append(dump_yaml(val, indent + 1))
            elif isinstance(val, dict):
                lines.append(f"{pad}{key}: {{}}")
            elif isinstance(val, list):
                lines.append(f"{pad}{key}: []")
            else:
                lines.append(f"{pad}{key}: {_yaml_scalar(val)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and item:
                first = True
                for k, v in item.items():
                    prefix = f"{pad}- " if first else f"{pad}  "
                    first = False
                    if isinstance(v, (dict, list)) and v:
                        lines.append(f"{prefix}{k}:")
                        lines.append(dump_yaml(v, indent + 2))
                    elif isinstance(v, dict):
                        lines.append(f"{prefix}{k}: {{}}")
                    elif isinstance(v, list):
                        lines.append(f"{prefix}{k}: []")
                    else:
                        lines.append(f"{prefix}{k}: {_yaml_scalar(v)}")
            elif isinstance(item, list) and item:
                lines.append(f"{pad}-")
                lines.append(dump_yaml(item, indent + 1))
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    else:
        lines.append(f"{pad}{_yaml_scalar(obj)}")
    return "\n".join(lines)


def default_sample_prompts(trigger):
    """Return 3 fixed educational prompts showing portrait, new outfit/scene, and cinematic lighting."""
    return [
        (
            f"close-up studio portrait photo of {trigger}, neutral soft lighting, "
            "looking directly at camera, sharp focus, plain light gray background"
        ),
        (
            f"candid medium shot photo of {trigger} wearing a red knitted sweater, "
            "holding a coffee cup at a sunlit outdoor cafe, natural photography, shallow depth of field"
        ),
        (
            f"cinematic night street portrait of {trigger} wearing a black leather jacket, "
            "neon city lights bokeh in the background, 35mm film photography"
        ),
    ]


def build_train_config(job, dataset_dir, output_root, model_name_or_path):
    """Build verified ostris/ai-toolkit YAML config dict for Qwen-Image-2.1 LoRA."""
    run_name = job["run_name"]
    trigger = job["trigger"]
    steps = int(job["steps"])
    save_every = int(job["save_every"])
    sample_every = int(job["sample_every"])
    rank = int(job["rank"])
    lr = float(job["lr"])
    resolutions = [int(r) for r in job["resolutions"]]
    sample_size = int(job["sample_size"])
    sample_steps = int(job["sample_steps"])
    seed = int(job["seed"])
    skip_first_sample = bool(job.get("skip_first_sample", False))
    prompts = list(job.get("sample_prompts") or [])
    if not prompts:
        prompts = default_sample_prompts(trigger)

    return {
        "job": "extension",
        "config": {
            "name": run_name,
            "process": [
                {
                    "type": "sd_trainer",
                    "training_folder": output_root,
                    "device": "cuda:0",
                    "network": {
                        "type": "lora",
                        "linear": rank,
                        "linear_alpha": rank,
                    },
                    "save": {
                        "dtype": "float16",
                        "save_every": save_every,
                        "max_step_saves_to_keep": 20,
                    },
                    "datasets": [
                        {
                            "folder_path": dataset_dir,
                            "caption_ext": "txt",
                            "caption_dropout_rate": 0.05,
                            "shuffle_tokens": False,
                            "cache_latents_to_disk": True,
                            "resolution": resolutions,
                        }
                    ],
                    "train": {
                        "batch_size": 1,
                        "steps": steps,
                        "gradient_accumulation": 1,
                        "train_unet": True,
                        "train_text_encoder": False,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "timestep_type": "shift",
                        "optimizer": "adamw8bit",
                        "lr": lr,
                        "cache_text_embeddings": True,
                        "skip_first_sample": skip_first_sample,
                        "dtype": "bf16",
                    },
                    "model": {
                        "name_or_path": model_name_or_path,
                        "arch": "qwen_image_2",
                        "quantize": True,
                        "qtype": "convrot8",
                        "quantize_te": True,
                        "qtype_te": "convrot8",
                        "low_vram": True,
                        "model_kwargs": {
                            "rgba": False,
                        },
                    },
                    "sample": {
                        "sampler": "flowmatch",
                        "sample_every": sample_every,
                        "width": sample_size,
                        "height": sample_size,
                        "prompts": prompts,
                        "neg": "",
                        "seed": seed,
                        "walk_seed": False,
                        "guidance_scale": 3.0,
                        "sample_steps": sample_steps,
                    },
                }
            ],
        },
        "meta": {
            "name": "[name]",
            "version": "1.0",
        },
    }


def parse_loss_line(line):
    """Extract (step, loss) tuple from an ai-toolkit stdout log line, or None."""
    loss_m = LOSS_VAL_RE.search(line)
    if not loss_m:
        return None
    step_m = STEP_KV_RE.search(line) or STEP_BAR_RE.search(line)
    if not step_m:
        return None
    try:
        step = int(step_m.group(1))
        loss = float(loss_m.group(1))
        return (step, loss)
    except ValueError:
        return None


def parse_sample_filename(filename):
    """Parse ai-toolkit sample filename into (step, prompt_idx), or None."""
    m = SAMPLE_FILE_RE.search(os.path.basename(filename))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def build_comparison_grid(samples_dir, out_path, prompts=None, cell_max=384):
    """Build a Step x Prompt comparison grid image from generated sample images."""
    if not os.path.isdir(samples_dir):
        return False

    grid_map = {}
    steps_set = set()
    pidx_set = set()
    for fname in sorted(os.listdir(samples_dir)):
        parsed = parse_sample_filename(fname)
        if parsed is None:
            continue
        step, pidx = parsed
        full = os.path.join(samples_dir, fname)
        if os.path.isfile(full):
            grid_map[(step, pidx)] = full
            steps_set.add(step)
            pidx_set.add(pidx)

    if not grid_map:
        return False

    from PIL import Image, ImageDraw, ImageFont

    steps_sorted = sorted(steps_set)
    pidx_sorted = sorted(pidx_set)

    sample_w, sample_h = cell_max, cell_max
    first_path = next(iter(grid_map.values()))
    with Image.open(first_path) as im0:
        iw, ih = im0.size
        scale = min(cell_max / float(iw), cell_max / float(ih), 1.0)
        sample_w = max(64, int(round(iw * scale)))
        sample_h = max(64, int(round(ih * scale)))

    pad = 10
    header_h = 40
    row_label_h = 26
    cols = len(steps_sorted)
    rows = len(pidx_sorted)
    total_w = pad + cols * (sample_w + pad)
    total_h = header_h + rows * (row_label_h + sample_h + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for c_idx, step in enumerate(steps_sorted):
        x0 = pad + c_idx * (sample_w + pad)
        draw.rectangle([x0, 6, x0 + sample_w, header_h - 4], fill=(42, 46, 58))
        draw.text((x0 + 8, 14), f"Step {step}", fill=(245, 245, 250), font=font)

    for r_idx, pidx in enumerate(pidx_sorted):
        y_row_top = header_h + r_idx * (row_label_h + sample_h + pad)
        prompt_text = f"Prompt {pidx + 1}"
        if prompts and 0 <= pidx < len(prompts):
            p_str = str(prompts[pidx]).strip()
            max_chars = max(30, total_w // 7)
            if len(p_str) > max_chars:
                p_str = p_str[: max_chars - 3] + "..."
            prompt_text = f"Prompt {pidx + 1}: {p_str}"
        draw.text((pad, y_row_top + 6), prompt_text, fill=(210, 220, 235), font=font)

        y_img = y_row_top + row_label_h
        for c_idx, step in enumerate(steps_sorted):
            x0 = pad + c_idx * (sample_w + pad)
            path = grid_map.get((step, pidx))
            if path and os.path.isfile(path):
                with Image.open(path) as im:
                    rgb = im.convert("RGB")
                    rgb = rgb.resize((sample_w, sample_h), Image.Resampling.LANCZOS)
                    canvas.paste(rgb, (x0, y_img))
            else:
                draw.rectangle([x0, y_img, x0 + sample_w, y_img + sample_h], outline=(70, 70, 80))
                draw.text((x0 + 12, y_img + 12), "N/A", fill=(150, 150, 160), font=font)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, format="PNG")
    return True


def verify_environment(save_drive):
    """Verify GPU presence and Drive mount (only when Drive backup is enabled)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"GPU detected: {out}", flush=True)
    except Exception as exc:
        raise RuntimeError(
            "No CUDA GPU detected via nvidia-smi. Switch Colab runtime to L4/A100."
        ) from exc

    if save_drive and not os.path.isdir(AI_MODEL_DIR):
        raise RuntimeError(
            f"Google Drive AI_Model folder not found at {AI_MODEL_DIR}.\n"
            "Mount Drive first in terminal:\n"
            "  colab drivemount -s <session>\n"
            "Or pass --no-drive to skip Google Drive backup."
        )


def extract_dataset_zip(zip_path, dataset_dir):
    """Safely extract uploaded photos and optional .txt captions into ephemeral /content/train_data/."""
    if not os.path.isfile(zip_path):
        raise FileNotFoundError(f"Uploaded dataset archive missing: {zip_path}")

    if os.path.isdir(dataset_dir):
        shutil.rmtree(dataset_dir)
    os.makedirs(dataset_dir, exist_ok=True)

    kept_files = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            bname = os.path.basename(info.filename.replace("\\", "/"))
            if not bname or bname.startswith("."):
                continue
            ext = os.path.splitext(bname)[1].lower()
            if ext not in IMAGE_EXTS and ext != ".txt":
                continue
            dest = os.path.join(dataset_dir, bname)
            with zf.open(info, "r") as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            kept_files += 1

    try:
        os.remove(zip_path)
    except OSError:
        pass

    images = sorted(
        [
            os.path.join(dataset_dir, f)
            for f in os.listdir(dataset_dir)
            if os.path.isfile(os.path.join(dataset_dir, f))
            and os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ],
        key=str.lower,
    )
    if not images:
        raise RuntimeError(f"No valid images found inside extracted archive ({kept_files} files processed).")
    print(f"Extracted {len(images)} training images into ephemeral folder: {dataset_dir}", flush=True)
    return images


def ensure_ai_toolkit(update=False):
    """Install ostris/ai-toolkit and Python deps once per Colab VM."""
    if shutil.which("aria2c") is None:
        print("Installing aria2 for multi-thread weight pre-staging...", flush=True)
        run_streaming(["apt-get", "update", "-qq"], label="apt update")
        run_streaming(["apt-get", "install", "-y", "-qq", "aria2"], label="install aria2")

    if not os.path.isdir(AITK_DIR):
        print("Cloning ostris/ai-toolkit...", flush=True)
        run_streaming(
            ["git", "clone", "--depth", "1", "https://github.com/ostris/ai-toolkit.git", AITK_DIR],
            label="git clone ai-toolkit",
        )
    elif update:
        print("Updating ostris/ai-toolkit...", flush=True)
        run_streaming(["git", "pull", "--ff-only"], label="git pull ai-toolkit", cwd=AITK_DIR)
        if os.path.isfile(DEPS_MARKER):
            os.remove(DEPS_MARKER)

    if os.path.isfile(DEPS_MARKER) and os.path.isfile(VENV_PY):
        print("Using cached ai-toolkit environment (.venv).", flush=True)
        return

    if os.path.isdir(VENV_DIR):
        has_shadow_torch = bool(glob.glob(os.path.join(VENV_DIR, "lib", "python*", "site-packages", "torch")))
        if (not os.path.isfile(VENV_PY)) or has_shadow_torch:
            shutil.rmtree(VENV_DIR)

    req_in = os.path.join(AITK_DIR, "requirements_base.txt")
    req_out = "/content/aitk_reqs_filtered.txt"
    skip_pkgs = ("torchcodec", "gradio", "scipy")
    kept_lines = []
    with open(req_in, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            pkg_low = line.lower()
            if any(pkg_low.startswith(p + "=") or pkg_low.startswith(p + ">") or pkg_low.startswith(p + "<") or pkg_low == p for p in skip_pkgs):
                continue
            kept_lines.append(line)

    with open(req_out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(kept_lines) + "\n")

    ex_file = "/content/aitk_excludes.txt"
    with open(ex_file, "w", encoding="utf-8") as fh:
        fh.write("torch\ntorchvision\ntorchaudio\ntriton\n")

    uv_bin = shutil.which("uv")
    if uv_bin:
        if not os.path.isfile(VENV_PY):
            print("Creating .venv with uv (--system-site-packages) preserving Colab CUDA PyTorch...", flush=True)
            run_streaming([uv_bin, "venv", "--system-site-packages", VENV_DIR], label="uv venv")
        print("Installing ai-toolkit dependencies via uv (--excludes system torch)...", flush=True)
        run_streaming(
            [uv_bin, "pip", "install", "--python", VENV_PY, "--excludes", ex_file, "-r", req_out],
            label="uv pip install ai-toolkit deps",
            cwd=AITK_DIR,
        )
    else:
        if not os.path.isfile(VENV_PY):
            print("Creating .venv (--without-pip --system-site-packages) preserving Colab CUDA PyTorch...", flush=True)
            run_streaming(["python3", "-m", "venv", "--system-site-packages", "--without-pip", VENV_DIR], label="create venv")
        pip_env = {**os.environ, "VIRTUAL_ENV": VENV_DIR, "PIP_BREAK_SYSTEM_PACKAGES": "1"}
        print("Installing ai-toolkit dependencies via python -m pip...", flush=True)
        run_streaming(
            [VENV_PY, "-m", "pip", "install", "--no-cache-dir", "-r", req_out],
            label="pip install ai-toolkit deps",
            cwd=AITK_DIR,
            env=pip_env,
        )

    verify_code = (
        "import torch, torchvision, torchaudio, diffusers, transformers, peft, torchao, optimum.quanto, "
        "bitsandbytes, safetensors, yaml, oyaml, lycoris, PIL, matplotlib, tensorboard; "
        "from toolkit.job import get_job; "
        "import extensions_built_in.diffusion_models.qwen_image_2 as q; "
        "print('AITK_IMPORT_OK TORCH=' + torch.__version__ + ' CUDA=' + str(torch.cuda.is_available()) + ' ARCH=' + q.QwenImage2Model.arch)"
    )
    run_streaming([VENV_PY, "-c", verify_code], label="verify ai-toolkit imports", cwd=AITK_DIR)
    with open(DEPS_MARKER, "w", encoding="utf-8") as fh:
        fh.write("ok\n")


CAPTION_SUBPROCESS_SCRIPT = r'''
import json
import os
import re
import sys
import torch
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CAPTION_PROMPT = (
    "Describe this photo for AI image generation training in 1 to 2 concise English sentences. "
    "Focus on framing, pose, expression, clothing, accessories, hairstyle, setting/background, "
    "lighting, and photography style. Refer to the main person neutrally as 'the person' and "
    "do not invent names or add preamble or quotes."
)

def clean_caption(raw, trigger):
    text = " ".join(str(raw).replace("\n", " ").split()).strip().strip('"').strip("'")
    if not text:
        return trigger
    low = text.lower()
    if trigger.lower() in low:
        return text
    for prefix in (
        "the person in the image ",
        "the person in this photo ",
        "the person ",
        "a person ",
        "the woman ",
        "a woman ",
        "the man ",
        "a man ",
    ):
        if low.startswith(prefix):
            rest = text[len(prefix):].lstrip(" ,.")
            return f"{trigger} {rest}" if rest else trigger
    return f"{trigger}, {text}"

def load_vlm():
    from transformers import AutoProcessor
    candidates = [
        ("Qwen/Qwen3-VL-4B-Instruct", "Qwen3VLForConditionalGeneration"),
        ("Qwen/Qwen2.5-VL-3B-Instruct", "Qwen2_5_VLForConditionalGeneration"),
    ]
    import transformers
    last_err = None
    for repo_id, cls_name in candidates:
        try:
            print(f"Loading VLM auto-captioner: {repo_id} ...", flush=True)
            cls = getattr(transformers, cls_name, None)
            if cls is None:
                cls = transformers.AutoModelForImageTextToText
            proc = AutoProcessor.from_pretrained(repo_id)
            model = cls.from_pretrained(
                repo_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            model.eval()
            return repo_id, proc, model
        except Exception as exc:
            last_err = exc
            print(f"  Note: {repo_id} failed ({exc}), trying fallback...", flush=True)
    raise RuntimeError(f"All VLM captioners failed: {last_err}")

def main():
    dataset_dir = sys.argv[1]
    trigger = sys.argv[2]
    targets = json.loads(sys.argv[3])
    if not targets:
        return

    repo_id, proc, model = load_vlm()
    dev = next(model.parameters()).device
    for idx, fname in enumerate(targets, 1):
        img_path = os.path.join(dataset_dir, fname)
        stem = os.path.splitext(fname)[0]
        txt_path = os.path.join(dataset_dir, stem + ".txt")
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((1024, 1024))
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rgb},
                        {"type": "text", "text": CAPTION_PROMPT},
                    ],
                }
            ]
            inputs = proc.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(dev)
            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=110, do_sample=False)
            gen_ids = out_ids[:, inputs["input_ids"].shape[1]:]
            raw = proc.batch_decode(gen_ids, skip_special_tokens=True)[0]
        final_cap = clean_caption(raw, trigger)
        with open(txt_path, "w", encoding="utf-8") as fh:
            fh.write(final_cap + "\n")
        print(f"  [caption {idx}/{len(targets)} ({repo_id})] {fname} -> {final_cap}", flush=True)

if __name__ == "__main__":
    main()
'''


def run_auto_captioning(images, dataset_dir, out_dir, trigger, skip_caption=False, exact_captions=False):
    """Create or normalize .txt captions in dataset_dir, printing and logging captions_summary.txt."""
    missing = []
    existing = []
    for img_path in images:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        txt_path = os.path.join(dataset_dir, stem + ".txt")
        if os.path.isfile(txt_path):
            existing.append((img_path, txt_path))
        else:
            missing.append(os.path.basename(img_path))

    for _, txt_path in existing:
        if not exact_captions:
            with open(txt_path, "r", encoding="utf-8", errors="replace") as fh:
                content = " ".join(fh.read().split()).strip()
            if not content:
                content = trigger
            elif trigger.lower() not in content.lower():
                content = f"{trigger}, {content}"
            with open(txt_path, "w", encoding="utf-8") as fh:
                fh.write(content + "\n")

    if missing:
        if skip_caption:
            for fname in missing:
                stem = os.path.splitext(fname)[0]
                with open(os.path.join(dataset_dir, stem + ".txt"), "w", encoding="utf-8") as fh:
                    fh.write(trigger + "\n")
        else:
            cap_script = "/content/run_auto_caption.py"
            with open(cap_script, "w", encoding="utf-8") as fh:
                fh.write(CAPTION_SUBPROCESS_SCRIPT)
            print(f"Auto-captioning {len(missing)} image(s) with trigger '{trigger}'...", flush=True)
            run_streaming(
                [VENV_PY, cap_script, dataset_dir, trigger, json.dumps(missing)],
                label="auto-caption",
                cwd=AITK_DIR,
            )

    summary_lines = [f"# Trigger: {trigger}", f"# Image count: {len(images)}", ""]
    print("\n--- Final Dataset Captions ---", flush=True)
    for img_path in images:
        fname = os.path.basename(img_path)
        stem = os.path.splitext(fname)[0]
        txt_path = os.path.join(dataset_dir, stem + ".txt")
        with open(txt_path, "r", encoding="utf-8", errors="replace") as fh:
            cap = " ".join(fh.read().split()).strip()
        print(f"  {fname}: {cap}", flush=True)
        summary_lines.append(f"{fname} | {cap}")

    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "captions_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(summary_lines) + "\n")
    return summary_path


def download_with_aria2_or_drive(rel_path, url):
    """Download file atomically via 16-thread aria2c into LOCAL_MODELS_DIR, falling back to Drive."""
    dest = os.path.join(LOCAL_MODELS_DIR, rel_path)
    if os.path.isfile(dest) and os.path.getsize(dest) > 1024 * 1024:
        print(f"  [SSD hit] {rel_path}", flush=True)
        return dest

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    os.makedirs(STAGING_DIR, exist_ok=True)
    part_name = rel_path.replace("/", "__") + ".part"
    part_path = os.path.join(STAGING_DIR, part_name)

    try:
        print(f"  [HF aria2c x16] {rel_path} ...", flush=True)
        cmd = [
            "aria2c",
            "-x",
            "16",
            "-s",
            "16",
            "-k",
            "1M",
            "--file-allocation=none",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--console-log-level=warn",
            "--summary-interval=10",
            "-d",
            STAGING_DIR,
            "-o",
            part_name,
            url,
        ]
        run_streaming(cmd, label=os.path.basename(rel_path))
        os.replace(part_path, dest)
        return dest
    except Exception as exc:
        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        drive_src = os.path.join(AI_MODEL_DIR, rel_path)
        if os.path.isfile(drive_src):
            print(f"  [Drive fallback] copying {rel_path} ({exc})...", flush=True)
            shutil.copy2(drive_src, part_path)
            os.replace(part_path, dest)
            return dest
        raise RuntimeError(f"Failed to stage {rel_path}: {exc}") from exc


def stage_qwen21_weights(base):
    """Pre-stage Qwen-Image-2.1 base weights into LOCAL_MODELS_DIR via HF CDN."""
    print(f"Pre-staging Qwen-Image-2.1 weights (base={base})...", flush=True)
    items = list(BASE_WEIGHTS_MAP["common"]) + list(BASE_WEIGHTS_MAP[base])
    paths = {}
    for rel_path, url in items:
        paths[rel_path] = download_with_aria2_or_drive(rel_path, url)

    if base == "official":
        return "Comfy-Org/Qwen-Image-2.1"
    return paths[BASE_WEIGHTS_MAP["uncensored"][0][0]]


def read_tb_losses(out_dir):
    """Fallback TensorBoard scalar extraction via VENV_PY when stdout capture has few points."""
    code = (
        "import glob, json, os, sys; "
        "out_dir = sys.argv[1]; "
        "from tensorboard.backend.event_processing.event_accumulator import EventAccumulator; "
        "pts = []; "
        "for ef in sorted(glob.glob(os.path.join(out_dir, '**', 'events.out.tfevents.*'), recursive=True)): "
        "  ea = EventAccumulator(ef); ea.Reload(); "
        "  for tag in ea.Tags().get('scalars', []): "
        "    if 'loss' in tag.lower(): "
        "      pts.extend((int(ev.step), float(ev.value)) for ev in ea.Scalars(tag)); "
        "print(json.dumps(pts))"
    )
    try:
        out = subprocess.check_output([VENV_PY, "-c", code, out_dir], text=True, stderr=subprocess.DEVNULL).strip()
        raw = json.loads(out) if out else []
        dedup = {}
        for s, v in raw:
            dedup[int(s)] = float(v)
        return sorted(dedup.items())
    except Exception:
        return []


def write_loss_artifacts(loss_points, out_dir, save_every):
    """Write loss_history.csv, generate loss_curve.png, and print milestone summary."""
    csv_path = os.path.join(out_dir, "loss_history.csv")
    curve_path = os.path.join(out_dir, "loss_curve.png")
    if not loss_points:
        print("Note: No loss points recorded; skipping loss_history.csv / loss_curve.png.", flush=True)
        return None, None

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "loss"])
        for step, loss in loss_points:
            w.writerow([step, f"{loss:.6f}"])

    print("\n--- Loss Milestone Summary ---", flush=True)
    steps_dict = dict(loss_points)
    max_step = max(steps_dict.keys())
    milestones = [1] + list(range(save_every, max_step + 1, save_every))
    if max_step not in milestones:
        milestones.append(max_step)
    seen = set()
    for m in milestones:
        nearest = min(steps_dict.keys(), key=lambda k: abs(k - m))
        if nearest in seen:
            continue
        seen.add(nearest)
        print(f"  step {nearest:4d}: loss = {steps_dict[nearest]:.4f}", flush=True)

    plot_code = (
        "import csv, sys; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
        "pts = []; "
        "with open(sys.argv[1], 'r', encoding='utf-8') as f: "
        "  r = csv.DictReader(f); "
        "  pts = [(int(row['step']), float(row['loss'])) for row in r]; "
        "xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; save_ev = int(sys.argv[3]); "
        "win = max(1, min(20, len(ys) // 5)); "
        "smooth = [sum(ys[max(0, i-win+1):i+1]) / (i - max(0, i-win+1) + 1) for i in range(len(ys))]; "
        "fig, ax = plt.subplots(figsize=(9, 4.8), dpi=130); "
        "ax.plot(xs, ys, alpha=0.28, color='#60a5fa', label='raw loss'); "
        "ax.plot(xs, smooth, color='#2563eb', linewidth=2.0, label=f'smoothed (w={win})'); "
        "max_x = max(xs) if xs else 0; "
        "for s in range(save_ev, max_x + 1, save_ev): "
        "  ax.axvline(s, color='#94a3b8', linestyle='--', linewidth=0.9, alpha=0.7); "
        "ax.set_title('Qwen-Image-2.1 LoRA Training Loss'); "
        "ax.set_xlabel('Step'); ax.set_ylabel('FlowMatch Loss'); ax.grid(alpha=0.25); ax.legend(); "
        "plt.tight_layout(); plt.savefig(sys.argv[2]);"
    )
    try:
        subprocess.run([VENV_PY, "-c", plot_code, csv_path, curve_path, str(save_every)], check=True)
        return csv_path, curve_path
    except Exception as exc:
        print(f"Note: Could not render loss_curve.png ({exc}).", flush=True)
        return csv_path, None


def find_checkpoints(out_dir):
    """Return sorted list of LoRA .safetensors checkpoint paths in out_dir."""
    found = []
    for path in glob.glob(os.path.join(out_dir, "*.safetensors")):
        bname = os.path.basename(path).lower()
        if "optimizer" in bname:
            continue
        found.append(path)
    return sorted(found, key=lambda p: os.path.getmtime(p))


def backup_loras_to_drive(checkpoints, run_name):
    """Copy finished LoRA .safetensors ONLY (never training photos) to Google Drive."""
    if not checkpoints:
        raise RuntimeError("No .safetensors LoRA checkpoints were produced.")
    os.makedirs(DRIVE_LORA_DIR, exist_ok=True)
    run_drive_dir = os.path.join(DRIVE_LORA_DIR, run_name)
    os.makedirs(run_drive_dir, exist_ok=True)

    for ckpt in checkpoints:
        shutil.copy2(ckpt, os.path.join(run_drive_dir, os.path.basename(ckpt)))

    final_ckpt = checkpoints[-1]
    direct_drive_path = os.path.join(DRIVE_LORA_DIR, f"{run_name}.safetensors")
    shutil.copy2(final_ckpt, direct_drive_path)
    os.sync()
    print(f"Saved finished LoRA checkpoints to Google Drive: {run_drive_dir}", flush=True)
    print(f"Direct Drive LoRA for cli/image.py --lora: {direct_drive_path}", flush=True)
    print(f"OUTPUT_LORA_DRIVE={direct_drive_path}", flush=True)


def build_bundle_zip(out_dir, run_name, checkpoints, download_all_checkpoints, save_drive, extra_files):
    """Package preview grid, samples, loss plots, captions summary, and LoRA into /content/train_bundle.zip."""
    if os.path.isfile(BUNDLE_ZIP):
        os.remove(BUNDLE_ZIP)

    final_ckpt = checkpoints[-1] if checkpoints else None
    include_all = bool(download_all_checkpoints or not save_drive)

    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in extra_files:
            if path and os.path.isfile(path):
                zf.write(path, arcname=os.path.basename(path))

        samples_dir = os.path.join(out_dir, "samples")
        if os.path.isdir(samples_dir):
            for fname in sorted(os.listdir(samples_dir)):
                full = os.path.join(samples_dir, fname)
                if os.path.isfile(full):
                    zf.write(full, arcname=os.path.join("samples", fname))

        if include_all:
            for ckpt in checkpoints:
                zf.write(ckpt, arcname=os.path.join("checkpoints", os.path.basename(ckpt)))
        if final_ckpt and os.path.isfile(final_ckpt):
            zf.write(final_ckpt, arcname=f"{run_name}.safetensors")

    size_mb = os.path.getsize(BUNDLE_ZIP) / (1024 * 1024)
    print(f"Created output bundle ({size_mb:.2f} MB): {BUNDLE_ZIP}", flush=True)
    print(f"OUTPUT_BUNDLE={BUNDLE_ZIP}", flush=True)


def main():
    raw_b64 = os.environ.get("TRAIN_B64", "")
    if not raw_b64:
        print("ERROR: Missing TRAIN_B64 env var. Invoke via cli/train_lora.py.", file=sys.stderr)
        sys.exit(1)

    job = json.loads(base64.b64decode(raw_b64).decode("utf-8"))
    run_name = job["run_name"]
    save_drive = bool(job.get("save_drive", True))

    verify_environment(save_drive=save_drive)

    dataset_dir = os.path.join(TRAIN_DATA_ROOT, run_name)
    out_dir = os.path.join(TRAIN_OUT_ROOT, run_name)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    images = extract_dataset_zip(UPLOAD_ZIP, dataset_dir)
    ensure_ai_toolkit(update=bool(job.get("update_aitk", False)))

    captions_summary_path = run_auto_captioning(
        images=images,
        dataset_dir=dataset_dir,
        out_dir=out_dir,
        trigger=job["trigger"],
        skip_caption=bool(job.get("skip_caption", False)),
        exact_captions=bool(job.get("exact_captions", False)),
    )

    model_name_or_path = stage_qwen21_weights(job.get("base", "official"))
    cfg = build_train_config(job, dataset_dir, TRAIN_OUT_ROOT, model_name_or_path)
    cfg_path = os.path.join(out_dir, "config.yaml")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        fh.write(dump_yaml(cfg) + "\n")
    print(f"Wrote ai-toolkit config: {cfg_path}", flush=True)

    loss_map = {}

    def on_train_line(line):
        parsed = parse_loss_line(line)
        if parsed is not None:
            loss_map[parsed[0]] = parsed[1]

    train_env = {
        **os.environ,
        "MODELS_PATH": LOCAL_MODELS_DIR,
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }

    print("=== Training Started ===", flush=True)
    t0 = time.time()
    run_streaming(
        [VENV_PY, os.path.join(AITK_DIR, "run.py"), cfg_path],
        label=f"train {run_name}",
        cwd=AITK_DIR,
        env=train_env,
        on_line=on_train_line,
    )
    elapsed = int(time.time() - t0)
    print(f"=== Training Completed in {elapsed}s ===", flush=True)

    loss_points = sorted(loss_map.items())
    if len(loss_points) < 3:
        tb_points = read_tb_losses(out_dir)
        if len(tb_points) > len(loss_points):
            loss_points = tb_points

    csv_path, curve_path = write_loss_artifacts(loss_points, out_dir, int(job["save_every"]))

    samples_dir = os.path.join(out_dir, "samples")
    grid_path = os.path.join(out_dir, "comparison_grid.png")
    prompts_used = cfg["config"]["process"][0]["sample"]["prompts"]
    try:
        grid_ok = build_comparison_grid(samples_dir, grid_path, prompts=prompts_used)
    except Exception as exc:
        grid_ok = False
        print(f"Note: Could not build comparison_grid.png ({exc}).", flush=True)

    if not grid_ok:
        grid_path = None
        print("Note: No sample images found to build comparison_grid.png.", flush=True)
    else:
        print(f"Built step-by-step comparison grid: {grid_path}", flush=True)

    checkpoints = find_checkpoints(out_dir)
    if save_drive:
        backup_loras_to_drive(checkpoints, run_name)

    build_bundle_zip(
        out_dir=out_dir,
        run_name=run_name,
        checkpoints=checkpoints,
        download_all_checkpoints=bool(job.get("download_all_checkpoints", False)),
        save_drive=save_drive,
        extra_files=[grid_path, curve_path, csv_path, captions_summary_path, cfg_path],
    )


if __name__ == "__main__":
    main()
