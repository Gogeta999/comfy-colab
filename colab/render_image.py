"""No-UI ComfyUI API renderer for Qwen-Image-2.1 Uncensored Omni (T2I & I2I Edit)."""

import base64
import json
import math
import os
import random
import shutil
import sys
import time
import urllib.error
import urllib.request

COMFY_URL = "http://127.0.0.1:8188"
COMFY_DIR = "/content/ComfyUI"
AI_MODEL_DIR = "/content/drive/MyDrive/AI_Model"
COMFY_LOG = "/content/comfyui.log"


def api_json(path, payload=None, timeout=30):
    """Send GET or POST JSON request to local ComfyUI API."""
    url = f"{COMFY_URL}{path}"
    if payload is None:
        req = urllib.request.Request(url)
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI HTTP {exc.code} on {path}: {body}") from exc


def extract_choices(node_info, node_name, input_name=None):
    """Extract dropdown options from /object_info/<node_name>."""
    req = node_info[node_name]["input"].get("required", {})
    items = [req[input_name]] if input_name and input_name in req else list(req.values())
    for spec in items:
        if isinstance(spec, list) and spec:
            if isinstance(spec[0], list):
                return spec[0]
            if len(spec) >= 2 and isinstance(spec[1], dict) and "options" in spec[1]:
                return spec[1]["options"]
    return []


def pick_model(choices, needle, label):
    """Match a model filename regardless of Windows/POSIX subfolder separators."""
    norm_needle = needle.replace("\\", "/").lower()
    for c in choices:
        norm_c = str(c).replace("\\", "/").lower()
        if norm_c == norm_needle or norm_c.endswith("/" + norm_needle):
            return c
    for c in choices:
        if norm_needle in str(c).replace("\\", "/").lower():
            return c
    raise RuntimeError(
        f"Missing {label}: '{needle}' not found in ComfyUI.\n"
        f"Available ({len(choices)}): {choices}\n"
        "Run colab/download_qwen21.py first if not downloaded yet."
    )


def calc_flux_dims(image_paths, req_w, req_h, resolution):
    """Compute (w, h) multiple of 32 matching official Qwen-Image-2.1 aspect formula."""
    def snap32(val):
        return max(256, int(round(val / 32.0)) * 32)

    if req_w > 0 and req_h > 0:
        return snap32(req_w), snap32(req_h)

    if image_paths:
        try:
            from PIL import Image

            with Image.open(image_paths[0]) as im:
                iw, ih = im.size
            ratio = min(4.0, max(0.25, iw / float(ih)))
            target = float(resolution * resolution)
            w = max(256, 32 * round(math.sqrt(target * ratio) / 32.0))
            h = max(256, 32 * round(math.sqrt(target / ratio) / 32.0))
            return int(w), int(h)
        except Exception as exc:
            print(f"Note: PIL dimension probe failed ({exc}); using {resolution}x{resolution}.", flush=True)

    return snap32(resolution), snap32(resolution)


def find_saved_image(entry):
    """Locate saved image file path from ComfyUI /history/<prompt_id> entry."""
    outputs = entry.get("outputs", {})
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for val in node_out.values():
            if not isinstance(val, list):
                continue
            for item in val:
                if isinstance(item, dict) and item.get("filename"):
                    sub = item.get("subfolder", "")
                    ftype = item.get("type", "output")
                    base = os.path.join(COMFY_DIR, ftype)
                    cand = os.path.join(base, sub, item["filename"]) if sub else os.path.join(base, item["filename"])
                    if os.path.isfile(cand):
                        return cand
    return None


def main():
    raw_b64 = os.environ.get("JOB_B64", "")
    if not raw_b64:
        print("ERROR: Missing JOB_B64 env var. Invoke this script via cli/image.py.", file=sys.stderr)
        sys.exit(1)

    job = json.loads(base64.b64decode(raw_b64).decode("utf-8"))

    try:
        api_json("/system_stats", timeout=5)
    except Exception:
        print(
            "ERROR: ComfyUI no-UI server is not reachable on http://127.0.0.1:8188.\n"
            "Start it first with:\n"
            "  colab exec -s vid-gpu --timeout 0 -f colab/server.py",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        api_json("/object_info/TextEncodeQwenImage21", timeout=10)
    except Exception as exc:
        raise RuntimeError(
            "TextEncodeQwenImage21 node not found in ComfyUI. "
            "Run `colab exec -s vid-gpu --env UPDATE_COMFY=1 --timeout 0 -f colab/server.py`."
        ) from exc

    input_dir = os.path.join(COMFY_DIR, "input")
    os.makedirs(input_dir, exist_ok=True)

    image_names = list(job.get("image_names") or [])
    for d_img in (job.get("drive_images") or []):
        src = os.path.join(AI_MODEL_DIR, d_img.lstrip("/\\"))
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Drive image not found: {src}")
        bname = os.path.basename(src)
        shutil.copy2(src, os.path.join(input_dir, bname))
        image_names.append(bname)

    image_paths = []
    for name in image_names:
        p = os.path.join(input_dir, name)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Uploaded input image not found: {p}")
        image_paths.append(p)

    unets = extract_choices(api_json("/object_info/UNETLoader"), "UNETLoader", "unet_name")
    clips = extract_choices(api_json("/object_info/CLIPLoader"), "CLIPLoader", "clip_name")
    vaes = extract_choices(api_json("/object_info/VAELoader"), "VAELoader", "vae_name")
    loras = extract_choices(api_json("/object_info/LoraLoaderModelOnly"), "LoraLoaderModelOnly", "lora_name")

    try:
        unet_name = pick_model(unets, "qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors", "Qwen2.1 UNET")
    except RuntimeError:
        unet_name = pick_model(unets, "qwen-image-2.1-step90000", "Qwen2.1 UNET")

    try:
        clip_name = pick_model(clips, "qwen3vl_8b_int8_convrot.safetensors", "Qwen3-VL CLIP")
    except RuntimeError:
        clip_name = pick_model(clips, "qwen3vl_8b", "Qwen3-VL CLIP")

    vae_name = pick_model(vaes, "qwen_image_2.1_vae_bf16.safetensors", "Qwen2.1 VAE")

    turbo = bool(job.get("turbo", True))
    steps = int(job.get("steps") or (8 if turbo else 35))
    cfg = float(job.get("cfg") if job.get("cfg") is not None else (1.0 if turbo else 5.0))
    resolution = int(job.get("resolution") or 1024)
    req_w = int(job.get("width") or 0)
    req_h = int(job.get("height") or 0)
    seed = int(job.get("seed") if job.get("seed") is not None else random.randint(1, 2**48 - 1))

    w, h = calc_flux_dims(image_paths, req_w, req_h, resolution)
    mode_tag = f"I2I ({len(image_names)} ref)" if image_names else "T2I"
    print(
        f"Job [qwen21 {mode_tag}]: {w}x{h}, steps={steps}, cfg={cfg}, seed={seed}, turbo={turbo}",
        flush=True,
    )

    graph = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
    }

    model_ref = ["unet", 0]
    if turbo:
        if steps <= 4:
            lora_name = pick_model(loras, "chatrlabs-omni-turbo-4step-fp32.safetensors", "Qwen2.1 4-step LoRA")
        else:
            lora_name = pick_model(loras, "chatrlabs-omni-turbo-8step-fp32.safetensors", "Qwen2.1 8-step LoRA")
        print(f"  + Turbo LoRA: {lora_name}", flush=True)
        graph["lora_turbo"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": lora_name, "strength_model": 1.0},
        }
        model_ref = ["lora_turbo", 0]

    for idx, entry in enumerate(job.get("loras") or [], 1):
        if isinstance(entry, str):
            raw_name, strength = entry, 0.9
        else:
            raw_name = str(entry.get("name", "")).strip()
            strength = float(entry.get("strength", 0.9))
        if not raw_name:
            continue
        custom_lora = pick_model(loras, raw_name, f"Custom LoRA #{idx}")
        node_id = f"lora_custom_{idx}"
        print(f"  + Custom LoRA #{idx}: {custom_lora} (strength={strength})", flush=True)
        graph[node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": custom_lora, "strength_model": strength},
        }
        model_ref = [node_id, 0]

    graph["cache"] = {
        "class_type": "QwenImage21Cache",
        "inputs": {"model": model_ref, "device": "auto", "dtype": "default"},
    }
    graph["ms_flux"] = {
        "class_type": "ModelSamplingFlux",
        "inputs": {
            "model": ["cache", 0],
            "max_shift": 0.6935483870967742,
            "base_shift": 0.5,
            "width": w,
            "height": h,
        },
    }

    te_inputs = {
        "clip": ["clip", 0],
        "prompt": job["prompt"],
        "negative_prompt": job.get("negative_prompt") or "",
        "resolution": resolution,
    }
    if image_names:
        te_inputs["vae"] = ["vae", 0]
        for idx, img_name in enumerate(image_names, 1):
            load_id = f"img_{idx}"
            join_id = f"join_{idx}"
            graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
            graph[join_id] = {
                "class_type": "JoinImageWithAlpha",
                "inputs": {"image": [load_id, 0], "alpha": [load_id, 1]},
            }
            te_inputs[f"images.image_{idx}"] = [join_id, 0]

    graph["te"] = {"class_type": "TextEncodeQwenImage21", "inputs": te_inputs}

    if image_names and req_w == 0 and req_h == 0:
        latent_ref = ["te", 2]
    else:
        graph["empty"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": w, "height": h, "batch_size": 1},
        }
        latent_ref = ["empty", 0]

    graph["ks"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["ms_flux", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["te", 0],
            "negative": ["te", 1],
            "latent_image": latent_ref,
            "denoise": 1.0,
        },
    }
    graph["dec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}}
    graph["save"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["dec", 0], "filename_prefix": "cli_qwen21"},
    }

    submit = api_json("/prompt", payload={"prompt": graph})
    prompt_id = submit["prompt_id"]
    print(f"Submitted prompt_id={prompt_id}; rendering...", flush=True)

    t0 = time.time()
    last_log = 0.0
    while True:
        hist = api_json(f"/history/{prompt_id}", timeout=15)
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                print(f"ERROR: ComfyUI execution failed:\n{json.dumps(status, indent=2)}", file=sys.stderr)
                if os.path.isfile(COMFY_LOG):
                    with open(COMFY_LOG, "r", encoding="utf-8", errors="replace") as fh:
                        print("Log tail:\n" + "".join(fh.readlines()[-40:]), file=sys.stderr)
                sys.exit(1)
            break

        now = time.time()
        if now - last_log >= 5.0:
            q = api_json("/queue", timeout=10)
            running = len(q.get("queue_running", []))
            pending = len(q.get("queue_pending", []))
            print(f"  [rendering... {int(now - t0)}s elapsed | running={running} pending={pending}]", flush=True)
            last_log = now
        time.sleep(2)

    src_img = find_saved_image(entry)
    if not src_img:
        raise RuntimeError(f"Render finished but no image output found: {json.dumps(entry.get('outputs', {}))}")

    ext = os.path.splitext(src_img)[1] or ".png"
    remote_out = f"/content/last_image{ext}"
    shutil.copy2(src_img, remote_out)
    size_mb = os.path.getsize(remote_out) / (1024 * 1024)
    print(f"Render complete in {int(time.time() - t0)}s ({size_mb:.2f} MB).", flush=True)

    if job.get("save_drive"):
        drive_out_dir = os.path.join(AI_MODEL_DIR, "outputs", "images")
        os.makedirs(drive_out_dir, exist_ok=True)
        drive_dest = os.path.join(drive_out_dir, os.path.basename(src_img))
        shutil.copy2(src_img, drive_dest)
        os.sync()
        print(f"Saved copy to Drive: {drive_dest}", flush=True)

    print(f"SEED_USED={seed}", flush=True)
    print(f"OUTPUT_REMOTE={remote_out}", flush=True)


if __name__ == "__main__":
    main()
