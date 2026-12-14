"""No-UI ComfyUI API renderer for Illustrious/SDXL manga pages and panels."""

import base64
import json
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

DEFAULT_CHECKPOINT = "Manga-Vision-IL-V1.safetensors"
DEFAULT_WIDTH = 896
DEFAULT_HEIGHT = 1152
DEFAULT_STEPS = 26
DEFAULT_CFG = 5.5
DEFAULT_SAMPLER = "euler_ancestral"
DEFAULT_SCHEDULER = "normal"
DEFAULT_CLIP_SKIP = -2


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
    norm_needle = str(needle).replace("\\", "/").strip().lower()
    if not norm_needle:
        raise RuntimeError(f"Empty {label} name requested.")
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
        "Ensure the model exists in Drive AI_Model/ and restart colab/server.py if newly added."
    )


def snap8(val, fallback):
    """Clamp dimension to >= 256 and snap to nearest multiple of 8 for SDXL/Illustrious."""
    raw = int(val or fallback)
    return max(256, int(round(raw / 8.0)) * 8)


def build_manga_graph(job, ckpt_name, resolved_loras=None):
    """Build an Illustrious/SDXL ComfyUI prompt graph (txt2img or img2img)."""
    width = snap8(job.get("width"), DEFAULT_WIDTH)
    height = snap8(job.get("height"), DEFAULT_HEIGHT)
    steps = max(1, int(job.get("steps") or DEFAULT_STEPS))
    cfg = float(job.get("cfg") if job.get("cfg") is not None else DEFAULT_CFG)
    sampler = str(job.get("sampler") or DEFAULT_SAMPLER).strip() or DEFAULT_SAMPLER
    scheduler = str(job.get("scheduler") or DEFAULT_SCHEDULER).strip() or DEFAULT_SCHEDULER
    clip_skip = int(job.get("clip_skip") if job.get("clip_skip") is not None else DEFAULT_CLIP_SKIP)
    if clip_skip > -1:
        clip_skip = -1
    seed = int(job["seed"]) if job.get("seed") is not None else random.randint(1, 2**48 - 1)

    init_image = str(job.get("init_image") or "").strip()
    if init_image:
        denoise = float(job.get("denoise") if job.get("denoise") is not None else 0.65)
    else:
        denoise = float(job.get("denoise") if job.get("denoise") is not None else 1.0)
    denoise = max(0.05, min(1.0, denoise))

    graph = {
        "ckpt": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ckpt_name},
        },
        "clip_skip": {
            "class_type": "CLIPSetLastLayer",
            "inputs": {"clip": ["ckpt", 1], "stop_at_clip_layer": clip_skip},
        },
    }

    model_ref = ["ckpt", 0]
    clip_ref = ["clip_skip", 0]
    vae_ref = ["ckpt", 2]

    for idx, entry in enumerate(resolved_loras or [], 1):
        lora_name = entry["name"]
        strength_model = float(entry.get("strength", 0.8))
        strength_clip = float(entry.get("strength_clip", strength_model))
        node_id = f"lora_{idx}"
        graph[node_id] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": lora_name,
                "strength_model": strength_model,
                "strength_clip": strength_clip,
            },
        }
        model_ref = [node_id, 0]
        clip_ref = [node_id, 1]

    graph["pos"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": str(job.get("prompt") or ""), "clip": clip_ref},
    }
    graph["neg"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": str(job.get("negative_prompt") or ""), "clip": clip_ref},
    }

    if init_image:
        graph["init_img"] = {
            "class_type": "LoadImage",
            "inputs": {"image": init_image},
        }
        graph["vae_enc"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["init_img", 0], "vae": vae_ref},
        }
        latent_ref = ["vae_enc", 0]
    else:
        graph["latent"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }
        latent_ref = ["latent", 0]

    graph["ks"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler,
            "scheduler": scheduler,
            "positive": ["pos", 0],
            "negative": ["neg", 0],
            "latent_image": latent_ref,
            "denoise": denoise,
        },
    }
    graph["dec"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["ks", 0], "vae": vae_ref},
    }
    graph["save"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": ["dec", 0],
            "filename_prefix": str(job.get("filename_prefix") or "manga_render"),
        },
    }
    return graph, seed, width, height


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
        print("ERROR: Missing JOB_B64 env var. Invoke this script via cli/manga.py.", file=sys.stderr)
        sys.exit(1)

    job = json.loads(base64.b64decode(raw_b64).decode("utf-8"))

    try:
        api_json("/system_stats", timeout=5)
    except Exception:
        print(
            "ERROR: ComfyUI no-UI server is not reachable on http://127.0.0.1:8188.\n"
            "Start it first with:\n"
            "  colab exec -s vid-gpu --env PRELOAD=manga --timeout 0 -f colab/server.py",
            file=sys.stderr,
        )
        sys.exit(1)

    input_dir = os.path.join(COMFY_DIR, "input")
    os.makedirs(input_dir, exist_ok=True)
    init_image = str(job.get("init_image") or "").strip()
    if init_image:
        init_path = os.path.join(input_dir, init_image)
        if not os.path.isfile(init_path):
            raise FileNotFoundError(f"Uploaded init image not found: {init_path}")

    ckpts = extract_choices(api_json("/object_info/CheckpointLoaderSimple"), "CheckpointLoaderSimple", "ckpt_name")
    loras_available = extract_choices(api_json("/object_info/LoraLoader"), "LoraLoader", "lora_name")

    req_ckpt = str(job.get("checkpoint") or DEFAULT_CHECKPOINT).strip() or DEFAULT_CHECKPOINT
    ckpt_name = pick_model(ckpts, req_ckpt, "Manga Checkpoint")

    resolved_loras = []
    for idx, entry in enumerate(job.get("loras") or [], 1):
        if isinstance(entry, str):
            raw_name, strength, strength_clip = entry, 0.8, 0.8
        else:
            if entry.get("enabled", True) is False:
                continue
            raw_name = str(entry.get("name") or "").strip()
            strength = float(entry.get("strength", 0.8))
            strength_clip = float(entry.get("strength_clip", strength))
        if not raw_name:
            continue
        picked = pick_model(loras_available, raw_name, f"Manga LoRA #{idx}")
        resolved_loras.append({"name": picked, "strength": strength, "strength_clip": strength_clip})

    graph, seed, width, height = build_manga_graph(job, ckpt_name, resolved_loras)
    mode_tag = "I2I" if init_image else "T2I"
    print(
        f"Job [manga {mode_tag}]: ckpt={ckpt_name}, {width}x{height}, "
        f"steps={graph['ks']['inputs']['steps']}, cfg={graph['ks']['inputs']['cfg']}, "
        f"sampler={graph['ks']['inputs']['sampler_name']}/{graph['ks']['inputs']['scheduler']}, "
        f"seed={seed}",
        flush=True,
    )
    for idx, item in enumerate(resolved_loras, 1):
        print(f"  + LoRA #{idx}: {item['name']} (strength={item['strength']})", flush=True)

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
        time.sleep(1.5)

    src_img = find_saved_image(entry)
    if not src_img:
        raise RuntimeError(f"Render finished but no image output found: {json.dumps(entry.get('outputs', {}))}")

    ext = os.path.splitext(src_img)[1] or ".png"
    remote_out = f"/content/last_manga{ext}"
    shutil.copy2(src_img, remote_out)
    size_mb = os.path.getsize(remote_out) / (1024 * 1024)
    print(f"Render complete in {int(time.time() - t0)}s ({size_mb:.2f} MB).", flush=True)

    if job.get("save_drive"):
        drive_out_dir = os.path.join(AI_MODEL_DIR, "outputs", "manga")
        os.makedirs(drive_out_dir, exist_ok=True)
        drive_dest = os.path.join(drive_out_dir, os.path.basename(src_img))
        shutil.copy2(src_img, drive_dest)
        os.sync()
        print(f"Saved copy to Drive: {drive_dest}", flush=True)

    print(f"SEED_USED={seed}", flush=True)
    print(f"OUTPUT_REMOTE={remote_out}", flush=True)


if __name__ == "__main__":
    main()
