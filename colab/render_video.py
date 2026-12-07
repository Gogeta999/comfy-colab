"""No-UI ComfyUI API render worker running inside Colab (invoked by cli/video.py)."""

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

DEFAULT_WAN22_NEG = (
    "\u8272\u8c03\u8273\u4e3d\uff0c\u8fc7\u66dd\uff0c\u9759\u6001\uff0c\u7ec6\u8282\u6a21\u7cca\u4e0d\u6e05\uff0c"
    "\u5b57\u5e55\uff0c\u98ce\u683c\uff0c\u4f5c\u54c1\uff0c\u753b\u4f5c\uff0c\u753b\u9762\uff0c\u9759\u6b62\uff0c"
    "\u6574\u4f53\u53d1\u7070\uff0c\u6700\u5dee\u8d28\u91cf\uff0c\u4f4e\u8d28\u91cf\uff0cJPEG\u538b\u7f29\u6b8b\u7559\uff0c"
    "\u4e11\u964b\u7684\uff0c\u6b8b\u7f3a\u7684\uff0c\u591a\u4f59\u7684\u624b\u6307\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u624b\u90e8\uff0c"
    "\u753b\u5f97\u4e0d\u597d\u7684\u8138\u90e8\uff0c\u7578\u5f62\u7684\uff0c\u6bc1\u5bb9\u7684\uff0c\u5f62\u6001\u7578\u5f62\u7684\u80a2\u4f53\uff0c"
    "\u624b\u6307\u878d\u5408\uff0c\u9759\u6b62\u4e0d\u52a8\u7684\u753b\u9762\uff0c\u6742\u4e71\u7684\u80cc\u666f\uff0c"
    "\u4e09\u6761\u817f\uff0c\u80cc\u666f\u4eba\u5f88\u591a\uff0c\u5012\u7740\u8d70"
)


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
        "If video-dl is still downloading via colab/download_video_models.py, wait for it to finish and flush Drive first."
    )


def calc_dimensions(image_path, req_w, req_h, step_mult, default_w=832, default_h=480, target_pixels=832 * 480):
    """Compute valid (width, height) aligned to step_mult."""
    def snap(val):
        return max(step_mult * 4, int(round(val / step_mult)) * step_mult)

    if req_w > 0 and req_h > 0:
        return snap(req_w), snap(req_h)

    if image_path and os.path.isfile(image_path):
        try:
            from PIL import Image

            with Image.open(image_path) as im:
                iw, ih = im.size
            if req_w > 0:
                return snap(req_w), snap(req_w * (ih / iw))
            if req_h > 0:
                return snap(req_h * (iw / ih)), snap(req_h)
            scale = (target_pixels / float(iw * ih)) ** 0.5
            return snap(iw * scale), snap(ih * scale)
        except Exception as exc:
            print(f"Note: PIL dimension probe failed ({exc}); using defaults.", flush=True)

    return snap(default_w), snap(default_h)


def build_save_video_inputs(save_info, video_ref, prefix):
    """Build SaveVideo inputs compatible with ComfyUI V3 DynamicCombo and older builds."""
    inputs = {"video": video_ref, "filename_prefix": prefix, "format": "mp4"}
    req = save_info.get("SaveVideo", {}).get("input", {}).get("required", {})
    codec_spec = req.get("codec")
    if isinstance(codec_spec, list) and codec_spec and isinstance(codec_spec[0], list):
        inputs["codec"] = "auto" if "auto" in codec_spec[0] else codec_spec[0][0]
    return inputs


def build_wan22_prompt(job, unets, clips, vaes, loras, save_info, image_path):
    """Build ComfyUI API prompt graph for Wan 2.2 14B I2V."""
    image_name = job.get("image_name")
    if not image_name:
        raise ValueError("Wan 2.2 I2V requires an input image (--image or --drive-image).")

    turbo = job.get("turbo", True)
    nsfw = job.get("nsfw", False)
    nsfw_strength = float(job.get("nsfw_strength", 0.85))
    lora_high_custom = job.get("lora_high")
    lora_low_custom = job.get("lora_low")
    steps = int(job.get("steps") or (4 if turbo else 20))
    split_step = max(1, min(steps - 1, int(job.get("split_step") or (steps // 2))))
    cfg = float(job.get("cfg") if job.get("cfg") is not None else (1.0 if turbo else 3.5))
    seed = int(job.get("seed") if job.get("seed") is not None else random.randint(1, 2**48 - 1))
    seconds = float(job.get("seconds", 5.0))
    length = max(5, (max(4, round(seconds * 16)) // 4) * 4 + 1)

    w, h = calc_dimensions(image_path, int(job.get("width", 0)), int(job.get("height", 0)), step_mult=16)

    unet_high = pick_model(unets, "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "Wan 2.2 High UNET")
    unet_low = pick_model(unets, "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "Wan 2.2 Low UNET")
    clip_name = pick_model(clips, "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "Wan 2.2 Text Encoder")
    vae_name = pick_model(vaes, "wan_2.1_vae.safetensors", "Wan 2.1 VAE")

    print(
        f"Job [wan22]: {w}x{h}, {length} frames (~{length/16:.1f}s @ 16fps), "
        f"steps={steps} (split={split_step}), cfg={cfg}, seed={seed}, turbo={turbo}, nsfw={nsfw}",
        flush=True,
    )

    graph = {
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "clip": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "wan", "device": "default"},
        },
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "unet_high": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_high, "weight_dtype": "default"},
        },
        "unet_low": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_low, "weight_dtype": "default"},
        },
    }

    high_ref = ["unet_high", 0]
    low_ref = ["unet_low", 0]

    if turbo:
        turbo_h = pick_model(loras, "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", "Wan2.2 High Turbo LoRA")
        turbo_l = pick_model(loras, "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", "Wan2.2 Low Turbo LoRA")
        graph["lora_turbo_h"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": high_ref, "lora_name": turbo_h, "strength_model": 1.0},
        }
        graph["lora_turbo_l"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": low_ref, "lora_name": turbo_l, "strength_model": 1.0},
        }
        high_ref = ["lora_turbo_h", 0]
        low_ref = ["lora_turbo_l", 0]

    high_extra = lora_high_custom or ("NSFW-22-H-e8.safetensors" if nsfw else None)
    low_extra = lora_low_custom or ("NSFW-22-L-e8.safetensors" if nsfw else None)
    if high_extra:
        lh = pick_model(loras, high_extra, "High LoRA")
        print(f"  + High LoRA: {lh} (strength={nsfw_strength})", flush=True)
        graph["lora_extra_h"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": high_ref, "lora_name": lh, "strength_model": nsfw_strength},
        }
        high_ref = ["lora_extra_h", 0]
    if low_extra:
        ll = pick_model(loras, low_extra, "Low LoRA")
        print(f"  + Low LoRA:  {ll} (strength={nsfw_strength})", flush=True)
        graph["lora_extra_l"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": low_ref, "lora_name": ll, "strength_model": nsfw_strength},
        }
        low_ref = ["lora_extra_l", 0]

    graph["samp_high"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": high_ref, "shift": 5.0}}
    graph["samp_low"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": low_ref, "shift": 5.0}}
    graph["pos"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": job["prompt"]}}
    graph["neg"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"clip": ["clip", 0], "text": job.get("negative_prompt") or DEFAULT_WAN22_NEG},
    }
    graph["i2v"] = {
        "class_type": "WanImageToVideo",
        "inputs": {
            "positive": ["pos", 0],
            "negative": ["neg", 0],
            "vae": ["vae", 0],
            "start_image": ["img", 0],
            "width": w,
            "height": h,
            "length": length,
            "batch_size": 1,
        },
    }
    graph["k_high"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": ["samp_high", 0],
            "add_noise": "enable",
            "noise_seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["i2v", 0],
            "negative": ["i2v", 1],
            "latent_image": ["i2v", 2],
            "start_at_step": 0,
            "end_at_step": split_step,
            "return_with_leftover_noise": "enable",
        },
    }
    graph["k_low"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": ["samp_low", 0],
            "add_noise": "disable",
            "noise_seed": 0,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["i2v", 0],
            "negative": ["i2v", 1],
            "latent_image": ["k_high", 0],
            "start_at_step": split_step,
            "end_at_step": steps,
            "return_with_leftover_noise": "disable",
        },
    }
    graph["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["k_low", 0], "vae": ["vae", 0]}}
    graph["mkvid"] = {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "fps": 16.0}}
    graph["save"] = {
        "class_type": "SaveVideo",
        "inputs": build_save_video_inputs(save_info, ["mkvid", 0], "video/cli_wan22"),
    }
    return graph


def build_minimax_prompt(job, unets, clips, vaes, loras, save_info, image_path):
    """Build ComfyUI API prompt graph for MiniMax H3 (T2V / I2V + stereo audio)."""
    try:
        api_json("/object_info/MiniMaxH3ImageToVideo", timeout=10)
    except Exception as exc:
        raise RuntimeError(
            "MiniMaxH3ImageToVideo node not found in ComfyUI. "
            "Run `colab exec -s vid-gpu --env UPDATE_COMFY=1 --timeout 0 -f colab/server.py` to update ComfyUI."
        ) from exc

    turbo = job.get("turbo", True)
    nsfw = bool(job.get("nsfw", False))
    nsfw_strength = float(job.get("nsfw_strength", 0.85))
    minimax_steps = int(job.get("minimax_steps") or 8)
    steps = int(job.get("steps") or (minimax_steps if turbo else 20))
    seed = int(job.get("seed") if job.get("seed") is not None else random.randint(1, 2**48 - 1))
    seconds = float(job.get("seconds", 5.0))
    raw_frames = max(5, round(seconds * 24))
    length = raw_frames + (5 - (raw_frames % 17)) % 17

    w, h = calc_dimensions(
        image_path,
        int(job.get("width", 0)),
        int(job.get("height", 0)),
        step_mult=32,
        default_w=832,
        default_h=480,
        target_pixels=832 * 480,
    )

    try:
        unet_name = pick_model(unets, "minimax_h3_fl2va_pruned_w6a8.safetensors", "MiniMax H3 UNET")
    except RuntimeError:
        unet_name = pick_model(unets, "minimax_h3_fl2va_pruned", "MiniMax H3 UNET")

    clip_name = pick_model(clips, "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "MiniMax H3 Text Encoder")
    v_vae_name = pick_model(vaes, "minimax_h3_video_vae_int8_convrot.safetensors", "MiniMax H3 Video VAE")
    a_vae_name = pick_model(vaes, "minimax_h3_audio_vae_fp32.safetensors", "MiniMax H3 Audio VAE")

    print(
        f"Job [minimax]: {w}x{h}, {length} frames (~{length/24:.1f}s @ 24fps), "
        f"steps={steps}, seed={seed}, turbo={turbo}, nsfw={nsfw}, image={job.get('image_name') or 'none (T2V)'}",
        flush=True,
    )

    graph = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"}},
        "v_vae": {"class_type": "VAELoader", "inputs": {"vae_name": v_vae_name}},
        "a_vae": {"class_type": "VAELoader", "inputs": {"vae_name": a_vae_name}},
    }

    model_ref = ["unet", 0]
    if turbo:
        if minimax_steps <= 4:
            t_lora = pick_model(loras, "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors", "MiniMax 4-step LoRA")
        else:
            t_lora = pick_model(loras, "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "MiniMax 8-step LoRA")
        graph["lora_turbo"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": t_lora, "strength_model": 1.0},
        }
        model_ref = ["lora_turbo", 0]

    extra_lora = job.get("lora_high") or ("M3_Unlocked_V3.2_B.safetensors" if nsfw else None)
    if extra_lora:
        ml = pick_model(loras, extra_lora, "MiniMax NSFW LoRA")
        print(f"  + MiniMax LoRA: {ml} (strength={nsfw_strength})", flush=True)
        graph["lora_nsfw"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": ml, "strength_model": nsfw_strength},
        }
        model_ref = ["lora_nsfw", 0]

    h3_inputs = {
        "clip": ["clip", 0],
        "vae": ["v_vae", 0],
        "prompt": job["prompt"],
        "width": w,
        "height": h,
        "length": length,
    }
    if job.get("image_name"):
        graph["img"] = {"class_type": "LoadImage", "inputs": {"image": job["image_name"]}}
        h3_inputs["first_frame"] = ["img", 0]

    graph["h3"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": h3_inputs}
    graph["noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    graph["guider"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["h3", 0]}}
    graph["sampler"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}}
    graph["sigmas"] = {
        "class_type": "BasicScheduler",
        "inputs": {"model": model_ref, "scheduler": "simple", "steps": steps, "denoise": 1.0},
    }
    graph["sca"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["noise", 0],
            "guider": ["guider", 0],
            "sampler": ["sampler", 0],
            "sigmas": ["sigmas", 0],
            "latent_image": ["h3", 1],
        },
    }
    graph["v_dec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sca", 0], "vae": ["v_vae", 0]}}
    graph["a_dec"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sca", 0], "vae": ["a_vae", 0]}}
    graph["mkvid"] = {
        "class_type": "CreateVideo",
        "inputs": {"images": ["v_dec", 0], "audio": ["a_dec", 0], "fps": 24.0},
    }
    graph["save"] = {
        "class_type": "SaveVideo",
        "inputs": build_save_video_inputs(save_info, ["mkvid", 0], "video/cli_minimax"),
    }
    return graph


def find_saved_video(entry):
    """Locate saved video file path from ComfyUI /history/<prompt_id> entry."""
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
        print("ERROR: Missing JOB_B64 env var. Invoke this script via cli/video.py.", file=sys.stderr)
        sys.exit(1)

    job = json.loads(base64.b64decode(raw_b64).decode("utf-8"))

    try:
        api_json("/system_stats", timeout=5)
    except Exception as exc:
        print(
            "ERROR: ComfyUI no-UI server is not reachable on http://127.0.0.1:8188.\n"
            "Start it first with:\n"
            "  colab exec -s vid-gpu --timeout 0 -f colab/server.py",
            file=sys.stderr,
        )
        sys.exit(1)

    input_dir = os.path.join(COMFY_DIR, "input")
    os.makedirs(input_dir, exist_ok=True)

    drive_image = job.get("drive_image")
    if drive_image:
        src_img = os.path.join(AI_MODEL_DIR, drive_image.lstrip("/\\"))
        if not os.path.isfile(src_img):
            raise FileNotFoundError(f"Drive image not found: {src_img}")
        img_name = os.path.basename(src_img)
        shutil.copy2(src_img, os.path.join(input_dir, img_name))
        job["image_name"] = img_name

    image_path = os.path.join(input_dir, job["image_name"]) if job.get("image_name") else None
    if image_path and not os.path.isfile(image_path):
        raise FileNotFoundError(f"Uploaded input image not found: {image_path}")

    unets = extract_choices(api_json("/object_info/UNETLoader"), "UNETLoader", "unet_name")
    clips = extract_choices(api_json("/object_info/CLIPLoader"), "CLIPLoader", "clip_name")
    vaes = extract_choices(api_json("/object_info/VAELoader"), "VAELoader", "vae_name")
    loras = extract_choices(api_json("/object_info/LoraLoaderModelOnly"), "LoraLoaderModelOnly", "lora_name")
    save_info = api_json("/object_info/SaveVideo")

    mode = job.get("mode", "wan22")
    if mode == "wan22":
        graph = build_wan22_prompt(job, unets, clips, vaes, loras, save_info, image_path)
    elif mode == "minimax":
        graph = build_minimax_prompt(job, unets, clips, vaes, loras, save_info, image_path)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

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
        time.sleep(3)

    src_video = find_saved_video(entry)
    if not src_video:
        raise RuntimeError(f"Render finished but no output video file found in history: {json.dumps(entry.get('outputs', {}))}")

    ext = os.path.splitext(src_video)[1] or ".mp4"
    remote_out = f"/content/last_video{ext}"
    shutil.copy2(src_video, remote_out)
    size_mb = os.path.getsize(remote_out) / (1024 * 1024)
    print(f"Render complete in {int(time.time() - t0)}s ({size_mb:.2f} MB).", flush=True)

    if job.get("save_drive"):
        drive_out_dir = os.path.join(AI_MODEL_DIR, "outputs", "videos")
        os.makedirs(drive_out_dir, exist_ok=True)
        drive_dest = os.path.join(drive_out_dir, os.path.basename(src_video))
        shutil.copy2(src_video, drive_dest)
        os.sync()
        print(f"Saved copy to Drive: {drive_dest}", flush=True)

    print(f"OUTPUT_REMOTE={remote_out}", flush=True)


if __name__ == "__main__":
    main()
