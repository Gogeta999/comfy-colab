"""Local Windows CLI to run Qwen-Image-2.1 Uncensored Omni (T2I / I2I Edit / Batch) via no-UI Colab."""

import argparse
import base64
import datetime
import json
import os
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from notify import notify

REMOTE_WORKER = os.path.join(REPO_ROOT, "colab", "render_image.py")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "images")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_args():
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(
        description="Run Qwen-Image-2.1 Uncensored Omni (T2I, precision I2I edit, or batch folder/list) via no-UI Colab ComfyUI."
    )
    p.add_argument("-s", "--session", default="vid-gpu", help="Colab session name (default: vid-gpu)")
    p.add_argument("-p", "--prompt", default="", help="Prompt or edit instruction (Chinese or English)")
    p.add_argument("--negative", default="", help="Optional negative prompt")
    p.add_argument(
        "-i",
        "--image",
        action="append",
        default=[],
        help="Local reference image path for editing (repeat for multi-image edit)",
    )
    p.add_argument(
        "--drive-image",
        action="append",
        default=[],
        help="Image relative to Drive AI_Model/ (repeat for multi-image)",
    )
    p.add_argument(
        "--input-dir",
        default="",
        help="Process all images in a folder sequentially (e.g. assets)",
    )
    p.add_argument(
        "--list",
        default="",
        help="Text file listing images (one path per line, or 'path | custom prompt')",
    )
    p.add_argument("--count", type=int, default=1, help="Number of variations per item/prompt (default: 1)")
    p.add_argument(
        "--done-dir",
        default="",
        help="Move completed inputs here (default: <input-dir>_finished for --input-dir)",
    )
    p.add_argument(
        "--keep-input",
        action="store_true",
        help="Keep completed inputs in --input-dir instead of moving to _finished",
    )
    p.add_argument("--stop-on-error", action="store_true", help="Abort batch immediately on first failure")
    p.add_argument("--steps", type=int, default=8, help="Sampling steps: 8 or 4 w/ turbo, or 35 w/ --no-turbo (default: 8)")
    p.add_argument("--cfg", type=float, default=None, help="CFG scale (default: 1.0 w/ turbo, 5.0 w/ --no-turbo)")
    p.add_argument("--no-turbo", action="store_true", help="Disable Turbo LoRA (default 35 steps, CFG 5.0)")
    p.add_argument("--resolution", type=int, default=1024, help="Target size scale multiple of 32 (default: 1024)")
    p.add_argument("--width", type=int, default=0, help="Explicit output width (0 = auto)")
    p.add_argument("--height", type=int, default=0, help="Explicit output height (0 = auto)")
    p.add_argument("--seed", type=int, default=None, help="Random seed (with --count > 1 uses seed, seed+1, ...)")
    p.add_argument(
        "--lora",
        action="append",
        default=[],
        help="Custom LoRA filename in Drive/ComfyUI or local .safetensors path (optional ':strength' suffix, repeatable)",
    )
    p.add_argument(
        "--lora-strength",
        type=float,
        default=0.9,
        help="Default strength for --lora when no ':strength' suffix is given (default: 0.9)",
    )
    p.add_argument("--save-drive", action="store_true", help="Also copy PNG to Drive AI_Model/outputs/images/ (off by default)")
    p.add_argument("--no-notify", action="store_true", help="Disable Windows desktop notification/sound on finish")
    p.add_argument("-o", "--out", default="", help="Output file path (single) or output directory (batch/--count > 1)")
    return p.parse_args()


def collect_batch_items(args):
    """Collect (local_image_path, prompt) pairs from --input-dir or --list."""
    items = []
    if args.input_dir:
        in_dir = os.path.abspath(args.input_dir)
        if not os.path.isdir(in_dir):
            raise FileNotFoundError(f"Input directory not found: {in_dir}")
        for entry in sorted(os.listdir(in_dir), key=str.lower):
            if entry.startswith("."):
                continue
            full = os.path.join(in_dir, entry)
            if os.path.isfile(full) and os.path.splitext(entry)[1].lower() in IMAGE_EXTS:
                items.append((full, args.prompt.strip()))
        if not items:
            raise RuntimeError(f"No image files ({', '.join(sorted(IMAGE_EXTS))}) found in {in_dir}")
        return items

    list_path = os.path.abspath(args.list)
    if not os.path.isfile(list_path):
        raise FileNotFoundError(f"List file not found: {list_path}")
    list_dir = os.path.dirname(list_path)

    with open(list_path, "r", encoding="utf-8-sig") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                raw_img, raw_prompt = line.split("|", 1)
                prompt = raw_prompt.strip() or args.prompt.strip()
            else:
                raw_img = line
                prompt = args.prompt.strip()

            img_clean = raw_img.strip().strip('"').strip("'")
            if os.path.isfile(img_clean):
                resolved = os.path.abspath(img_clean)
            else:
                cand = os.path.abspath(os.path.join(list_dir, img_clean))
                if not os.path.isfile(cand):
                    raise FileNotFoundError(f"List line {lineno}: image not found: {img_clean}")
                resolved = cand
            items.append((resolved, prompt))

    if not items:
        raise RuntimeError(f"List file has no entries: {list_path}")
    return items


def upload_local_images(session, local_paths, utf8_env):
    """Upload one or more local images to ComfyUI input/ on Colab and return remote basenames."""
    image_names = []
    stamp = datetime.datetime.now().strftime("%H%M%S_%f")[:11]
    for idx, img_arg in enumerate(local_paths, 1):
        local_img = os.path.abspath(img_arg)
        if not os.path.isfile(local_img):
            raise FileNotFoundError(f"Input image not found: {local_img}")
        ext = os.path.splitext(local_img)[1] or ".png"
        rname = f"cli_qwen_{stamp}_{idx}{ext}"
        remote_img = f"/content/ComfyUI/input/{rname}"
        print(f"Uploading {local_img} -> {session}:{remote_img} ...", flush=True)
        subprocess.run(["colab", "upload", "-s", session, local_img, remote_img], check=True, env=utf8_env)
        image_names.append(rname)
    return image_names


def parse_lora_specs(raw_specs, default_strength=0.9):
    """Parse --lora values with optional ':strength' suffix without breaking Windows drive colons."""
    parsed = []
    for raw in raw_specs or []:
        spec = str(raw).strip()
        if not spec:
            continue
        strength = float(default_strength)
        name_part = spec
        if ":" in spec:
            left, right = spec.rsplit(":", 1)
            if len(left) > 1:
                try:
                    strength = float(right)
                    name_part = left
                except ValueError:
                    pass
        parsed.append((name_part, strength))
    return parsed


def prepare_loras(session, raw_specs, default_strength, utf8_env):
    """Upload local LoRA files if needed and build remote LoRA descriptor list."""
    prepared = []
    for name_part, strength in parse_lora_specs(raw_specs, default_strength):
        if os.path.isfile(name_part):
            abs_lora = os.path.abspath(name_part)
            bname = os.path.basename(abs_lora)
            remote_lora = f"/content/ComfyUI/models/loras/{bname}"
            print(f"Uploading local LoRA {abs_lora} -> {session}:{remote_lora} ...", flush=True)
            subprocess.run(["colab", "upload", "-s", session, abs_lora, remote_lora], check=True, env=utf8_env)
            prepared.append({"name": bname, "strength": strength})
        else:
            prepared.append({"name": name_part, "strength": strength})
    return prepared


def render_uploaded(args, utf8_env, image_names, drive_images, prompt, seed, out_file_or_dir, stem, loras=None):
    """Submit a single render job and download resulting image locally."""
    steps = args.steps
    if args.no_turbo and steps == 8:
        steps = 35

    job = {
        "prompt": prompt,
        "negative_prompt": args.negative,
        "image_names": image_names,
        "drive_images": drive_images,
        "steps": steps,
        "cfg": args.cfg,
        "turbo": not args.no_turbo,
        "loras": list(loras or []),
        "resolution": args.resolution,
        "width": args.width,
        "height": args.height,
        "seed": seed,
        "save_drive": args.save_drive,
    }
    job_b64 = base64.b64encode(json.dumps(job, ensure_ascii=False).encode("utf-8")).decode("ascii")

    cmd = [
        "colab",
        "exec",
        "-s",
        args.session,
        "--timeout",
        "0",
        "--env",
        f"JOB_B64={job_b64}",
        "-f",
        REMOTE_WORKER,
    ]
    print(f"Dispatching Qwen-Image-2.1 render on session '{args.session}'...", flush=True)

    remote_out = None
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
        submitted = False
        lost_conn = False
        transient_net_err = False
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            stripped = line.strip()
            if stripped.startswith("Submitted prompt_id="):
                submitted = True
            if stripped.startswith("OUTPUT_REMOTE="):
                remote_out = stripped.split("=", 1)[1].strip()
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
                print(
                    f"\n[cli/image] Colab WebSocket dropped before submit (attempt {attempt}/3); "
                    "restarting kernel and retrying...",
                    flush=True,
                )
                try:
                    subprocess.run(
                        ["colab", "restart-kernel", "-s", args.session],
                        check=False,
                        env=utf8_env,
                        timeout=30,
                    )
                except subprocess.TimeoutExpired:
                    print("[cli/image] restart-kernel timed out; continuing retry...", flush=True)
                time.sleep(2)
            else:
                print(
                    f"\n[cli/image] Transient Colab proxy ReadTimeout before submit (attempt {attempt}/3); "
                    "retrying in 3s...",
                    flush=True,
                )
                time.sleep(3)
            continue
        if lost_conn and submitted:
            raise RuntimeError(
                f"Connection dropped AFTER submitting render to '{args.session}'. "
                f"Pull when done: colab download -s {args.session} /content/last_image.png .\\images\\out.png"
            )
        raise RuntimeError(f"colab exec failed with exit code {rc}")

    if rc != 0:
        raise RuntimeError(f"colab exec failed with exit code {rc}")
    if not remote_out:
        raise RuntimeError("Render finished without OUTPUT_REMOTE marker.")

    ext = os.path.splitext(remote_out)[1] or ".png"
    if stem is None:
        local_out = os.path.abspath(out_file_or_dir)
        os.makedirs(os.path.dirname(local_out), exist_ok=True)
    else:
        os.makedirs(out_file_or_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        local_out = os.path.join(out_file_or_dir, f"{ts}_{stem}{ext}")

    print(f"Downloading {args.session}:{remote_out} -> {local_out} ...", flush=True)
    subprocess.run(["colab", "download", "-s", args.session, remote_out, local_out], check=True, env=utf8_env)
    size_mb = os.path.getsize(local_out) / (1024 * 1024)
    print(f"DONE! Saved local image ({size_mb:.2f} MB): {local_out}", flush=True)
    return local_out


def resolve_done_dir(args):
    """Return archive directory for completed batch inputs, or empty string."""
    if args.keep_input:
        return ""
    if args.done_dir:
        return os.path.abspath(args.done_dir)
    if args.input_dir:
        in_dir = os.path.abspath(args.input_dir)
        return os.path.join(os.path.dirname(in_dir), f"{os.path.basename(in_dir)}_finished")
    return ""


def move_to_done(src_path, done_dir):
    """Move completed source image to done_dir with collision-safe naming."""
    os.makedirs(done_dir, exist_ok=True)
    base = os.path.basename(src_path)
    dst = os.path.join(done_dir, base)
    if os.path.exists(dst):
        stem, ext = os.path.splitext(base)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        cand = os.path.join(done_dir, f"{stem}_{ts}{ext}")
        suffix = 2
        while os.path.exists(cand):
            cand = os.path.join(done_dir, f"{stem}_{ts}_{suffix}{ext}")
            suffix += 1
        dst = cand
    shutil.move(src_path, dst)
    return dst


def main():
    args = parse_args()

    if not os.path.isfile(REMOTE_WORKER):
        print(f"ERROR: Missing helper script {REMOTE_WORKER}", file=sys.stderr)
        sys.exit(1)

    if args.count < 1:
        print("ERROR: --count must be >= 1.", file=sys.stderr)
        sys.exit(2)

    is_batch = bool(args.input_dir or args.list)
    if args.input_dir and args.list:
        print("ERROR: Use either --input-dir OR --list, not both.", file=sys.stderr)
        sys.exit(2)
    if is_batch and (args.image or args.drive_image):
        print("ERROR: --input-dir/--list cannot be combined with -i/--drive-image.", file=sys.stderr)
        sys.exit(2)

    utf8_env = {**os.environ, "PYTHONUTF8": "1"}
    notify_on = not args.no_notify

    try:
        prepared_loras = prepare_loras(args.session, args.lora, args.lora_strength, utf8_env)
    except Exception as exc:
        print(f"ERROR preparing LoRA: {exc}", file=sys.stderr)
        notify("出图失败", str(exc)[:120], ok=False, enabled=notify_on)
        sys.exit(1)

    if not is_batch:
        if not args.prompt.strip():
            print("ERROR: -p/--prompt is required.", file=sys.stderr)
            sys.exit(2)
        try:
            image_names = upload_local_images(args.session, args.image, utf8_env) if args.image else []
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            notify("出图失败", str(exc)[:120], ok=False, enabled=notify_on)
            sys.exit(1)

        if args.count == 1 and args.out:
            out_target = args.out
            stem = None
        else:
            out_target = os.path.abspath(args.out) if args.out else DEFAULT_OUT_DIR
            stem = "qwen21"

        done_files = []
        for k in range(args.count):
            seed = (args.seed + k) if args.seed is not None else None
            cur_stem = f"{stem}_{k + 1:02d}" if (stem is not None and args.count > 1) else stem
            if args.count > 1:
                print(f"\n=== Variation [{k + 1}/{args.count}] ===", flush=True)
            try:
                saved = render_uploaded(
                    args,
                    utf8_env,
                    image_names,
                    args.drive_image,
                    args.prompt.strip(),
                    seed,
                    out_target,
                    cur_stem,
                    loras=prepared_loras,
                )
                done_files.append(saved)
            except Exception as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                notify("出图失败", str(exc)[:120], ok=False, enabled=notify_on)
                sys.exit(1)

        msg = (
            f"共 {len(done_files)} 张：{os.path.basename(done_files[-1])}"
            if len(done_files) > 1
            else os.path.basename(done_files[0])
        )
        notify("出图完成", msg, ok=True, enabled=notify_on)
        return

    try:
        batch_items = collect_batch_items(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    for idx, (img_path, prompt) in enumerate(batch_items, 1):
        if not prompt:
            print(
                f"ERROR: Item {idx} ({img_path}) has no prompt. Pass -p/--prompt or use 'path | prompt' in --list.",
                file=sys.stderr,
            )
            sys.exit(2)

    out_dir = os.path.abspath(args.out) if args.out else DEFAULT_OUT_DIR
    done_dir = resolve_done_dir(args)
    total_jobs = len(batch_items) * args.count
    print(
        f"Batch queued: {len(batch_items)} image(s) x {args.count} = {total_jobs} render(s) -> {out_dir}",
        flush=True,
    )
    if done_dir:
        print(f"Completed inputs will move to: {done_dir}", flush=True)

    succeeded = []
    failed = []
    aborted = False
    for idx, (img_path, prompt) in enumerate(batch_items, 1):
        base_stem = os.path.splitext(os.path.basename(img_path))[0]
        print(f"\n=== Batch [{idx}/{len(batch_items)}] {os.path.basename(img_path)} ===", flush=True)
        try:
            image_names = upload_local_images(args.session, [img_path], utf8_env)
        except Exception as exc:
            print(f"ERROR uploading {img_path}: {exc}", file=sys.stderr)
            failed.append((img_path, str(exc)))
            if args.stop_on_error:
                aborted = True
                break
            continue

        item_ok = True
        for k in range(args.count):
            seed = (args.seed + k) if args.seed is not None else None
            cur_stem = f"{base_stem}_{k + 1:02d}" if args.count > 1 else base_stem
            try:
                saved = render_uploaded(
                    args, utf8_env, image_names, [], prompt, seed, out_dir, cur_stem, loras=prepared_loras
                )
                succeeded.append(saved)
            except Exception as exc:
                item_ok = False
                print(f"ERROR rendering {img_path} (#{k + 1}): {exc}", file=sys.stderr)
                failed.append((img_path, str(exc)))
                if args.stop_on_error:
                    aborted = True
                    break

        if aborted:
            break

        if item_ok and done_dir:
            try:
                moved_dst = move_to_done(img_path, done_dir)
                print(f"[MOVED] {img_path} -> {moved_dst}", flush=True)
            except Exception as exc:
                print(f"WARNING: Failed to move {img_path} to {done_dir}: {exc}", file=sys.stderr)

    print(f"\n=== Batch Finished: {len(succeeded)}/{total_jobs} succeeded ===", flush=True)
    if failed:
        print("Failed items:", file=sys.stderr)
        for path, err in failed:
            print(f"  - {path}: {err}", file=sys.stderr)
        notify(
            "批量出图结束（有失败）",
            f"成功 {len(succeeded)}/{total_jobs}，失败 {len(failed)}",
            ok=False,
            enabled=notify_on,
        )
        sys.exit(1)

    notify("批量出图完成", f"全部成功 {len(succeeded)}/{total_jobs} 张", ok=True, enabled=notify_on)


if __name__ == "__main__":
    main()
