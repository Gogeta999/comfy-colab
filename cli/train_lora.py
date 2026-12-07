"""Local Windows CLI to run a Qwen-Image-2.1 Character LoRA fine-tuning experiment via no-UI Colab."""

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from notify import notify

REMOTE_WORKER = os.path.join(REPO_ROOT, "colab", "train_lora.py")
DEFAULT_OUT_ROOT = os.path.join(REPO_ROOT, "trained_loras")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_args():
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(
        description="Run Qwen-Image-2.1 Character LoRA training (auto-caption + stepped samples + Loss plot) via no-UI Colab."
    )
    p.add_argument("-s", "--session", default="train-gpu", help="Colab session name (default: train-gpu)")
    p.add_argument("--data-dir", required=True, help="Local folder containing 8-15 photos (and optional .txt captions)")
    p.add_argument("--name", default="", help="Run / LoRA output name (default: <data-dir>_v1)")
    p.add_argument("--trigger", default="ohwx woman", help="Unique trigger phrase (default: 'ohwx woman')")
    p.add_argument(
        "--base",
        choices=["official", "uncensored"],
        default="official",
        help="Base checkpoint: Comfy-Org Qwen-Image-2.1 (official, default) or chatrlabs step90000 (uncensored)",
    )
    p.add_argument("--steps", type=int, default=500, help="Total training steps (default: 500)")
    p.add_argument("--save-every", type=int, default=100, help="Save checkpoint interval in steps (default: 100)")
    p.add_argument("--sample-every", type=int, default=100, help="Generate preview sample interval in steps (default: 100)")
    p.add_argument("--rank", type=int, default=16, help="LoRA rank / alpha (default: 16)")
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    p.add_argument(
        "--resolutions",
        default="512,768",
        help="Comma-separated training bucket resolutions (default: 512,768)",
    )
    p.add_argument("--sample-size", type=int, default=768, help="Preview sample width/height (default: 768)")
    p.add_argument("--sample-steps", type=int, default=20, help="Inference steps for preview samples (default: 20)")
    p.add_argument(
        "--sample-prompt",
        action="append",
        default=[],
        help="Custom preview prompt (repeatable; defaults to 3 educational prompts)",
    )
    p.add_argument("--seed", type=int, default=42, help="Fixed seed for all step preview samples (default: 42)")
    p.add_argument("--skip-caption", action="store_true", help="Skip VLM auto-captioning (use trigger only when .txt absent)")
    p.add_argument("--exact-captions", action="store_true", help="Keep existing .txt captions unmodified")
    p.add_argument("--skip-first-sample", action="store_true", help="Skip baseline Step 0 preview generation")
    p.add_argument("--no-drive", action="store_true", help="Do not save finished LoRA .safetensors to Google Drive")
    p.add_argument(
        "--download-all-checkpoints",
        action="store_true",
        help="Also download intermediate step checkpoints locally (default downloads final LoRA + Drive has all steps)",
    )
    p.add_argument("--update-aitk", action="store_true", help="Force git pull + reinstall ostris/ai-toolkit deps on Colab")
    p.add_argument("--no-notify", action="store_true", help="Disable Windows desktop notification/sound on finish")
    p.add_argument("-o", "--out", default="", help="Local output directory (default: trained_loras/<name>)")
    return p.parse_args()


def sanitize_run_name(raw_name):
    """Return filesystem-safe LoRA run name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name.strip()).strip("._-")
    return cleaned or "qwen21_lora_v1"


def parse_resolutions(raw_res):
    """Parse comma-separated positive resolution integers."""
    vals = []
    for part in raw_res.split(","):
        part = part.strip()
        if not part:
            continue
        num = int(part)
        if num < 128:
            raise ValueError(f"Resolution must be >= 128, got {num}")
        if num not in vals:
            vals.append(num)
    if not vals:
        raise ValueError("At least one training resolution must be provided.")
    return sorted(vals)


def collect_and_zip_dataset(data_dir):
    """Validate local dataset directory and pack images (+ optional .txt) into one temp zip."""
    abs_dir = os.path.abspath(data_dir)
    if not os.path.isdir(abs_dir):
        raise FileNotFoundError(f"Dataset directory not found: {abs_dir}")

    images = sorted(
        [
            os.path.join(abs_dir, f)
            for f in os.listdir(abs_dir)
            if not f.startswith(".")
            and os.path.isfile(os.path.join(abs_dir, f))
            and os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ],
        key=str.lower,
    )
    if not images:
        raise RuntimeError(f"No image files ({', '.join(sorted(IMAGE_EXTS))}) found in {abs_dir}")

    if len(images) < 5:
        print(
            f"WARNING: Only {len(images)} photo(s) found. Character LoRA works best with 8-15 varied photos "
            "and may overfit very quickly with <5 images.",
            flush=True,
        )
    elif len(images) > 30:
        print(
            f"TIP: {len(images)} photos found. With 500 default steps, each image is seen fewer times; "
            "consider --steps 800 if Step 500 still looks underfit.",
            flush=True,
        )

    tmp_fd, tmp_zip = tempfile.mkstemp(prefix="qwen21_train_", suffix=".zip")
    os.close(tmp_fd)
    txt_count = 0
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for img_path in images:
            bname = os.path.basename(img_path)
            zf.write(img_path, arcname=bname)
            txt_path = os.path.join(abs_dir, os.path.splitext(bname)[0] + ".txt")
            if os.path.isfile(txt_path):
                zf.write(txt_path, arcname=os.path.basename(txt_path))
                txt_count += 1

    size_mb = os.path.getsize(tmp_zip) / (1024 * 1024)
    print(
        f"Packed {len(images)} image(s) + {txt_count} existing caption(s) into temp archive ({size_mb:.2f} MB).",
        flush=True,
    )
    return tmp_zip, len(images)


def main():
    args = parse_args()

    if not os.path.isfile(REMOTE_WORKER):
        print(f"ERROR: Missing remote worker script {REMOTE_WORKER}", file=sys.stderr)
        sys.exit(1)

    try:
        resolutions = parse_resolutions(args.resolutions)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    data_dir = os.path.abspath(args.data_dir)
    default_name = sanitize_run_name(os.path.basename(data_dir) + "_v1")
    run_name = sanitize_run_name(args.name) if args.name.strip() else default_name
    out_dir = os.path.abspath(args.out) if args.out.strip() else os.path.join(DEFAULT_OUT_ROOT, run_name)
    notify_on = not args.no_notify
    utf8_env = {**os.environ, "PYTHONUTF8": "1"}

    tmp_zip = None
    try:
        tmp_zip, img_count = collect_and_zip_dataset(data_dir)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        notify("LoRA 训练启动失败", str(exc)[:120], ok=False, enabled=notify_on)
        sys.exit(2)

    try:
        print(
            f"Uploading dataset archive privately to Colab ephemeral disk ({args.session}:/content/train_upload.zip)...",
            flush=True,
        )
        print("  (Privacy note: training photos stay ONLY in ephemeral /content/ and NEVER touch Google Drive.)", flush=True)
        subprocess.run(
            ["colab", "upload", "-s", args.session, tmp_zip, "/content/train_upload.zip"],
            check=True,
            env=utf8_env,
        )
    except Exception as exc:
        print(f"ERROR uploading dataset: {exc}", file=sys.stderr)
        notify("LoRA 上传数据失败", str(exc)[:120], ok=False, enabled=notify_on)
        sys.exit(1)
    finally:
        if tmp_zip and os.path.isfile(tmp_zip):
            try:
                os.remove(tmp_zip)
            except OSError:
                pass

    job = {
        "run_name": run_name,
        "trigger": args.trigger.strip() or "ohwx woman",
        "base": args.base,
        "steps": max(1, int(args.steps)),
        "save_every": max(1, int(args.save_every)),
        "sample_every": max(1, int(args.sample_every)),
        "rank": max(1, int(args.rank)),
        "lr": float(args.lr),
        "resolutions": resolutions,
        "sample_size": max(256, int(args.sample_size)),
        "sample_steps": max(4, int(args.sample_steps)),
        "sample_prompts": [p.strip() for p in args.sample_prompt if p.strip()],
        "seed": int(args.seed),
        "skip_caption": bool(args.skip_caption),
        "exact_captions": bool(args.exact_captions),
        "skip_first_sample": bool(args.skip_first_sample),
        "save_drive": not bool(args.no_drive),
        "download_all_checkpoints": bool(args.download_all_checkpoints),
        "update_aitk": bool(args.update_aitk),
    }
    train_b64 = base64.b64encode(json.dumps(job, ensure_ascii=False).encode("utf-8")).decode("ascii")

    cmd = [
        "colab",
        "exec",
        "-s",
        args.session,
        "--timeout",
        "0",
        "--env",
        f"TRAIN_B64={train_b64}",
        "-f",
        REMOTE_WORKER,
    ]
    print(
        f"Starting Qwen-Image-2.1 LoRA training '{run_name}' on '{args.session}' "
        f"({img_count} images, trigger='{job['trigger']}', steps={job['steps']}, rank={job['rank']}, lr={job['lr']})...",
        flush=True,
    )

    remote_bundle = None
    drive_lora_path = None
    rc = 1
    try:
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
            remote_bundle = None
            drive_lora_path = None
            started_training = False
            lost_conn = False
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                stripped = line.strip()
                if "=== Training Started ===" in stripped:
                    started_training = True
                if stripped.startswith("OUTPUT_BUNDLE="):
                    remote_bundle = stripped.split("=", 1)[1].strip()
                if stripped.startswith("OUTPUT_LORA_DRIVE="):
                    drive_lora_path = stripped.split("=", 1)[1].strip()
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
            if lost_conn and not started_training and attempt < 3:
                print(
                    f"\n[cli/train_lora] Colab WebSocket dropped before training started (attempt {attempt}/3); "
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
                    print("[cli/train_lora] restart-kernel timed out; continuing retry...", flush=True)
                time.sleep(2)
                continue
            if lost_conn and started_training:
                raise RuntimeError(
                    f"Connection dropped AFTER training started on '{args.session}'. "
                    f"Check remote training or pull bundle when done:\n"
                    f"  colab download -s {args.session} /content/train_bundle.zip .\\train_bundle.zip"
                )
            raise RuntimeError(f"colab exec failed with exit code {rc}")

        if rc != 0:
            raise RuntimeError(f"colab exec failed with exit code {rc}")
        if not remote_bundle:
            raise RuntimeError("Training finished without OUTPUT_BUNDLE marker.")

        os.makedirs(out_dir, exist_ok=True)
        local_bundle = os.path.join(out_dir, "_train_bundle.zip")
        print(f"Downloading {args.session}:{remote_bundle} -> {local_bundle} ...", flush=True)
        subprocess.run(["colab", "download", "-s", args.session, remote_bundle, local_bundle], check=True, env=utf8_env)

        with zipfile.ZipFile(local_bundle, "r") as zf:
            zf.extractall(out_dir)
        try:
            os.remove(local_bundle)
        except OSError:
            pass
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        notify("LoRA 训练失败", str(exc)[:120], ok=False, enabled=notify_on)
        sys.exit(1)

    lora_local = os.path.join(out_dir, f"{run_name}.safetensors")
    grid_local = os.path.join(out_dir, "comparison_grid.png")
    curve_local = os.path.join(out_dir, "loss_curve.png")
    caps_local = os.path.join(out_dir, "captions_summary.txt")

    print("\n" + "=" * 60, flush=True)
    print(f"DONE! LoRA experiment '{run_name}' saved to:\n  {out_dir}", flush=True)
    if os.path.isfile(grid_local):
        print(f"  - Step comparison grid : {grid_local}", flush=True)
    if os.path.isfile(curve_local):
        print(f"  - Loss curve plot      : {curve_local}", flush=True)
    if os.path.isfile(caps_local):
        print(f"  - Auto-captions log    : {caps_local}", flush=True)
    if os.path.isfile(lora_local):
        print(f"  - Final LoRA file      : {lora_local}", flush=True)
    if drive_lora_path:
        print(f"  - Google Drive LoRA    : {drive_lora_path}", flush=True)
    print("\nTest your trained LoRA immediately with cli/image.py:", flush=True)
    lora_arg = f"{run_name}.safetensors" if drive_lora_path else lora_local
    print(
        f'  python cli/image.py --lora "{lora_arg}" --lora-strength 0.9 '
        f'-p "candid photo of {job["trigger"]} in a red evening dress at a sunlit cafe"',
        flush=True,
    )
    print("=" * 60, flush=True)

    notify("LoRA 训练完成", f"{run_name} ({job['steps']} 步) 已保存至本地", ok=True, enabled=notify_on)


if __name__ == "__main__":
    main()
