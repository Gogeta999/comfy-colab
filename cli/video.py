"""Local Windows CLI to generate Wan 2.2 / MiniMax H3 videos on no-UI Colab ComfyUI."""

import argparse
import base64
import datetime
import json
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from notify import notify

REMOTE_WORKER = os.path.join(REPO_ROOT, "colab", "render_video.py")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "videos")


def parse_args():
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(
        description="Generate Wan 2.2 I2V or MiniMax H3 videos via no-UI Colab ComfyUI (no browser needed)."
    )
    p.add_argument("-s", "--session", default="vid-gpu", help="Colab session name (default: vid-gpu)")
    p.add_argument("--mode", choices=["wan22", "minimax"], default="wan22", help="Model pipeline (default: wan22)")
    p.add_argument("-p", "--prompt", required=True, help="Text prompt describing motion/scene (and audio for minimax)")
    p.add_argument("--negative", default="", help="Override negative prompt (wan22 only)")
    p.add_argument("-i", "--image", default="", help="Local image path (auto-uploaded for I2V)")
    p.add_argument("--drive-image", default="", help="Image relative to Drive AI_Model/, e.g. outputs/ComfyUI_00001_.png")
    p.add_argument("--seconds", type=float, default=5.0, help="Target duration in seconds (default: 5.0)")
    p.add_argument("--width", type=int, default=0, help="Output width (0 = auto preserve aspect ratio)")
    p.add_argument("--height", type=int, default=0, help="Output height (0 = auto preserve aspect ratio)")
    p.add_argument("--steps", type=int, default=0, help="Sampling steps (0 = model default)")
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    p.add_argument("--nsfw", action="store_true", help="Enable NSFW-22-H/L-e8 (wan22) or M3_Unlocked_V3.2_B (minimax)")
    p.add_argument("--nsfw-strength", type=float, default=0.85, help="Strength for extra LoRA(s) (default: 0.85)")
    p.add_argument("--lora-high", default="", help="Custom High Noise LoRA (wan22) or custom LoRA (minimax)")
    p.add_argument("--lora-low", default="", help="Custom Low Noise LoRA filename (wan22)")
    p.add_argument("--no-turbo", action="store_true", help="Disable 4-step/8-step turbo LoRA (higher quality, slower)")
    p.add_argument("--minimax-steps", type=int, choices=[4, 8], default=8, help="MiniMax turbo LoRA variant (4 or 8, default: 8)")
    p.add_argument("--save-drive", action="store_true", help="Also copy MP4 to Drive AI_Model/outputs/videos/ (off by default)")
    p.add_argument("--no-notify", action="store_true", help="Disable Windows desktop notification/sound on finish")
    p.add_argument("-o", "--out", default="", help="Local output file path (default: videos/<timestamp>_<mode>.mp4)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.mode == "wan22" and not args.image and not args.drive_image:
        print("ERROR: --mode wan22 requires --image <local_file> or --drive-image <AI_Model_relpath>.", file=sys.stderr)
        sys.exit(2)

    if not os.path.isfile(REMOTE_WORKER):
        print(f"ERROR: Missing helper script {REMOTE_WORKER}", file=sys.stderr)
        sys.exit(1)

    utf8_env = {**os.environ, "PYTHONUTF8": "1"}
    notify_on = not args.no_notify

    def fail(msg, code=1):
        print(f"ERROR: {msg}", file=sys.stderr)
        notify("视频生成失败", f"[{args.mode}] {str(msg)[:120]}", ok=False, enabled=notify_on)
        sys.exit(code)

    image_name = ""
    if args.image:
        local_img = os.path.abspath(args.image)
        if not os.path.isfile(local_img):
            fail(f"Input image not found: {local_img}", 1)
        ext = os.path.splitext(local_img)[1] or ".png"
        image_name = f"cli_input_{datetime.datetime.now().strftime('%H%M%S')}{ext}"
        remote_img = f"/content/ComfyUI/input/{image_name}"
        print(f"Uploading {local_img} -> {args.session}:{remote_img} ...", flush=True)
        try:
            subprocess.run(["colab", "upload", "-s", args.session, local_img, remote_img], check=True, env=utf8_env)
        except Exception as exc:
            fail(f"Upload failed: {exc}", 1)

    job = {
        "mode": args.mode,
        "prompt": args.prompt,
        "negative_prompt": args.negative,
        "image_name": image_name,
        "drive_image": args.drive_image,
        "seconds": args.seconds,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "seed": args.seed,
        "turbo": not args.no_turbo,
        "nsfw": args.nsfw,
        "nsfw_strength": args.nsfw_strength,
        "lora_high": args.lora_high,
        "lora_low": args.lora_low,
        "minimax_steps": args.minimax_steps,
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
    print(f"Dispatching no-UI render on session '{args.session}'...", flush=True)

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
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            stripped = line.strip()
            if stripped.startswith("Submitted prompt_id="):
                submitted = True
            if stripped.startswith("OUTPUT_REMOTE="):
                remote_out = stripped.split("=", 1)[1].strip()
            if "Connection was lost." in line:
                lost_conn = True
                if "RuntimeError: Connection was lost." in line:
                    # colab CLI leaves a daemon WebSocket thread hanging after this error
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
        if lost_conn and not submitted and attempt < 3:
            print(
                f"\n[cli/video] Colab WebSocket dropped before submit (attempt {attempt}/3); "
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
                print("[cli/video] restart-kernel timed out; continuing retry...", flush=True)
            time.sleep(2)
            continue
        if lost_conn and submitted:
            fail(
                f"Connection dropped AFTER submitting render to '{args.session}'. "
                f"Pull when done: colab download -s {args.session} /content/last_video.mp4 .\\videos\\out.mp4",
                1,
            )
        fail(f"colab exec exited with code {rc}", rc)

    if rc != 0:
        fail(f"colab exec exited with code {rc}", rc)

    if not remote_out:
        fail("Render finished without OUTPUT_REMOTE marker.", 1)

    ext = os.path.splitext(remote_out)[1] or ".mp4"
    if args.out:
        local_out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(local_out), exist_ok=True)
    else:
        os.makedirs(DEFAULT_OUT_DIR, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        local_out = os.path.join(DEFAULT_OUT_DIR, f"{ts}_{args.mode}{ext}")

    print(f"Downloading {args.session}:{remote_out} -> {local_out} ...", flush=True)
    try:
        subprocess.run(["colab", "download", "-s", args.session, remote_out, local_out], check=True, env=utf8_env)
    except Exception as exc:
        fail(f"Download failed: {exc}", 1)
    size_mb = os.path.getsize(local_out) / (1024 * 1024)
    print(f"\nDONE! Saved local video ({size_mb:.2f} MB): {local_out}")
    notify("视频生成完成", f"{os.path.basename(local_out)} ({size_mb:.1f} MB)", ok=True, enabled=notify_on)


if __name__ == "__main__":
    main()
