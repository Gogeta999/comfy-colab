"""Open the remote Colab ComfyUI Web UI locally via native google-colab-cli SSH port forwarding."""

import argparse
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

SSH_HOST = "root@colab-runtime"
DEFAULT_KEY_NAME = "comfy_colab_ed25519"


def parse_args(argv=None):
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(
        description=(
            "Forward the remote Colab ComfyUI Web UI (:8188) to your local browser "
            "over a private google-colab-cli SSH tunnel (no Cloudflare/ngrok needed)."
        )
    )
    p.add_argument("-s", "--session", default="vid-gpu", help="Colab session name (default: vid-gpu)")
    p.add_argument("--port", type=int, default=8188, help="Local port to bind (default: 8188)")
    p.add_argument("--remote-port", type=int, default=8188, help="Remote ComfyUI port on Colab (default: 8188)")
    p.add_argument("--bind", default="127.0.0.1", help="Local bind address (default: 127.0.0.1)")
    p.add_argument(
        "-i",
        "--identity",
        default="",
        help="Optional ed25519/ecdsa SSH key path (default: auto-managed ~/.ssh/comfy_colab_ed25519)",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Kill stale SSH sessions on the Colab runtime before connecting (fixes HTTP 429)",
    )
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser when ready")
    p.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for ComfyUI /system_stats to respond (default: 30)",
    )
    return p.parse_args(argv)


def ssh_null_device(platform=None, ssh_path=None):
    """Return the null device path understood by the active ssh client."""
    plat = sys.platform if platform is None else platform
    if plat != "win32":
        return "/dev/null"
    resolved = shutil.which("ssh") if ssh_path is None else ssh_path
    if resolved:
        bin_dir = os.path.dirname(resolved)
        if any(os.path.exists(os.path.join(bin_dir, dll)) for dll in ("msys-2.0.dll", "cygwin1.dll")):
            return "/dev/null"
    return "nul"


def resolve_or_create_key(identity="", home_dir=None, keygen_bin=None):
    """Return private key path for Colab SSH (auto-creating a passwordless ed25519 key if needed)."""
    if identity:
        expanded = Path(os.path.expanduser(identity))
        priv = expanded.with_suffix("") if expanded.suffix == ".pub" else expanded
        if not priv.is_file():
            raise FileNotFoundError(
                f"SSH private key not found: {priv}\n"
                "Pass a valid ed25519/ecdsa private key via --identity or omit --identity to auto-create one."
            )
        return str(priv)

    base = Path(home_dir) if home_dir is not None else Path.home()
    ssh_dir = base / ".ssh"
    priv = ssh_dir / DEFAULT_KEY_NAME
    pub = ssh_dir / f"{DEFAULT_KEY_NAME}.pub"
    if priv.is_file() and pub.is_file():
        return str(priv)

    keygen = shutil.which("ssh-keygen") if keygen_bin is None else keygen_bin
    if not keygen:
        raise RuntimeError(
            "ssh-keygen not found on PATH. Install OpenSSH Client or pass an existing ed25519 key via --identity."
        )

    ssh_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        try:
            os.chmod(ssh_dir, 0o700)
        except OSError:
            pass

    if priv.exists():
        priv.unlink()
    if pub.exists():
        pub.unlink()

    print(f"Generating dedicated passwordless ed25519 SSH key at {priv} ...", flush=True)
    res = subprocess.run(
        [keygen, "-t", "ed25519", "-N", "", "-C", "comfy-colab-ui", "-f", str(priv)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not priv.is_file():
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"Failed to generate SSH key at {priv}: {detail}")
    return str(priv)


def build_proxy_command(session, identity_path, colab_bin="colab", force=False, platform=None):
    """Build the OpenSSH ProxyCommand string bridging stdin/stdout to Colab WebSocket SSH."""
    plat = sys.platform if platform is None else platform
    win = plat == "win32"

    def norm(p):
        return p.replace("\\", "/") if win else p

    argv = [norm(colab_bin), "ssh", "--proxy-mode", "-s", session]
    if identity_path:
        argv += ["--identity", norm(identity_path)]
    if force:
        argv.append("--force")

    if win:
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def build_ssh_command(
    session,
    identity_path,
    local_port=8188,
    remote_port=8188,
    bind_addr="127.0.0.1",
    colab_bin="colab",
    ssh_bin="ssh",
    force=False,
    platform=None,
):
    """Build the full OpenSSH local port-forwarding command list."""
    proxy = build_proxy_command(
        session=session,
        identity_path=identity_path,
        colab_bin=colab_bin,
        force=force,
        platform=platform,
    )
    null_dev = ssh_null_device(platform=platform, ssh_path=ssh_bin)
    cmd = [
        ssh_bin,
        "-N",
        "-T",
        "-o",
        f"ProxyCommand={proxy}",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={null_dev}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "LogLevel=ERROR",
    ]
    if identity_path:
        cmd += ["-i", identity_path]
    cmd += ["-L", f"{bind_addr}:{local_port}:127.0.0.1:{remote_port}", SSH_HOST]
    return cmd


def check_session_exists(session, colab_bin="colab", env=None):
    """Verify the target Colab session exists before opening ProxyCommand (avoids accidental auto-create)."""
    res = subprocess.run(
        [colab_bin, "status", "-s", session],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(
            f"Colab session '{session}' is not active ({detail or 'not found'}).\n"
            "Start a GPU session and boot ComfyUI first:\n"
            f"  colab new -s {session} --gpu L4\n"
            f"  colab drivemount -s {session}\n"
            f"  colab exec -s {session} --timeout 0 -f colab/server.py"
        )


def check_local_port_available(bind_addr, port):
    """Raise RuntimeError if local bind_addr:port is already in use."""
    family = socket.AF_INET6 if ":" in bind_addr else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((bind_addr, port))
        except OSError as exc:
            raise RuntimeError(
                f"Local address {bind_addr}:{port} is already in use ({exc}). "
                f"Try another port with --port {port + 1}."
            ) from None


def probe_comfy_stats(url, timeout=2.5):
    """Fetch ComfyUI /system_stats JSON or return None if not ready yet."""
    req = urllib.request.Request(f"{url}/system_stats", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    return None


def format_system_stats(stats):
    """Format a compact one-line summary from ComfyUI /system_stats payload."""
    if not isinstance(stats, dict):
        return ""
    devices = stats.get("devices") or []
    if devices and isinstance(devices[0], dict):
        name = devices[0].get("name") or "GPU"
        vram_total = devices[0].get("vram_total") or 0
        if vram_total > 0:
            return f"{name} ({vram_total / (1024 ** 3):.1f} GB VRAM)"
        return str(name)
    system = stats.get("system") or {}
    version = system.get("comfyui_version")
    return f"ComfyUI {version}" if version else ""


def main(argv=None):
    args = parse_args(argv)

    colab_bin = shutil.which("colab")
    if not colab_bin:
        print("ERROR: 'colab' CLI not found on PATH. Install google-colab-cli first.", file=sys.stderr)
        sys.exit(1)

    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        print("ERROR: 'ssh' client not found on PATH. Install OpenSSH Client first.", file=sys.stderr)
        sys.exit(1)

    utf8_env = {**os.environ, "PYTHONUTF8": "1"}

    try:
        check_session_exists(args.session, colab_bin=colab_bin, env=utf8_env)
        check_local_port_available(args.bind, args.port)
        identity_path = resolve_or_create_key(identity=args.identity)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    ssh_cmd = build_ssh_command(
        session=args.session,
        identity_path=identity_path,
        local_port=args.port,
        remote_port=args.remote_port,
        bind_addr=args.bind,
        colab_bin=colab_bin,
        ssh_bin=ssh_bin,
        force=args.force,
    )

    browse_host = "127.0.0.1" if args.bind in ("0.0.0.0", "::", "") else args.bind
    ui_url = f"http://{browse_host}:{args.port}"

    print(
        f"Opening private SSH tunnel: {ui_url} -> {args.session}:127.0.0.1:{args.remote_port} ...",
        flush=True,
    )
    proc = subprocess.Popen(ssh_cmd, env=utf8_env)

    try:
        deadline = time.time() + max(5.0, float(args.timeout))
        stats = None
        while time.time() < deadline:
            if proc.poll() is not None:
                print(
                    f"ERROR: SSH tunnel exited early (code {proc.returncode}).\n"
                    "If you saw HTTP 429 from Colab SSH, retry with --force.",
                    file=sys.stderr,
                )
                sys.exit(proc.returncode or 1)
            stats = probe_comfy_stats(ui_url, timeout=2.0)
            if stats is not None:
                break
            time.sleep(0.75)

        if stats is None:
            print(
                f"WARNING: Tunnel is running, but ComfyUI did not respond at {ui_url}/system_stats "
                f"within {args.timeout:.0f}s.\n"
                f"Make sure ComfyUI is started on '{args.session}':\n"
                f"  colab exec -s {args.session} --timeout 0 -f colab/server.py",
                flush=True,
            )
        else:
            summary = format_system_stats(stats)
            extra = f" | {summary}" if summary else ""
            print(f"\nComfyUI Web UI is READY at {ui_url}{extra}", flush=True)
            print("Press Ctrl+C to close this UI tunnel (your Colab GPU & ComfyUI keep running).", flush=True)
            if not args.no_browser:
                try:
                    webbrowser.open(ui_url)
                except Exception:
                    pass

        rc = proc.wait()
        if rc != 0:
            print(f"SSH tunnel closed (exit code {rc}).", file=sys.stderr)
            sys.exit(rc)
    except KeyboardInterrupt:
        print("\nClosing local UI tunnel (Colab session remains running)...", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
