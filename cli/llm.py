"""Open a private local OpenAI-compatible API + Chat Web UI tunnel to Colab llama-server."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ui as ui_tunnel  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(
        description=(
            "Forward remote Colab llama-server (:8080) to your local machine over a private "
            "google-colab-cli SSH tunnel, exposing both an OpenAI-compatible API (/v1) and Chat UI."
        )
    )
    p.add_argument("-s", "--session", default="llm-gpu", help="Colab session name (default: llm-gpu)")
    p.add_argument("--port", type=int, default=8080, help="Local port to bind (default: 8080)")
    p.add_argument("--remote-port", type=int, default=8080, help="Remote llama-server port (default: 8080)")
    p.add_argument("--bind", default="127.0.0.1", help="Local bind address (default: 127.0.0.1)")
    p.add_argument(
        "--api-only",
        action="store_true",
        help="Run as a local OpenAI API gateway without opening a browser window",
    )
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser when ready")
    p.add_argument(
        "--api-key",
        default="",
        help="Optional Bearer API key if LLM_API_KEY was set on Colab (defaults to LLM_API_KEY env var)",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Probe an already-running local tunnel at --bind:--port and exit",
    )
    p.add_argument(
        "--prompt",
        default="",
        help="Send a one-shot chat completion test to an already-running local tunnel and exit",
    )
    p.add_argument(
        "--model",
        default="",
        help="Optional model ID override for --prompt (default: first model from /v1/models)",
    )
    p.add_argument("--max-tokens", type=int, default=512, help="Max tokens for --prompt (default: 512)")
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
    p.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for llama-server /health to respond (default: 30)",
    )
    return p.parse_args(argv)


def _auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def probe_llm_health(base_url: str, api_key: str = "", timeout: float = 2.5) -> tuple[str, dict | str]:
    """Return ('ok' | 'loading' | 'down', payload) for llama-server /health."""
    req = urllib.request.Request(f"{base_url}/health", headers=_auth_headers(api_key))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(body)
            except ValueError:
                data = body
            if resp.status == 200:
                return "ok", data
            return "loading", data
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            data = json.loads(body)
        except ValueError:
            data = body
        if exc.code == 503:
            return "loading", data
        if exc.code == 401:
            return "unauthorized", data
        return "down", data
    except (urllib.error.URLError, TimeoutError, OSError):
        return "down", ""


def fetch_llm_models(base_url: str, api_key: str = "", timeout: float = 4.0) -> list[str]:
    """Fetch model IDs from OpenAI-compatible /v1/models endpoint."""
    req = urllib.request.Request(f"{base_url}/v1/models", headers=_auth_headers(api_key))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return []
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            items = payload.get("data") or []
            return [m.get("id", "") for m in items if isinstance(m, dict) and m.get("id")]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return []


def send_chat_completion(
    base_url: str,
    prompt: str,
    model: str = "",
    api_key: str = "",
    max_tokens: int = 512,
    timeout: float = 180.0,
) -> dict:
    """Send a single non-streaming request to /v1/chat/completions."""
    chosen_model = model
    if not chosen_model:
        models = fetch_llm_models(base_url, api_key=api_key, timeout=5.0)
        chosen_model = models[0] if models else "default"

    body = json.dumps(
        {
            "model": chosen_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode("utf-8")
    headers = {**_auth_headers(api_key), "Content-Type": "application/json"}
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _print_ready_banner(base_url: str, models: list[str], api_only: bool, has_key: bool) -> None:
    model_id = models[0] if models else "qwen4-35b-a3b-uncensored"
    mode_label = "API Gateway Mode" if api_only else "API + Web Chat UI Mode"
    print(f"\nLLM Server is READY ({mode_label})", flush=True)
    print(f"  OpenAI Base URL : {base_url}/v1", flush=True)
    print(f"  Web Chat UI     : {base_url}", flush=True)
    print(f"  Model ID        : {model_id}", flush=True)
    if len(models) > 1:
        print(f"  All Models      : {', '.join(models)}", flush=True)
    print(f"  API Key         : {'required (Bearer token)' if has_key else 'not required (use any string e.g. sk-local)'}", flush=True)
    print(f"  Quick test (CMD): python cli\\llm.py --port {base_url.rsplit(':', 1)[-1]} --prompt \"Hello\"", flush=True)
    print("\nPress Ctrl+C to close this local tunnel (your Colab GPU & llama-server keep running).", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = (args.api_key or os.environ.get("LLM_API_KEY", "")).strip()
    browse_host = "127.0.0.1" if args.bind in ("0.0.0.0", "::", "") else args.bind
    base_url = f"http://{browse_host}:{args.port}"

    if args.check:
        state, payload = probe_llm_health(base_url, api_key=api_key, timeout=4.0)
        models = fetch_llm_models(base_url, api_key=api_key, timeout=4.0) if state == "ok" else []
        print(f"Endpoint : {base_url}/v1")
        print(f"Status   : {state}")
        if models:
            print(f"Models   : {', '.join(models)}")
        elif payload:
            print(f"Detail   : {payload}")
        return 0 if state == "ok" else 1

    if args.prompt:
        try:
            res = send_chat_completion(
                base_url=base_url,
                prompt=args.prompt,
                model=args.model,
                api_key=api_key,
                max_tokens=args.max_tokens,
            )
        except Exception as exc:
            print(
                f"ERROR: Failed to call {base_url}/v1/chat/completions ({exc}).\n"
                f"Make sure the tunnel is running in another terminal:\n"
                f"  python cli\\llm.py -s {args.session} --port {args.port} --api-only",
                file=sys.stderr,
            )
            return 1
        choices = res.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            reasoning = msg.get("reasoning_content")
            content = msg.get("content") or ""
            if reasoning:
                print(f"[thinking]\n{reasoning.strip()}\n")
            print(content)
        else:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    colab_bin = shutil.which("colab")
    if not colab_bin:
        print("ERROR: 'colab' CLI not found on PATH. Install google-colab-cli first.", file=sys.stderr)
        return 1

    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        print("ERROR: 'ssh' client not found on PATH. Install OpenSSH Client first.", file=sys.stderr)
        return 1

    utf8_env = {**os.environ, "PYTHONUTF8": "1"}

    try:
        ui_tunnel.check_session_exists(args.session, colab_bin=colab_bin, env=utf8_env)
        ui_tunnel.check_local_port_available(args.bind, args.port)
        identity_path = ui_tunnel.resolve_or_create_key(identity=args.identity)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    ssh_cmd = ui_tunnel.build_ssh_command(
        session=args.session,
        identity_path=identity_path,
        local_port=args.port,
        remote_port=args.remote_port,
        bind_addr=args.bind,
        colab_bin=colab_bin,
        ssh_bin=ssh_bin,
        force=args.force,
    )

    print(
        f"Opening private SSH tunnel: {base_url} -> {args.session}:127.0.0.1:{args.remote_port} ...",
        flush=True,
    )
    proc = subprocess.Popen(ssh_cmd, env=utf8_env)

    try:
        deadline = time.time() + max(5.0, float(args.timeout))
        state = "down"
        last_loading_note = 0.0
        while time.time() < deadline:
            if proc.poll() is not None:
                print(
                    f"ERROR: SSH tunnel exited early (code {proc.returncode}).\n"
                    "If you saw HTTP 429 from Colab SSH, retry with --force.",
                    file=sys.stderr,
                )
                return proc.returncode or 1
            state, _ = probe_llm_health(base_url, api_key=api_key, timeout=2.0)
            if state in ("ok", "unauthorized"):
                break
            if state == "loading" and time.time() - last_loading_note >= 5.0:
                print("  [tunnel connected; remote llama-server is still loading model weights...]", flush=True)
                last_loading_note = time.time()
            time.sleep(0.75)

        if state == "ok":
            models = fetch_llm_models(base_url, api_key=api_key, timeout=4.0)
            _print_ready_banner(base_url, models, api_only=args.api_only, has_key=bool(api_key))
            if not args.api_only and not args.no_browser:
                try:
                    webbrowser.open(base_url)
                except Exception:
                    pass
        elif state == "unauthorized":
            print(
                f"\nTunnel is READY at {base_url}/v1, but remote llama-server requires an API key.\n"
                "Re-run with --api-key YOUR_KEY or set LLM_API_KEY in your environment.",
                flush=True,
            )
        else:
            print(
                f"\nWARNING: Tunnel is running, but llama-server did not return healthy at {base_url}/health "
                f"within {args.timeout:.0f}s.\n"
                f"Make sure llama-server is started on '{args.session}':\n"
                f"  colab exec -s {args.session} --timeout 0 -f colab/llm_server.py",
                flush=True,
            )

        rc = proc.wait()
        if rc != 0:
            print(f"SSH tunnel closed (exit code {rc}).", file=sys.stderr)
            return rc
        return 0
    except KeyboardInterrupt:
        print("\nClosing local LLM tunnel (Colab session remains running)...", flush=True)
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
