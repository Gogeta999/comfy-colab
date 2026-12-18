<p align="center">
  <img src="./docs/images/logo.svg" width="96" height="96" alt="Comfy Colab CLI logo" />
</p>

<h1 align="center">Comfy Colab CLI</h1>

<p align="center">
  <b>A no-UI CLI toolkit driving ComfyUI image generation, precision editing, video generation, and Qwen-Image-2.1 LoRA training on Google Colab GPUs directly from your local terminal.</b>
</p>

<p align="center">
  <b>English</b> • <a href="./README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/Gogeta999/comfy_colab/actions/workflows/ci.yml"><img src="https://github.com/Gogeta999/comfy_colab/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-f59e0b" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3b82f6?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Colab-L4%20%7C%20A100%20%7C%20G4-F9AB00?logo=googlecolab&logoColor=white" alt="Colab L4 | A100 | G4" />
  <img src="https://img.shields.io/badge/Engine-ComfyUI%20No--UI%20API-10b981" alt="ComfyUI No-UI API" />
  <img src="https://img.shields.io/badge/Local%20Deps-Python%20Stdlib%20Only-8b5cf6" alt="Python Stdlib Only" />
</p>

---

> [!IMPORTANT]
> **Personal-use tool only.** Google Colab compute belongs strictly to your own Google account—do not resell, proxy, or share compute access in violation of Google Colab's Terms of Service. This project is an independent open-source toolkit and is not affiliated with Google or Comfy Org.

## 📖 Overview

Running modern open-weight image, video, and LoRA training models (**Qwen-Image-2.1**, **Wan 2.2 14B**, **MiniMax H3**, **ostris/ai-toolkit**) locally requires 24–80 GB VRAM GPUs that most laptops and desktops do not have. **Comfy Colab CLI** lets you run a single local command and get finished PNGs, MP4s, or trained `.safetensors` LoRAs downloaded straight back to your machine.

> [!NOTE]
> `comfy_colab` pairs **[Google Colab](https://colab.research.google.com/)**'s official **[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)** with **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)**'s local `:8188` REST API—giving you a clean, scriptable **no-UI** cloud GPU workstation with **zero browser tabs**, **zero Cloudflare/ngrok tunnels**, **zero manual node wiring**, and **zero local third-party Python packages**.

| Pillar | What you get | How |
| --- | --- | --- |
| **1 · No-UI Local CLI** | T2I, multi-image precision editing, I2V/T2V video, and Character LoRA training from one terminal | `cli/image.py`, `cli/video.py`, and `cli/train_lora.py` dispatch remote workers over `google-colab-cli` to ComfyUI `:8188` |
| **2 · Privacy-First Storage** | Models-only read-only Drive `AI_Model/`; photos, datasets, and outputs never touch Drive unless `--save-drive` | Inputs and datasets live strictly on ephemeral Colab SSD (`/content/`) and vanish cleanly on `colab stop` |
| **3 · 16-Thread SSD Preload** | ~350–500 MB/s model startup without slow Google Drive FUSE read bottlenecks | `colab/server.py` pulls weights into `/content/local_models/` via 16-thread `aria2c` from HuggingFace CDN with atomic Drive fallback |
| **4 · Batch & Recovery Ready** | Folder/list batching, resilient long jobs, stepped LoRA comparison grids, and desktop alerts | Auto-kernel-restart retries (up to 3×), resumable `--input-dir` / `--list` runs, and Windows 10/11 toast alerts (no-op on macOS/Linux) |

---

## 🖼️ Showcase & Visual Quickstart

Below is an end-to-end local CLI edit against the optional sample [`image.png`](./image.png) included at the repository root:

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="./image.png" width="320" alt="Sample input image" /><br />
      <sub><b>Before</b> — Input (<code>image.png</code>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/images/image-result.png" width="320" alt="Sample edited output" /><br />
      <sub><b>After</b> — Output (<code>docs/images/image-result.png</code>)</sub>
    </td>
  </tr>
</table>

| Parameter | Detail |
| --- | --- |
| **Command** | `python cli/image.py --image "image.png" --prompt "Keep the person's face, hair, and pose identical, change her bikini to red bikini"` |
| **Model** | **Qwen-Image-2.1 Omni** (`INT8-ConvRot` + 8-step Turbo LoRA) |
| **GPU** | **Colab L4** (24 GB VRAM) |
| **Privacy** | Input uploaded to ephemeral `/content/` only; finished PNG saved locally to `images/` |

### 4-Step Terminal Walkthrough

From a cold start to your first edited image in 4 commands (replace `--prompt` with any English or Chinese edit instruction; the finished PNG automatically downloads to `images/`):

```bash
# 1. Create a Colab L4 GPU session
colab new -s vid-gpu --gpu L4

# 2. Mount Google Drive (complete browser OAuth and press Enter until Mounted at /content/drive)
colab drivemount -s vid-gpu

# 3. Boot the no-UI ComfyUI API server & preload models to SSD
#    Wait for: "ComfyUI API is READY at http://127.0.0.1:8188" and
#    "Server is ready! Run cli/image.py or cli/video.py from your PC."
colab exec -s vid-gpu --timeout 0 -f colab/server.py

# 4. Run your first image edit from your local terminal
python cli/image.py --image "image.png" --prompt "Keep the person's face, hair, and pose identical, change her bikini to red bikini"
```

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/images/step1_new_session.png" width="100%" alt="Step 1: Create a new Colab L4 GPU session" /><br />
      <sub><b>Step 1</b> — Create a Colab <code>L4</code> GPU session (<code>colab new -s vid-gpu --gpu L4</code>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/images/step2_drivemount.jpg" width="100%" alt="Step 2: Authorize and mount Google Drive" /><br />
      <sub><b>Step 2</b> — Complete OAuth &amp; mount Drive until <code>Mounted at /content/drive</code></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/images/step3_server_boot.png" width="100%" alt="Step 3: Boot the ComfyUI API server on Colab" /><br />
      <sub><b>Step 3</b> — Boot no-UI ComfyUI until <code>ComfyUI API is READY at http://127.0.0.1:8188</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/images/step4_run_image.png" width="100%" alt="Step 4: Run cli/image.py against image.png" /><br />
      <sub><b>Step 4</b> — Run <code>cli/image.py</code>; output downloads straight to <code>images/</code></sub>
    </td>
  </tr>
</table>

---

## 💡 Why Comfy Colab CLI?

| Dimension | ❌ Traditional Colab + ComfyUI Web UI | ⚡ Comfy Colab CLI |
| --- | --- | --- |
| **Workflow & Interface** | Keeping browser tabs alive, manually wiring giant node graphs, dragging inputs one by one | One reproducible local terminal command—no browser tabs, no manual node wiring |
| **Connection Reliability** | Juggling flaky Cloudflare/ngrok web tunnels and losing progress on WebSocket drops | Official `google-colab-cli` transport with automatic kernel-restart retry (up to 3×) and manual `/content/last_*` recovery |
| **Privacy & Drive Hygiene** | Personal photos, training datasets, and rendered outputs pile up indefinitely in Google Drive | Drive `AI_Model/` stays read-only by default; ephemeral `/content/` auto-wipes on `colab stop` (opt in via `--save-drive`) |
| **Model Loading Speed** | Slow model reads straight across Google Drive FUSE mounts on every cold boot | 16-thread `aria2c` SSD preload from HuggingFace CDN (~350–500 MB/s) into `/content/local_models/` with atomic Drive fallback |
| **Batch & LoRA Training** | Tedious manual click-by-click runs and ad-hoc notebook cells for fine-tuning | Built-in `--input-dir` / `--list` / `--count` resumable batching and automated `ostris/ai-toolkit` LoRA pipeline with grids & loss curves |
| **Local Setup** | Heavy local Python/CUDA stacks or expensive 24–80 GB VRAM desktop GPUs | Python 3.10+ standard library only + `google-colab-cli` |

---

## ✨ Features

- **Zero-Dependency Local CLI**: `cli/image.py`, `cli/video.py`, `cli/train_lora.py`, and `cli/notify.py` rely exclusively on the Python 3.10+ standard library alongside `google-colab-cli`.
- **16-Thread HF CDN SSD Preloading**: On boot, `colab/server.py` preloads Qwen-Image-2.1 (~17.4 GB) synchronously (~40s) and Wan 2.2 14B (~36.5 GB) atomically in the background into `/content/local_models/` at ~350–500 MB/s via `aria2c`, falling back cleanly to Drive `AI_Model/`.
- **Qwen-Image-2.1 Multi-Image Editing & Batch Resume**: Single-image editing, multi-image reference compositing (`-i` repeated), Drive-referenced editing (`--drive-image`), pure T2I, 4/8-step Turbo or 35-step non-Turbo sampling, custom LoRA stacking (`:strength`), plus `--input-dir` / `--list` / `--count` batching that moves completed files to `assets_finished/` for effortless resume.
- **Wan 2.2 14B & MiniMax H3 Stereo Video**: 4-step LightX2V turbo dual-LoRA Image-to-Video with Wan 2.2 14B, plus Text-to-Video and Image-to-Video with native 24fps stereo audio via MiniMax H3.
- **Automated Character LoRA Pipeline**: Turn 8–15 local photos into a trained Qwen-Image-2.1 LoRA via `ostris/ai-toolkit`—private zip upload, VLM auto-captioning, fixed-seed previews every 100 steps, local `comparison_grid.png`, `loss_curve.png`, `loss_history.csv`, `captions_summary.txt`, and `.safetensors` weights.
- **Disconnect Recovery & Windows Notifications**: Automatic Colab kernel restart + up to 3 retries on pre-submission disconnects, background render recovery from `/content/last_image.png` & `/content/last_video.mp4`, and optional zero-dependency Windows 10/11 desktop toast + chime notifications (gracefully no-ops on macOS/Linux).
- **Optional HF & Civitai Token Support**: Runtime-only `--env HF_TOKEN=...`, `--env CIVITAI_TOKEN=...`, and `--env CIVITAI_SPEC=...` injection with safe 302/307 redirect pre-resolution (preventing Cloudflare R2 `400 Bad Request` conflicts, HTML login-page traps, and token leaks in logs).
- **Built-In `gitleaks` / `pre-commit` Guardrails**: Pre-configured `.gitignore`, `.gitleaks.toml`, `.gitleaksignore`, and `.pre-commit-config.yaml` block accidental commits of API keys, private keys, or large binaries.

---

## ☁️ Google Colab & Google AI Requirements

| Plan / Tier | Available GPUs | Workloads & Drive Storage Notes |
| --- | --- | --- |
| **Free Colab** *(Not enough)* | T4 (15 GB VRAM) only | Cannot run `L4` / `A100` GPUs, and the default 15 GB Google Drive cannot hold full model bundles. |
| **Google AI Plus** *(Lowest all-in-one)* / **Colab Pay As You Go** | **`L4` (24 GB)** & **`A100` (40/80 GB)** | Lowest entry tier for **Qwen-Image-2.1**, **Wan 2.2 14B I2V**, and occasional **Character LoRA training**. **Google AI Plus** bundles **50 Colab Compute Units/month** (~25–29 hrs of `L4`) plus **200–400 GB+ Google Drive** (plenty for all ~90 GB of models; requires an active paid plan in a Colab-supported region, not a free trial). Standalone **Colab Pay As You Go** also requires enough Drive space (~20 GB for Qwen-Image-2.1 only, or **100 GB+ Google One** for Wan 2.2 + MiniMax H3). |
| **Colab Pro** / **Google AI Pro** *(Recommended)* | **`L4` (24 GB)** & **`A100` (40/80 GB)** | Best balance for regular video generation & LoRA training: **Google AI Pro** bundles **200 Colab Compute Units/month** + **2 TB+ Google Drive**; standalone **Colab Pro** includes **100 Compute Units/month** (pair with Google One storage if keeping full video bundles in Drive). |
| **Colab Pro+** / **Google AI Ultra** *(High-end)* | **`G4`** / **`H100`** + background execution | Required for `G4` / `H100` GPUs, fastest renders (including **MiniMax H3**), larger monthly CU pools, and extended background execution. |

---

## 🚀 Quick Start

1. **Ensure Python 3.10+** and a qualifying **Google Colab / Google AI** plan from the table above.
2. **Install & authenticate [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)**:
   ```bash
   # Option A: uv (recommended)
   uv tool install google-colab-cli

   # Option B: pip
   pip install -r requirements.txt
   ```
   Complete Google authentication following the `google-colab-cli` instructions, then verify with `colab sessions`.
3. **Clone this repository**:
   ```bash
   git clone https://github.com/Gogeta999/comfy_colab.git
   cd comfy_colab
   ```
4. **Download models once on a cheap CPU runtime** into Google Drive `AI_Model/` (see **Model Downloads & Optional Tokens** below for `HF_TOKEN` / `CIVITAI_TOKEN` options):
   ```bash
   colab new -s model-dl
   colab drivemount -s model-dl
   colab exec -s model-dl --timeout 0 -f colab/download_qwen21.py
   colab exec -s model-dl --timeout 0 -f colab/download_video_models.py
   colab stop -s model-dl
   ```
5. **(Optional) Enable local secret-leak protection**:
   This repo includes `.gitleaks.toml`, `.gitleaksignore`, and `.pre-commit-config.yaml` to block accidental commits of API keys, private keys, or large binaries:
   ```bash
   pip install pre-commit
   pre-commit install
   ```

---

## 🧩 Supported Models & Workflows

| Workload | Model / Engine | Recommended GPU | Approx. Size | Script / File |
| --- | --- | --- | --- | --- |
| **Image Generation & Precision Edit** | **Qwen-Image-2.1 Omni** (INT8-ConvRot + 4/8-step Turbo) | `L4` (24 GB) / `A100` | ~17.4 GB (5 files) | `cli/image.py` + `colab/render_image.py` |
| **Image-to-Video (I2V)** | **Wan 2.2 14B I2V** (4-step LightX2V dual LoRA) | `L4` (24 GB) / `A100` | ~36.5 GB (6 base files) | `cli/video.py --mode wan22` + `colab/render_video.py` |
| **Text/Image-to-Video + Stereo Audio** | **MiniMax H3** (33B, native 24fps stereo audio) | `A100` / `G4` / `H100` | ~36.3 GB (6 base files) | `cli/video.py --mode minimax` + `colab/render_video.py` |
| **Character LoRA Fine-Tuning** | **Qwen-Image-2.1** via `ostris/ai-toolkit` | `L4` (24 GB) / `A100` | Uses Qwen-Image-2.1 base | `cli/train_lora.py` + `colab/train_lora.py` |
| **Serialized Manga CLI & Web Studio** | **Qwen-Image-2.1 Omni** *(default, multi-ref char consistency)* + **Illustrious / SDXL** | `L4` (24 GB) / `A100` | Uses Qwen-2.1 or ~7.9 GB manga pack | `cli/manga.py` + `cli/manga_web.py` + `colab/render_manga.py` |
| **Private LLM OpenAI API & Chat UI** | **Qwen4-35B-A3B Uncensored GGUF** (prebuilt CUDA `llama-server` + PLE RAM offload + Repair LoRA + Vision) | `L4` (24 GB) / `A100` | ~29.8 GB (`AD-IQ3_S` v6) | `cli/llm.py` + `colab/llm_server.py` |
| **Optional Browser 3-in-1 Workflow** | **FLUX / Illustrious / Z-Image** lazy-switch | `L4` / `A100` | Varies by checkpoint | `workflows/3in1_switch.json` |

<details>
<summary><b>📂 Full Google Drive <code>MyDrive/AI_Model/</code> File Inventory</b></summary>

All models live under Google Drive `MyDrive/AI_Model/` (auto-mapped via `extra_model_paths.yaml` by `colab/server.py`):

- **Qwen-Image-2.1 Omni** (via `colab/download_qwen21.py`):
  - `diffusion_models/Qwen-Image/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors` (6.76 GB)
  - `text_encoders/qwen3vl_8b_int8_convrot.safetensors` (8.71 GB)
  - `vae/qwen_image_2.1_vae_bf16.safetensors` (0.63 GB)
  - `loras/Qwen-Image/chatrlabs-omni-turbo-8step-fp32.safetensors` & `4step` (0.63 GB each)
- **Wan 2.2 14B I2V** (via `colab/download_video_models.py`):
  - `diffusion_models/Wan2.2/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` & `low_noise` (13.31 GB each)
  - `loras/Wan2.2/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` & `low_noise` (1.14 GB each); optional custom LoRAs (e.g., `NSFW-22-H-e8.safetensors` / `NSFW-22-L-e8.safetensors` via `CIVITAI_SPEC` or manual upload)
  - `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` (6.27 GB)
  - `vae/wan_2.1_vae.safetensors` (0.24 GB)
- **MiniMax H3** (via `colab/download_video_models.py`):
  - `diffusion_models/MiniMax-H3/minimax_h3_fl2va_pruned_w6a8.safetensors` (14.89 GB)
  - `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (14.61 GB)
  - `vae/minimax_h3_video_vae_int8_convrot.safetensors` (2.62 GB) & `minimax_h3_audio_vae_fp32.safetensors` (0.56 GB)
  - `loras/MiniMax-H3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` & `4step` (1.82 GB each); optional custom LoRAs (e.g., `M3_Unlocked_V3.2_B.safetensors`)
- **Optional Web Workflow Models** (`workflows/3in1_switch.json`):
  - `checkpoints/FLUX/flux1-dev-fp8.safetensors`, `checkpoints/Illustrious/Illustrious-XL-v2.0.safetensors`, `diffusion_models/Z-Image/z_image_turbo_bf16.safetensors`, `text_encoders/qwen_3_4b_fp8_mixed.safetensors`, `vae/ae.safetensors`

</details>

---

## ⚡ Daily Usage

> [!TIP]
> **New here or prefer a numbered menu?** Run the interactive bilingual (**English / 简体中文**) smart launcher anytime—it checks your `colab` CLI, active sessions, `.env` tokens, and walks you step-by-step through first-time downloads, booting GPUs, Manga Studio, image/video generation, and stopping GPUs:
> ```bash
> python cli/start.py            # interactive language picker (1. 简体中文 / 2. English)
> python cli/start.py --lang en  # start directly in English (press L anytime to switch)
> ```

### 1 · Boot Colab & Start the No-UI Engine

> [!TIP]
> Run these 3 commands once per new GPU session (~1–2 min). If `colab sessions` shows `vid-gpu` is still active, skip straight to image or video commands below.

```bash
colab new -s vid-gpu --gpu L4
colab drivemount -s vid-gpu
colab exec -s vid-gpu --timeout 0 -f colab/server.py
```

- Use `--gpu L4` (24 GB) for **Qwen-Image-2.1** and **Wan 2.2 14B I2V**.
- Use `--gpu A100` or `--gpu G4` for fastest renders or **MiniMax H3** (33B).
- **Built-in SSD preloading (`PRELOAD=qwen,wan22` by default)**: Preloads Qwen 2.1 (~17.4 GB) synchronously via 16-thread HF CDN (~40s) so `cli/image.py` is immediately ready, while preloading Wan 2.2 14B (~36.5 GB) atomically in the background.

| Environment Option (`--env`) | Behavior |
| --- | --- |
| `--env PRELOAD=none` | Skip SSD preloading completely |
| `--env PRELOAD=wan22` | Preload Wan 2.2 14B only |
| `--env PRELOAD=manga` | Preload Illustrious/SDXL manga checkpoint + LoRAs (combine with `qwen` via `PRELOAD=manga,qwen`) |
| `--env PRELOAD=qwen,wan22,minimax` | Also preload MiniMax H3 (`A100` / `G4`) |
| `--env PRELOAD_FROM_DRIVE=1` | Force Google Drive copy instead of HuggingFace CDN |
| `--env HF_TOKEN=hf_xxx` | Optional HuggingFace token to avoid shared Colab IP rate limits |

### 2 · Image Generation & Precision Editing (cli/image.py)

- **Single-image precision edit** (8-step Turbo default, supports English & Chinese prompts):
  ```bash
  python cli/image.py --image "portrait.jpg" --prompt "Keep the person's face, hair, and pose identical, change her outfit to a red cashmere sweater"
  ```
- **Multi-image reference edit** (repeat `-i`):
  ```bash
  python cli/image.py -i "person.png" -i "outfit.png" --prompt "Dress the person from image 1 in the outfit from image 2"
  ```
- **Use an image already on Google Drive `AI_Model/`** (skips upload):
  ```bash
  python cli/image.py --drive-image "outputs/ComfyUI_00001_.png" --prompt "Your edit instruction"
  ```
- **Text-to-Image** (omit `--image`; use `--steps 4` for 4-step Turbo):
  ```bash
  python cli/image.py --prompt "Cinematic sunlit street portrait, 50mm lens, natural skin texture" --steps 4
  ```
- **Full 35-step non-Turbo sampling**:
  ```bash
  python cli/image.py --image "portrait.jpg" --prompt "..." --no-turbo
  ```
- **Apply custom trained LoRA(s)** (Drive/ComfyUI filename or local `.safetensors` path; default strength `0.9`):
  ```bash
  python cli/image.py --lora "my_char_v1.safetensors" --lora-strength 0.9 -p "candid photo of ohwx woman in a red evening dress at a sunlit cafe"
  ```
  *(Stack multiple LoRAs with per-LoRA weights, e.g. `--lora "my_char_v1.safetensors:0.85" --lora "style.safetensors:0.5"`. For maximum identity fidelity with custom LoRAs, try `--no-turbo --steps 25 --cfg 3.0`.)*

**Batch Folder / Job List (`--input-dir` / `--list` / `--count`)**:

- **Batch a whole folder** (sorted by filename; completed inputs move to `assets_finished/`, failed ones stay in `assets/` for easy resume):
  ```bash
  python cli/image.py --input-dir assets --prompt "Your shared edit instruction"
  ```
- **Per-image prompt list** (`jobs.txt` format: `path | custom prompt`, `#` for comments):
  ```bash
  python cli/image.py --list jobs.txt
  ```
- **Multiple variations per input** (uploads each input once, then iterates seeds):
  ```bash
  python cli/image.py --input-dir assets --prompt "..." --count 3 -o images/batch1
  ```

<details>
<summary><b>⚙️ Full Key Flags Reference (<code>cli/image.py</code>)</b></summary>

| Flag | Default | Description |
| --- | --- | --- |
| `-s`, `--session` | `vid-gpu` | Target Colab session name |
| `-p`, `--prompt` | `""` | Prompt or edit instruction (English or Chinese) |
| `--negative` | `""` | Optional negative prompt |
| `-i`, `--image` | `[]` | Local reference image path (repeat for multi-image edit) |
| `--drive-image` | `[]` | Image path relative to Drive `AI_Model/` (repeatable) |
| `--input-dir` | `""` | Process all images in a folder sequentially (e.g., `assets`) |
| `--done-dir` | `<input-dir>_finished` | Folder where completed `--input-dir` inputs are moved |
| `--keep-input` | `false` | Leave completed inputs in `--input-dir` instead of moving |
| `--list` | `""` | Text file of batch jobs (`path` or `path \| custom prompt`, `#` comments) |
| `--count` | `1` | Number of seed variations per input/prompt |
| `--stop-on-error` | `false` | Abort batch immediately on first failure |
| `--steps` | `8` | Sampling steps (`8` or `4` with Turbo; `35` with `--no-turbo`) |
| `--cfg` | `1.0` / `5.0` | CFG scale (`1.0` with Turbo, `5.0` with `--no-turbo`) |
| `--no-turbo` | `false` | Disable Turbo LoRA (switches to 35-step non-Turbo sampling) |
| `--resolution` | `1024` | Target resolution scale (multiple of 32) |
| `--width`, `--height` | `0` | Explicit output width / height (`0` = auto) |
| `--seed` | random | Random seed (`seed, seed+1, ...` when `--count > 1`) |
| `--lora` | `[]` | Custom LoRA filename or local `.safetensors` path (optional `:strength`, repeatable) |
| `--lora-strength` | `0.9` | Default strength for `--lora` entries without `:strength` |
| `--save-drive` | `false` | Also copy PNG output to Drive `AI_Model/outputs/images/` |
| `--no-notify` | `false` | Disable Windows desktop toast notification / chime on finish |
| `-o`, `--out` | `images/` | Output file path (single) or output directory (batch / `--count > 1`) |

</details>

### 3 · Video Generation (cli/video.py)

- **Wan 2.2 14B Image-to-Video** (4-step turbo default):
  ```bash
  python cli/video.py --mode wan22 --image "portrait.jpg" --prompt "slow cinematic camera push in, natural motion"
  ```
- **Quick 3-second test render**:
  ```bash
  python cli/video.py --mode wan22 --image "portrait.jpg" --seconds 3 --prompt "gentle smile, hair swaying in the breeze"
  ```
- **MiniMax H3 Text-to-Video or Image-to-Video** (native 24fps stereo audio; add `-i` for I2V):
  ```bash
  python cli/video.py --mode minimax --image "images/output.png" --prompt "She turns toward the window and laughs softly. Audio: light rain on glass, warm laughter"
  ```

<details>
<summary><b>⚙️ Full Key Flags Reference (<code>cli/video.py</code>)</b></summary>

| Flag | Default | Description |
| --- | --- | --- |
| `-s`, `--session` | `vid-gpu` | Target Colab session name |
| `--mode` | `wan22` | Model pipeline: `wan22` or `minimax` |
| `-p`, `--prompt` | *(required)* | Motion/scene prompt (plus audio cues for `minimax`) |
| `--negative` | `""` | Override negative prompt (`wan22` only) |
| `-i`, `--image` | `""` | Local image path (auto-uploaded for I2V) |
| `--drive-image` | `""` | Image path relative to Drive `AI_Model/` |
| `--seconds` | `5.0` | Target video duration in seconds |
| `--width`, `--height` | `0` | Explicit width / height (`0` = auto preserve aspect ratio) |
| `--steps` | `0` | Sampling steps (`0` = model default) |
| `--seed` | random | Random seed |
| `--nsfw` | `false` | Enable optional Drive extension LoRAs (`NSFW-22-H/L-e8` for `wan22`, `M3_Unlocked_V3.2_B` for `minimax`) |
| `--nsfw-strength` | `0.85` | Strength for extra LoRA(s) |
| `--lora-high`, `--lora-low` | `""` | Custom High/Low Noise LoRA filename (`wan22`) or custom LoRA (`--lora-high` for `minimax`) |
| `--no-turbo` | `false` | Disable 4-step / 8-step turbo LoRA (higher quality, slower) |
| `--minimax-steps` | `8` | MiniMax turbo LoRA variant (`4` or `8`) |
| `--save-drive` | `false` | Also copy MP4 output to Drive `AI_Model/outputs/videos/` |
| `--no-notify` | `false` | Disable Windows desktop toast notification / chime on finish |
| `-o`, `--out` | `videos/` | Local output MP4 path |

</details>

### 4 · Character LoRA Fine-Tuning (cli/train_lora.py)

Prepare **8–15 varied photos** of one subject (different outfits, lighting, angles) and run a full automated pipeline: **private zip upload → VLM auto-captioning → checkpoint & fixed-seed preview every 100 steps → local comparison grid, loss curve, and `.safetensors` LoRA**.

> [!NOTE]
> **Privacy boundary**: Training photos stay strictly in ephemeral Colab SSD (`/content/train_data/`) and are **never** copied to Google Drive. Only the resulting LoRA `.safetensors` weights are backed up to `AI_Model/loras/Qwen-Image/` and pulled to `trained_loras/<name>/`.

```bash
# Place 8-15 varied photos into train_data/

colab new -s train-gpu --gpu L4
colab drivemount -s train-gpu
python cli/train_lora.py --data-dir train_data --name my_char_v1 --trigger "ohwx woman"
```

Outputs in `trained_loras/my_char_v1/`:

- `comparison_grid.png` — Side-by-side fixed-seed progression (`Step 0 → 100 → 200 → 300 → 400 → 500`)
- `loss_curve.png` + `loss_history.csv` — Smoothed loss trend and raw per-step metrics
- `captions_summary.txt` — Auto-generated VLM captions
- `my_char_v1.safetensors` — Final LoRA weights (intermediate step checkpoints are also saved in Drive `AI_Model/loras/Qwen-Image/my_char_v1/`)

**Tuning tips**:

- Judge checkpoints by **`comparison_grid.png`**, not raw loss alone (Flow-Matching loss naturally oscillates; overly flat loss usually means overfitting).
- **Sweet spot** is often **Step 200–400** (strong likeness while freely adapting to new clothes/scenes).
- Key knobs: `--base` (`official` default or `uncensored` to match `cli/image.py`'s default base), `--trigger`, `--lr` (`1e-4` default; lower to `5e-5` if overfitting fast), `--rank` (`16` default; `32` for fine detail), `--steps` (`500` default; `800` for >25 photos).

When finished, stop the training runtime to destroy `/content/train_data/` and stop billing:

```bash
colab stop -s train-gpu
```

### 5 · Serialized Manga CLI & Local Manga Web Studio (`cli/manga.py` + `cli/manga_web.py`)

Organize ongoing manga into local **Project → Episode → Page** workspaces under `manga_projects/` (strictly gitignored except `.gitkeep`, never written to Google Drive unless `--save-drive`). Supports **dual engines** out of the box:
- **`qwen21` (Default / Recommended)** — Powered by **Qwen-Image-2.1 Omni**: strong natural-language panel/action understanding, clean B&W ink & selective spot color, **8-step Turbo or 25-step crisp HQ lineart**, and **automatic multi-image character consistency** by attaching reference sheets uploaded into `characters/` (no LoRA training required).
- **`illustrious` (Optional SDXL)** — `Manga-Vision-IL-V1` + `Manga_Mode_Illustrious` / `Monochrome_Comic_IL2.0` / `BandW-Manga` LoRAs.

1. **Boot Colab** (`PRELOAD=qwen` for Qwen-2.1 manga, or `PRELOAD=manga,qwen` if also using Illustrious checkpoints):
   ```bash
   colab exec -s vid-gpu --env PRELOAD=qwen --timeout 0 -f colab/server.py
   ```
2. **Option A — Local Lightweight Manga Web Studio** (`127.0.0.1:8788`, zero npm/Node, zero VPS/Cloudflare):
   ```bash
   python cli/manga_web.py
   ```
   Provides a 3-column dark studio: Project/Episode & character library (with **direct character reference image upload**) on the left, page script editor with **Qwen-2.1 / Illustrious engine switch**, 3 built-in anti-color-bleed presets (**Pure B&W**, **Spot Color**, **Multi-Panel Comic Page**), 8-step/25-step toggle, and Qwen-2.1 refine in the center, plus a live Colab log & gallery with **Before/After `_history/` comparison** on the right.
3. **Option B — Manga CLI (`cli/manga.py`)**:
   ```bash
   python cli/manga.py init-project cyber_noir --title "Cyber Noir" --engine qwen21
   python cli/manga.py new-episode cyber_noir ep01 --title "Rainy Night" --pages 0
   python cli/manga.py add-page cyber_noir ep01 --preset bw -p "1girl standing on a rainy Tokyo rooftop, dramatic wind"
   python cli/manga.py add-page cyber_noir ep01 --preset spot_color --accent "glowing red eyes, crimson scarf" -p "close-up dramatic gaze"
   python cli/manga.py render cyber_noir ep01              # batch render unrendered pages (auto-skips finished)
   python cli/manga.py render cyber_noir ep01 --page p002 --hq --reroll
   python cli/manga.py render cyber_noir ep01 --page p002 --refine "Fix hand fingers and sharpen screentone shading"
   ```

### 6 · Private LLM OpenAI API & Chat UI (`cli/llm.py` + `colab/llm_server.py`)

Run GGUF LLMs (such as **Qwen4-35B-A3B Uncensored v6** stored in Drive `AI_Model/llm/Qwen4-35B-A3B-Uncensored-v6/`) on Colab L4/A100 with zero compilation—`colab/llm_server.py` fetches official prebuilt CUDA `llama-server`, copies split shards to fast `/content/llm_models/` SSD, automatically offloads the PLE n-gram table to system RAM (`-ot per_layer_token_embd=CPU`), attaches the v6 Repair LoRA & Vision `mmproj`, and exposes an **OpenAI-compatible `/v1` API + Chat Web UI** over a private SSH tunnel:

```bash
# 1. Start a dedicated GPU session (recommended so LLM does not share L4 24GB VRAM with ComfyUI)
colab new -s llm-gpu --gpu L4
colab drivemount -s llm-gpu
colab exec -s llm-gpu --timeout 0 -f colab/llm_server.py

# 2. Open local private SSH tunnel -> http://127.0.0.1:8080/v1 (OpenAI API) & http://127.0.0.1:8080 (Web UI)
python cli/llm.py -s llm-gpu --api-only    # pure API gateway mode (no browser popup)
python cli/llm.py -s llm-gpu               # API + auto-open built-in Web Chat UI

# 3. Quick test from another terminal
python cli/llm.py --check
python cli/llm.py --prompt "Hello! Reply in one short sentence."
```

- Point any OpenAI SDK or client (Cherry Studio, Open WebUI, SillyTavern, Cline, custom scripts) to `Base URL: http://127.0.0.1:8080/v1` and `Model: qwen4-35b-a3b-uncensored`.
- Optional env overrides for `colab/llm_server.py`: `LLM_MODEL_DIR`, `LLM_CTX_SIZE` (`32768` default on L4 / `65536` on A100), `LLM_MMPROJ_FILE=none` (disable vision for extra VRAM), `LLM_API_KEY=...`, `LLM_RESTART=1`.

### 7 · Optional Private ComfyUI Web UI Mode (`cli/ui.py`)

Want to tweak nodes visually or load [`workflows/3in1_switch.json`](./workflows/3in1_switch.json) in your browser? Since `colab/server.py` already runs the full ComfyUI server on remote `:8188`, `cli/ui.py` opens a **private local SSH port forward** via `google-colab-cli`'s native `colab ssh --proxy-mode` (zero Cloudflare/ngrok tunnels, zero public URLs):

```bash
python cli/ui.py                 # forwards vid-gpu:8188 -> http://127.0.0.1:8188 and opens browser
python cli/ui.py --port 8189     # use a different local port
python cli/ui.py --force         # clear stale Colab SSH sessions if HTTP 429 occurs
```

- Shares the exact same running ComfyUI process and SSD-preloaded models with `cli/image.py` and `cli/video.py`.
- Automatically manages a dedicated passwordless ed25519 key (`~/.ssh/comfy_colab_ed25519`, or pass `-i <key>`).
- Press `Ctrl+C` anytime to close only the local UI tunnel—your Colab GPU runtime stays running.

### 8 · Stop Your GPU Runtime

Always shut down when done to save Colab compute units:

```bash
colab stop -s vid-gpu
colab sessions
colab usage
```

---

## 📦 Model Downloads & Optional Tokens

Use an inexpensive CPU Colab runtime to download models into Google Drive `AI_Model/`, then stop it immediately:

```bash
colab new -s model-dl
colab drivemount -s model-dl
colab exec -s model-dl --timeout 0 -f colab/download_qwen21.py
colab exec -s model-dl --timeout 0 -f colab/download_video_models.py
colab stop -s model-dl
```

- **Optional HuggingFace Token (`HF_TOKEN`)** (if a shared Colab IP is rate-limited or you add gated HF models):
  Pass `--env HF_TOKEN=hf_xxx` at runtime—**never hardcode tokens in files** (supported by `colab/download_qwen21.py`, `colab/download_video_models.py`, and `colab/server.py`):
  ```bash
  colab exec -s model-dl --timeout 0 --env HF_TOKEN=hf_xxx -f colab/download_qwen21.py
  ```
- **Downloading Civitai Models / Custom LoRAs (`CIVITAI_TOKEN` + `CIVITAI_SPEC`)**:
  Generate a key at [Civitai Account → API Keys](https://civitai.com/user/account) and pass it via `--env`. The downloader safely pre-resolves Civitai's 302/307 redirects before handing the presigned CDN URL to `aria2c` (avoiding Cloudflare R2 `400 Bad Request` conflicts, HTML login-page traps, and token leaks in logs):
  ```bash
  # Download only the specified Civitai LoRAs (skip base models with DL_*=0)
  colab exec -s model-dl --timeout 0 \
    --env DL_MINIMAX_H3=0 \
    --env DL_WAN22_14B_I2V=0 \
    --env CIVITAI_TOKEN=YOUR_CIVITAI_TOKEN \
    --env "CIVITAI_SPEC=loras/Wan2.2/my_lora_h.safetensors=1234567;loras/Wan2.2/my_lora_l.safetensors=7654321" \
    -f colab/download_video_models.py
  ```
  *(On Windows CMD, replace `\` line continuations with `^` or run as one line. You can also list entries in `CIVITAI_TASKS` inside `colab/download_video_models.py`.)*

---

## 🏗️ Project Architecture

<p align="center">
  <img src="./docs/images/architecture.svg" width="100%" alt="Comfy Colab CLI Architecture" /><br />
  <i>Local stdlib CLI ↔ google-colab-cli ↔ Ephemeral Colab GPU SSD &amp; ComfyUI :8188 API ↔ Read-Only Drive AI_Model/</i>
</p>

```text
comfy_colab/
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions CI (Python 3.10/3.12 checks, unit tests, gitleaks)
├── cli/                         # Local CLI & lightweight studio entry points (Python stdlib only)
│   ├── start.py                 # Interactive bilingual (ZH/EN) smart start wizard (1/2/3 menu)
│   ├── image.py                 # Qwen-Image-2.1 T2I / I2I Edit / Batch / LoRA
│   ├── video.py                 # Wan 2.2 14B I2V & MiniMax H3 T2V/I2V + stereo audio
│   ├── train_lora.py            # Qwen-Image-2.1 Character LoRA fine-tuning
│   ├── manga.py                 # Serialized manga Project/Episode/Page manager & Colab CLI
│   ├── manga_web.py             # Local lightweight Manga Web Studio (127.0.0.1:8788 -> Colab GPU)
│   ├── manga_web_ui.html        # Self-contained dark-mode Manga Studio frontend
│   ├── ui.py                    # Private local SSH port-forward to ComfyUI Web UI (:8188)
│   ├── llm.py                   # Private local SSH tunnel for Colab llama-server OpenAI API & Chat UI (:8080)
│   └── notify.py                # Windows 10/11 desktop toast + chime (no-op on macOS/Linux)
├── colab/                       # Remote Colab scripts (100% pure ASCII)
│   ├── server.py                # ComfyUI setup, SSD preloader, :8188 no-UI API
│   ├── llm_server.py            # Prebuilt CUDA llama-server, SSD staging, PLE RAM offload, :8080 OpenAI API
│   ├── render_image.py          # Qwen-Image-2.1 remote worker
│   ├── render_manga.py          # Illustrious/SDXL manga page remote worker
│   ├── render_video.py          # Wan 2.2 & MiniMax H3 remote worker
│   ├── train_lora.py            # ostris/ai-toolkit remote LoRA trainer
│   ├── download_qwen21.py       # CPU Colab downloader for Qwen-Image-2.1
│   └── download_video_models.py # CPU Colab downloader for Wan 2.2 / MiniMax H3 / Civitai
├── docs/
│   └── images/                  # README walkthrough screenshots, SVG diagrams, and image-result.png
├── scripts/
│   └── ci_check.py              # Stdlib-only repo checks (syntax, ASCII gate, assets, links, hygiene)
├── tests/
│   ├── test_core.py             # Stdlib unittest suite for downloader, batch CLI, UI, and renderer
│   ├── test_manga.py            # Stdlib unittest suite for manga CLI, presets, graph, and Web Studio
│   ├── test_llm.py              # Stdlib unittest suite for GGUF discovery, llama-server, and OpenAI API tunnel
│   └── test_start.py            # Stdlib unittest suite for bilingual smart start launcher
├── workflows/
│   └── 3in1_switch.json         # Browser ComfyUI 3-in-1 lazy-switch workflow
├── image.png                    # Optional sample input image for quick testing
├── assets/                      # Batch input folder (pre-created via .gitkeep)
├── images/                      # Rendered image outputs (pre-created via .gitkeep)
├── videos/                      # Rendered video outputs (pre-created via .gitkeep)
├── train_data/                  # LoRA training photo folder (pre-created via .gitkeep)
├── trained_loras/               # Trained LoRA artifacts & comparison grids (pre-created via .gitkeep)
└── manga_projects/              # Serialized manga projects & episodes (pre-created via .gitkeep)
```

| File / Folder | Purpose |
| --- | --- |
| `colab/server.py` | Installs/updates ComfyUI on Colab, mounts `AI_Model/`, preloads models to local SSD, and launches the no-UI `:8188` API server |
| `cli/start.py` | Interactive bilingual (**English / 简体中文**) guided start launcher (`1/2/3` menu for first-time model downloads, GPU boot, Manga Studio, image/video/LoRA, and shutdown) |
| `cli/image.py` + `colab/render_image.py` | Local CLI & Colab worker for **Qwen-Image-2.1 Omni** (T2I, multi-image precision editing, folder/list batching, custom LoRA stacking) |
| `cli/train_lora.py` + `colab/train_lora.py` | Local CLI & Colab trainer for **Qwen-Image-2.1 Character LoRA** via `ostris/ai-toolkit` (VLM auto-captioning, stepped comparison grid, loss curve) |
| `cli/video.py` + `colab/render_video.py` | Local CLI & Colab worker for **Wan 2.2 14B I2V** (4-step turbo + dual LoRA) and **MiniMax H3** (T2V/I2V + native stereo audio) |
| `cli/manga.py` + `cli/manga_web.py` + `colab/render_manga.py` | Serialized **Manga CLI & Local Web Studio** (`127.0.0.1:8788`) for Illustrious/SDXL manga models (3 presets, character library, `_history/` compare, Qwen-2.1 refine) |
| `colab/download_qwen21.py` | Cheap CPU Colab downloader for the Qwen-Image-2.1 Omni bundle (5 files, ~17.4 GB) into Drive |
| `colab/download_video_models.py` | Cheap CPU Colab downloader for MiniMax H3, Wan 2.2, and optional Civitai LoRAs/models into Drive |
| `cli/ui.py` | Optional private Web UI launcher: forwards remote Colab ComfyUI `:8188` to local `http://127.0.0.1:8188` via native `colab ssh --proxy-mode` (no public tunnels) |
| `cli/notify.py` | Zero-dependency Windows 10/11 desktop toast + chime helper (gracefully no-ops on macOS/Linux) |
| `workflows/3in1_switch.json` | Optional browser ComfyUI 3-in-1 lazy-switch workflow (FLUX / Illustrious / Z-Image) |
| `.github/workflows/ci.yml` | GitHub Actions CI running stdlib repo checks, `unittest` suite (Python 3.10 & 3.12), and `gitleaks` secret scanning |
| `scripts/ci_check.py` + `tests/test_core.py` | Zero-dependency repository validator (syntax, `colab/*.py` pure-ASCII gate, JSON/TOML/SVG, links, workspace hygiene) and offline unit tests |
| `docs/images/` | Beginner walkthrough screenshots, SVG branding/architecture graphics (`logo.svg`, `architecture.svg`), and Before/After showcase output (`image-result.png`) |
| `image.png` | Optional sample input image at the repository root for quick-testing `cli/image.py` |
| `assets/`, `images/`, `videos/`, `train_data/`, `trained_loras/`, `manga_projects/` | Pre-created local workspace & output folders (tracked via `.gitkeep`; all user files ignored by `.gitignore`) |

> [!NOTE]
> **100% pure ASCII encoding convention**: All remote Colab scripts executed via `colab exec -f` (`colab/*.py`) are strictly **100% pure ASCII** so `google-colab-cli` never hits locale decode errors on Windows (e.g., GBK).

---

## 🔐 Privacy & Security

- **Read-only Drive weights by default**: Google Drive `MyDrive/AI_Model/` only stores model weights; input photos, LoRA training datasets, and rendered outputs stay off Drive unless you explicitly opt in via `--save-drive`.
- **Ephemeral `/content/` auto-wipe**: Uploaded images, preloaded `/content/local_models/`, and `/content/train_data/` live exclusively on ephemeral Colab SSD and are permanently destroyed when you run `colab stop -s <session>`.
- **Local & CI guardrails**: `.gitignore` keeps personal inputs and outputs untracked, while `.gitleaks.toml`, `.gitleaksignore`, and `.pre-commit-config.yaml` block local commits of API keys, private keys, or large binaries. GitHub Actions (`.github/workflows/ci.yml` + `scripts/ci_check.py`) also enforces automated `gitleaks` secret scanning, pure-ASCII gating on `colab/*.py`, and workspace `.gitkeep` privacy checks on every push and PR.
- **Runtime-only token injection**: Pass `HF_TOKEN` and `CIVITAI_TOKEN` strictly via `--env` at execution time—never hardcode or commit credentials in scripts.
- **Responsible use**: Never generate or train content involving minors or non-consensual likenesses of real people. Always run `colab stop -s <session>` when done to stop billing and wipe `/content/`.

---

## 🛠️ Troubleshooting

1. **Check background SSD preload progress**:
   ```bash
   colab download -s vid-gpu /content/preload.log preload.log
   ```
2. **`Connection was lost.` or `Read timed out.`**:
   - `cli/image.py`, `cli/video.py`, and `cli/train_lora.py` automatically restart the Colab kernel and retry up to 3 times if a connection drops before job submission.
   - If it drops **after** `Submitted prompt_id=...`, ComfyUI continues rendering in the background. Wait 1–2 minutes and pull the result manually:
     ```bash
     colab download -s vid-gpu /content/last_image.png ./images/out.png
     colab download -s vid-gpu /content/last_video.mp4 ./videos/out.mp4
     ```
   - Manual kernel reconnect:
     ```bash
     colab restart-kernel -s vid-gpu
     ```
3. **Missing node errors (e.g., `MiniMaxH3ImageToVideo` or `TextEncodeQwenImage21`)**:
   ```bash
   colab exec -s vid-gpu --env UPDATE_COMFY=1 --timeout 0 -f colab/server.py
   ```

---

## 💖 Acknowledgments & Open-Source Credits

This project is only possible thanks to the incredible open-source tools, models, and cloud infrastructure it builds upon:

- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** & **[Comfy-Org](https://huggingface.co/Comfy-Org)** — Fast, modular diffusion engine, clean `:8188` REST API, and ready-to-use quantized/split model packages.
- **[Google Colab](https://colab.research.google.com/)** & **[google-colab-cli](https://github.com/googlecolab/google-colab-cli)** — Accessible cloud GPUs and the official CLI that makes browserless, no-UI remote execution and file transfer effortless.
- **[ostris/ai-toolkit](https://github.com/ostris/ai-toolkit)** — Powering the Qwen-Image-2.1 Character LoRA training pipeline.
- **Open-Weight Model Teams** — **[Qwen Team](https://huggingface.co/Qwen)** (Qwen-Image-2.1 & Qwen3-VL), **[Alibaba Wan Team](https://huggingface.co/Wan-AI)** (Wan 2.2), **[MiniMax](https://huggingface.co/MiniMaxAI)** (MiniMax H3), and **[chatrlabs](https://huggingface.co/chatrlabs)**.
- **Hosting & Tooling Ecosystems** — **[Hugging Face](https://huggingface.co/)**, **[Civitai](https://civitai.com/)**, **[aria2](https://aria2.github.io/)**, and **[uv](https://github.com/astral-sh/uv)**.

---

## 📄 License

Released under the **MIT License** — see [LICENSE](./LICENSE).

All referenced open-weight models, LoRAs, and third-party workflows remain governed by their respective upstream licenses. Google Colab is a trademark of Google LLC, and ComfyUI belongs to Comfy Org; this project is not affiliated with either.
