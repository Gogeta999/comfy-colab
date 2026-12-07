# Comfy Colab CLI

**English** | [简体中文](./README.zh-CN.md)

A **no-UI** CLI toolkit for driving **ComfyUI** image generation, precision editing, video generation, and **Qwen-Image-2.1** LoRA fine-tuning on **Google Colab** GPUs directly from your local terminal.

No browser tabs, no manual node wiring, no Cloudflare/ngrok tunnels: run a single local command and get finished PNGs, MP4s, or trained `.safetensors` LoRAs downloaded straight back to your computer.

---

## Why This Exists

Running modern open-weight image, video, and LoRA training models (**Qwen-Image-2.1**, **Wan 2.2 14B**, **MiniMax H3**, **ostris/ai-toolkit**) locally requires 24–80 GB VRAM GPUs that most laptops and desktops do not have.

Traditional Colab + ComfyUI workflows usually mean keeping browser tabs alive, juggling flaky web tunnels, manually re-wiring huge node graphs, uploading images one by one, and risking personal photos or outputs piling up in Google Drive—or losing progress whenever a WebSocket drops.

By combining **[Google Colab](https://colab.research.google.com/)**'s official **[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)** with **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)**'s REST API, this project turns a cloud GPU into a clean, scriptable **no-UI** workstation:

* **Models-only Google Drive (`AI_Model/`)**: Stores weights read-only by default. Input photos, training datasets, and rendered outputs are **never** written to Drive unless you explicitly opt in (`--save-drive`).
* **Fast 16-thread SSD preloading**: On startup, `colab/server.py` pulls models into ephemeral Colab SSD (`/content/local_models/`) via 16-thread `aria2c` from HuggingFace CDN (~350–500 MB/s), with atomic Drive fallback—everything vanishes cleanly when you stop the runtime.
* **Zero local third-party Python dependencies**: Local CLI scripts (`cli/image.py`, `cli/video.py`, `cli/train_lora.py`) use only the Python 3.10+ standard library + `colab` CLI, with built-in disconnect recovery, batch processing, and optional Windows desktop notifications (auto-skipped on macOS/Linux).

---

## 1. Prerequisites & Quick Setup

### Minimum Google Colab & Google AI Plan Requirements

| Plan / Tier | Available GPUs | Workloads & Drive Storage Notes |
| --- | --- | --- |
| **Free Colab** *(Not enough)* | T4 (15 GB VRAM) only | Cannot run `L4` / `A100` GPUs, and the default 15 GB Google Drive cannot hold full model bundles. |
| **Colab Pay As You Go** (Compute Units) / **Colab Pro** / **Google AI Pro** *(Minimum)* | **`L4` (24 GB)** & **`A100` (40/80 GB)** | Minimum required for **Qwen-Image-2.1**, **Wan 2.2 14B I2V**, and **Character LoRA training**. **Google AI Pro** is the best all-in-one option (bundles Colab Compute Units + **2 TB Google Drive**); standalone **Colab Pay As You Go** or **Colab Pro** also requires enough Drive space (~20 GB for Qwen-Image-2.1 only, or **100 GB+ Google One** storage for Wan 2.2 + MiniMax H3). |
| **Colab Pro+** / **Google AI Ultra** *(High-end)* | **`G4`** / **`H100`** + background execution | Required for `G4` / `H100` GPUs, fastest renders (including **MiniMax H3**), and extended background execution. |

### Quick Setup

1. **Python 3.10+** and a qualifying **Google Colab / Google AI** plan from the table above.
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
4. **Download models once on a cheap CPU runtime** into Google Drive `AI_Model/` (see Section 5 for `HF_TOKEN` / `CIVITAI_TOKEN` options):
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

## 2. Project Layout

```text
comfy_colab/
├── cli/                         # Local CLI entry points (Python stdlib only)
│   ├── image.py                 # Qwen-Image-2.1 T2I / I2I Edit / Batch / LoRA
│   ├── video.py                 # Wan 2.2 14B I2V & MiniMax H3 T2V/I2V + stereo audio
│   ├── train_lora.py            # Qwen-Image-2.1 Character LoRA fine-tuning
│   └── notify.py                # Windows 10/11 desktop toast + chime (no-op on macOS/Linux)
├── colab/                       # Remote Colab scripts (100% pure ASCII)
│   ├── server.py                # ComfyUI setup, SSD preloader, :8188 no-UI API
│   ├── render_image.py          # Qwen-Image-2.1 remote worker
│   ├── render_video.py          # Wan 2.2 & MiniMax H3 remote worker
│   ├── train_lora.py            # ostris/ai-toolkit remote LoRA trainer
│   ├── download_qwen21.py       # CPU Colab downloader for Qwen-Image-2.1
│   └── download_video_models.py # CPU Colab downloader for Wan 2.2 / MiniMax H3 / Civitai
├── docs/
│   └── images/                  # README walkthrough screenshots + image-result.png showcase output
├── workflows/
│   └── 3in1_switch.json         # Browser ComfyUI 3-in-1 lazy-switch workflow
├── image.png                    # Optional sample input image for quick testing
├── assets/                      # Batch input folder (pre-created via .gitkeep)
├── images/                      # Rendered image outputs (pre-created via .gitkeep)
├── videos/                      # Rendered video outputs (pre-created via .gitkeep)
├── train_data/                  # LoRA training photo folder (pre-created via .gitkeep)
└── trained_loras/               # Trained LoRA artifacts & comparison grids (pre-created via .gitkeep)
```

| File / Folder | Purpose |
| --- | --- |
| `colab/server.py` | Installs/updates ComfyUI on Colab, mounts `AI_Model/`, preloads models to local SSD, and launches the no-UI `:8188` API server |
| `cli/image.py` + `colab/render_image.py` | Local CLI & Colab worker for **Qwen-Image-2.1 Omni** (T2I, multi-image precision editing, folder/list batching, custom LoRA stacking) |
| `cli/train_lora.py` + `colab/train_lora.py` | Local CLI & Colab trainer for **Qwen-Image-2.1 Character LoRA** via `ostris/ai-toolkit` (VLM auto-captioning, stepped comparison grid, loss curve) |
| `cli/video.py` + `colab/render_video.py` | Local CLI & Colab worker for **Wan 2.2 14B I2V** (4-step turbo + dual LoRA) and **MiniMax H3** (T2V/I2V + native stereo audio) |
| `colab/download_qwen21.py` | Cheap CPU Colab downloader for the Qwen-Image-2.1 Omni bundle (5 files, ~17.4 GB) into Drive |
| `colab/download_video_models.py` | Cheap CPU Colab downloader for MiniMax H3, Wan 2.2, and optional Civitai LoRAs/models into Drive |
| `cli/notify.py` | Zero-dependency Windows 10/11 desktop toast + chime helper (gracefully no-ops on macOS/Linux) |
| `workflows/3in1_switch.json` | Optional browser ComfyUI 3-in-1 lazy-switch workflow (FLUX / Illustrious / Z-Image) |
| `docs/images/` | Beginner walkthrough screenshots and Before/After showcase output (`image-result.png`) displayed in `README.md` and `README.zh-CN.md` |
| `image.png` | Optional sample input image at the repository root for quick-testing `cli/image.py` |
| `assets/`, `images/`, `videos/`, `train_data/`, `trained_loras/` | Pre-created local workspace & output folders (tracked via `.gitkeep`; all user files ignored by `.gitignore`) |

> **Encoding convention**: All remote Colab scripts executed via `colab exec -f` (`colab/*.py`) are strictly **100% pure ASCII** so `google-colab-cli` never hits locale decode errors on Windows (e.g., GBK).

---

## 3. Daily Usage

### Visual Quickstart

New to `comfy_colab`? Here is the full 4-command terminal walkthrough from a cold start to your first edited image using the optional sample [`image.png`](./image.png):

1. **Create a Colab GPU session (`L4`)**:
   ```bash
   colab new -s vid-gpu --gpu L4
   ```

   ![Step 1: Create a new Colab L4 GPU session](./docs/images/step1_new_session.png)

2. **Mount Google Drive (`AI_Model/`)**:
   ```bash
   colab drivemount -s vid-gpu
   ```
   Complete the browser OAuth prompt and press `Enter` in the terminal until `Mounted at /content/drive` appears.

   ![Step 2: Authorize and mount Google Drive](./docs/images/step2_drivemount.jpg)

3. **Boot the no-UI ComfyUI API server & preload models**:
   ```bash
   colab exec -s vid-gpu --timeout 0 -f colab/server.py
   ```
   Wait until `ComfyUI API is READY at http://127.0.0.1:8188` and `Server is ready! Run cli/image.py or cli/video.py from your PC.` appear.

   ![Step 3: Boot the ComfyUI API server on Colab](./docs/images/step3_server_boot.png)

4. **Run your first image edit from your local terminal**:
   ```bash
   python cli/image.py --image "image.png" --prompt "Keep the person's face, hair, and pose identical, change her bikini to red bikini"
   ```
   Replace `--prompt` with any English or Chinese edit instruction; the finished PNG automatically downloads to `images/`.

   ![Step 4: Run cli/image.py against image.png](./docs/images/step4_run_image.png)

**Before / After Showcase**:

| Input (`image.png`) | Output (`docs/images/image-result.png`) |
| :---: | :---: |
| <img src="./image.png" alt="Sample input image" width="320" /> | <img src="./docs/images/image-result.png" alt="Sample edited output" width="320" /> |

---

### Step 1: Boot Colab & Start the No-UI Engine

> Run these 3 commands once per new GPU session (~1–2 min). If `colab sessions` shows `vid-gpu` is still active, skip straight to Step 2 or Step 3.

```bash
colab new -s vid-gpu --gpu L4
colab drivemount -s vid-gpu
colab exec -s vid-gpu --timeout 0 -f colab/server.py
```

* Use `--gpu L4` (24 GB) for **Qwen-Image-2.1** and **Wan 2.2 14B I2V**.
* Use `--gpu A100` or `--gpu G4` for fastest renders or **MiniMax H3** (33B).
* **Built-in SSD preloading (`PRELOAD=qwen,wan22` by default)**: Preloads Qwen 2.1 (~17.4 GB) synchronously via 16-thread HF CDN (~40s) so `cli/image.py` is immediately ready, while preloading Wan 2.2 14B (~36.5 GB) atomically in the background.
  * Skip preloading: `--env PRELOAD=none`
  * Preload Wan 2.2 only: `--env PRELOAD=wan22`
  * Also preload MiniMax H3 (A100/G4): `--env PRELOAD=qwen,wan22,minimax`
  * Force Drive copy instead of HF CDN: `--env PRELOAD_FROM_DRIVE=1`
  * Optional HuggingFace token (avoids Colab IP rate limits): `--env HF_TOKEN=hf_xxx`

---

### Step 2: Image Generation & Editing (`cli/image.py` — Qwen-Image-2.1 Omni)

* **Single-image precision edit (8-step Turbo default, supports English & Chinese prompts)**:
  ```bash
  python cli/image.py --image "portrait.jpg" --prompt "Keep the person's face, hair, and pose identical, change her outfit to a red cashmere sweater"
  ```
* **Multi-image reference edit** (repeat `-i`):
  ```bash
  python cli/image.py -i "person.png" -i "outfit.png" --prompt "Dress the person from image 1 in the outfit from image 2"
  ```
* **Use an image already on Google Drive `AI_Model/`** (skips upload):
  ```bash
  python cli/image.py --drive-image "outputs/ComfyUI_00001_.png" --prompt "Your edit instruction"
  ```
* **Text-to-Image (omit `--image`; use `--steps 4` for 4-step Turbo)**:
  ```bash
  python cli/image.py --prompt "Cinematic sunlit street portrait, 50mm lens, natural skin texture" --steps 4
  ```
* **Full 35-step non-Turbo sampling**:
  ```bash
  python cli/image.py --image "portrait.jpg" --prompt "..." --no-turbo
  ```
* **Apply custom trained LoRA(s)** (Drive/ComfyUI filename or local `.safetensors` path; default strength `0.9`):
  ```bash
  python cli/image.py --lora "my_char_v1.safetensors" --lora-strength 0.9 -p "candid photo of ohwx woman in a red evening dress at a sunlit cafe"
  ```
  *(Stack multiple LoRAs with per-LoRA weights, e.g. `--lora "my_char_v1.safetensors:0.85" --lora "style.safetensors:0.5"`. For maximum identity fidelity with custom LoRAs, try `--no-turbo --steps 25 --cfg 3.0`.)*

**Batch Folder / Job List (`--input-dir` / `--list` / `--count`)**:
* **Batch a whole folder** (sorted by filename; completed inputs move to `assets_finished/`, failed ones stay in `assets/` for easy resume):
  ```bash
  python cli/image.py --input-dir assets --prompt "Your shared edit instruction"
  ```
* **Per-image prompt list** (`jobs.txt` format: `path | custom prompt`, `#` for comments):
  ```bash
  python cli/image.py --list jobs.txt
  ```
* **Multiple variations per input** (uploads each input once, then iterates seeds):
  ```bash
  python cli/image.py --input-dir assets --prompt "..." --count 3 -o images/batch1
  ```

**Key flags (`cli/image.py`)**: `-s/--session`, `--input-dir`, `--done-dir`, `--keep-input`, `--list`, `--count`, `--stop-on-error`, `--steps` (`8` / `4` / `35`), `--cfg`, `--no-turbo`, `--resolution` (`1024`), `--width`, `--height`, `--seed`, `--lora`, `--lora-strength`, `--save-drive`, `--no-notify`, `-o/--out`.

---

### Step 3: Video Generation (`cli/video.py` — Wan 2.2 14B & MiniMax H3)

* **Wan 2.2 14B Image-to-Video (4-step turbo default)**:
  ```bash
  python cli/video.py --mode wan22 --image "portrait.jpg" --prompt "slow cinematic camera push in, natural motion"
  ```
* **Quick 3-second test render**:
  ```bash
  python cli/video.py --mode wan22 --image "portrait.jpg" --seconds 3 --prompt "gentle smile, hair swaying in the breeze"
  ```
* **MiniMax H3 Text-to-Video or Image-to-Video (native 24fps stereo audio; add `-i` for I2V)**:
  ```bash
  python cli/video.py --mode minimax --image "images/output.png" --prompt "She turns toward the window and laughs softly. Audio: light rain on glass, warm laughter"
  ```

**Key flags (`cli/video.py`)**: `--mode` (`wan22` | `minimax`), `--seconds` (`5.0`), `--nsfw` (optional Drive extension LoRAs: `NSFW-22-H/L-e8` for `wan22`, `M3_Unlocked_V3.2_B` for `minimax`), `--nsfw-strength` (`0.85`), `--lora-high`, `--lora-low`, `--no-turbo`, `--minimax-steps` (`4` | `8`), `--save-drive`, `--no-notify`, `-o/--out`.

---

### Step 4: Character LoRA Fine-Tuning (`cli/train_lora.py` — Qwen-Image-2.1)

Prepare **8–15 varied photos** of one subject (different outfits, lighting, angles) and run a full automated pipeline: **private zip upload → VLM auto-captioning → checkpoint & fixed-seed preview every 100 steps → local comparison grid, loss curve, and `.safetensors` LoRA**.

* **Privacy boundary**: Training photos stay strictly in ephemeral Colab SSD (`/content/train_data/`) and are **never** copied to Google Drive. Only the resulting LoRA `.safetensors` weights are backed up to `AI_Model/loras/Qwen-Image/` and pulled to `trained_loras/<name>/`.

```bash
# Place 8-15 varied photos into train_data/

colab new -s train-gpu --gpu L4
colab drivemount -s train-gpu
python cli/train_lora.py --data-dir train_data --name my_char_v1 --trigger "ohwx woman"
```

Outputs in `trained_loras/my_char_v1/`:
* `comparison_grid.png` — Side-by-side fixed-seed progression (`Step 0 → 100 → 200 → 300 → 400 → 500`)
* `loss_curve.png` + `loss_history.csv` — Smoothed loss trend and raw per-step metrics
* `captions_summary.txt` — Auto-generated VLM captions
* `my_char_v1.safetensors` — Final LoRA weights (intermediate step checkpoints are also saved in Drive `AI_Model/loras/Qwen-Image/my_char_v1/`)

**Tuning tips**:
* Judge checkpoints by **`comparison_grid.png`**, not raw loss alone (Flow-Matching loss naturally oscillates; overly flat loss usually means overfitting).
* **Sweet spot** is often **Step 200–400** (strong likeness while freely adapting to new clothes/scenes).
* Key knobs: `--base` (`official` default or `uncensored` to match `cli/image.py`'s default base), `--trigger`, `--lr` (`1e-4` default; lower to `5e-5` if overfitting fast), `--rank` (`16` default; `32` for fine detail), `--steps` (`500` default; `800` for >25 photos).

When finished, stop the training runtime to destroy `/content/train_data/` and stop billing:
```bash
colab stop -s train-gpu
```

---

### Step 5: Stop Your GPU Runtime

Always shut down when done to save Colab compute units:

```bash
colab stop -s vid-gpu
colab sessions
colab usage
```

---

## 4. Google Drive `AI_Model/` Layout

All models live under Google Drive `MyDrive/AI_Model/` (auto-mapped via `extra_model_paths.yaml` by `colab/server.py`):

* **Qwen-Image-2.1 Omni** (via `colab/download_qwen21.py`):
  * `diffusion_models/Qwen-Image/qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors` (6.76 GB)
  * `text_encoders/qwen3vl_8b_int8_convrot.safetensors` (8.71 GB)
  * `vae/qwen_image_2.1_vae_bf16.safetensors` (0.63 GB)
  * `loras/Qwen-Image/chatrlabs-omni-turbo-8step-fp32.safetensors` & `4step` (0.63 GB each)
* **Wan 2.2 14B I2V** (via `colab/download_video_models.py`):
  * `diffusion_models/Wan2.2/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` & `low_noise` (13.31 GB each)
  * `loras/Wan2.2/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` & `low_noise` (1.14 GB each); optional custom LoRAs (e.g., `NSFW-22-H-e8.safetensors` / `NSFW-22-L-e8.safetensors` via `CIVITAI_SPEC` or manual upload)
  * `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` (6.27 GB)
  * `vae/wan_2.1_vae.safetensors` (0.24 GB)
* **MiniMax H3** (via `colab/download_video_models.py`):
  * `diffusion_models/MiniMax-H3/minimax_h3_fl2va_pruned_w6a8.safetensors` (14.89 GB)
  * `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (14.61 GB)
  * `vae/minimax_h3_video_vae_int8_convrot.safetensors` (2.62 GB) & `minimax_h3_audio_vae_fp32.safetensors` (0.56 GB)
  * `loras/MiniMax-H3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` & `4step` (1.82 GB each); optional custom LoRAs (e.g., `M3_Unlocked_V3.2_B.safetensors`)
* **Optional Web Workflow Models** (`workflows/3in1_switch.json`):
  * `checkpoints/FLUX/flux1-dev-fp8.safetensors`, `checkpoints/Illustrious/Illustrious-XL-v2.0.safetensors`, `diffusion_models/Z-Image/z_image_turbo_bf16.safetensors`, `text_encoders/qwen_3_4b_fp8_mixed.safetensors`, `vae/ae.safetensors`

---

## 5. Downloading Models on a Cheap CPU Runtime (HF & Civitai Tokens)

Use an inexpensive CPU Colab runtime to download models into Google Drive, then stop it immediately:

```bash
colab new -s model-dl
colab drivemount -s model-dl
colab exec -s model-dl --timeout 0 -f colab/download_qwen21.py
colab exec -s model-dl --timeout 0 -f colab/download_video_models.py
colab stop -s model-dl
```

* **Optional HuggingFace Token** (if a shared Colab IP is rate-limited or you add gated HF models):
  Pass `--env HF_TOKEN=hf_xxx` at runtime—**never hardcode tokens in files** (supported by `colab/download_qwen21.py`, `colab/download_video_models.py`, and `colab/server.py`):
  ```bash
  colab exec -s model-dl --timeout 0 --env HF_TOKEN=hf_xxx -f colab/download_qwen21.py
  ```
* **Downloading Civitai Models / Custom LoRAs (`CIVITAI_TOKEN` + `CIVITAI_SPEC`)**:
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

## 6. Troubleshooting

1. **Check background SSD preload progress**:
   ```bash
   colab download -s vid-gpu /content/preload.log preload.log
   ```
2. **`Connection was lost.` or `Read timed out.`**:
   * `cli/image.py`, `cli/video.py`, and `cli/train_lora.py` automatically restart the Colab kernel and retry up to 3 times if a connection drops before job submission.
   * If it drops **after** `Submitted prompt_id=...`, ComfyUI continues rendering in the background. Wait 1–2 minutes and pull the result manually:
     ```bash
     colab download -s vid-gpu /content/last_image.png ./images/out.png
     colab download -s vid-gpu /content/last_video.mp4 ./videos/out.mp4
     ```
   * Manual kernel reconnect: `colab restart-kernel -s vid-gpu`
3. **Missing node errors (e.g., `MiniMaxH3ImageToVideo` or `TextEncodeQwenImage21`)**:
   ```bash
   colab exec -s vid-gpu --env UPDATE_COMFY=1 --timeout 0 -f colab/server.py
   ```
4. **Safety & Responsible Use**:
   * Outputs stay local by default and never touch Google Drive.
   * Never generate or train content involving minors or non-consensual likenesses of real people.
   * Always run `colab stop -s <session>` when done to stop billing and wipe `/content/`.

---

## Acknowledgements

This project is only possible thanks to the incredible open-source tools and cloud infrastructure it builds upon:

* **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** & **[Comfy-Org](https://huggingface.co/Comfy-Org)** — Huge thanks for building the fast, modular diffusion engine, its clean REST API, and ready-to-use quantized/split model packages.
* **[Google Colab](https://colab.research.google.com/)** & **[google-colab-cli](https://github.com/googlecolab/google-colab-cli)** — Huge thanks for accessible cloud GPUs and the official CLI that makes browserless, no-UI remote execution and file transfer effortless.
* **[ostris/ai-toolkit](https://github.com/ostris/ai-toolkit)** — For the Qwen-Image-2.1 LoRA training pipeline.
* **Open-Weight Model Communities** — Thanks to the **Qwen Team** (Qwen-Image-2.1 & Qwen3-VL), **Wan Team** (Wan 2.2), **MiniMax** (MiniMax H3), **chatrlabs**, and the broader **HuggingFace** and **Civitai** communities.

---

## License

MIT License — see [LICENSE](./LICENSE).
