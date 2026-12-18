<p align="center">
  <img src="./docs/images/logo.svg" width="96" height="96" alt="Comfy Colab CLI Logo" />
</p>

<h1 align="center">Comfy Colab CLI</h1>

<p align="center">
  <strong>无 UI 的 Google Colab 命令行工具箱 —— 直接在本地终端遥控远端 GPU 运行 ComfyUI 生图、精准改图、生视频与 Qwen-Image-2.1 角色 LoRA 微调。</strong>
</p>

<p align="center">
  <a href="./README.md">English</a> • <b>简体中文</b>
</p>

<p align="center">
  <a href="https://github.com/Gogeta999/comfy_colab/actions/workflows/ci.yml"><img src="https://github.com/Gogeta999/comfy_colab/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-f59e0b" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3b82f6?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Colab-L4%20%7C%20A100%20%7C%20G4-F9AB00?logo=googlecolab&logoColor=white" alt="Colab L4 | A100 | G4" />
  <img src="https://img.shields.io/badge/Engine-ComfyUI%20No--UI%20API-10b981" alt="Engine: ComfyUI No-UI API" />
  <img src="https://img.shields.io/badge/Local%20Deps-Python%20Stdlib%20Only-8b5cf6" alt="Local Deps: Python Stdlib Only" />
</p>

---

> [!IMPORTANT]
> **仅限个人使用。** Colab 算力归属于你本人的 Google 账号，请勿对外转售或共享算力，以免违反 Google Colab 服务条款导致封号。本项目与 Google 及 Comfy Org 无官方关联。

## 📖 项目概览

如今主流的开源图像、视频与角色 LoRA 微调模型（**Qwen-Image-2.1**、**Wan 2.2 14B**、**MiniMax H3** 等）动辄需要 24–80 GB 显存，普通笔记本和家用显卡很难本地流畅驾驭。**Comfy Colab CLI** 让你无需打开浏览器、无需手连 ComfyUI 节点、也无需折腾 Cloudflare / ngrok 隧道，在本地终端用一条命令就能驱动远端 Colab GPU 完成生图、精准改图、生视频与角色 LoRA 训练，成品自动拉回本地电脑。

> [!NOTE]
> 借助 **[Google Colab](https://colab.research.google.com/)** 官方推出的 **[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)** 与 **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** 的 `:8188` REST API，本项目把云端 GPU 封装成一座**无浏览器、无隧道、零第三方本地 Python 依赖**的可脚本化无 UI 命令行工作站（全部本地 CLI 仅依赖 Python 3.10+ 标准库）。

| 支柱 | 你能获得什么 | 实现方式 |
| :--- | :--- | :--- |
| **1 · 无 UI 本地命令行** | 在同一个本地终端内完成文生图、多图精准改图、图生/文生视频与角色 LoRA 训练 | 纯 Python 标准库 CLI 借助 `colab exec` / `upload` / `download` 直连远端 ComfyUI `:8188` REST API |
| **2 · 隐私优先存储** | 个人原图、训练照片与输出成品**默认绝不写入 Google Drive** | Google Drive `AI_Model/` 仅存模型且默认只读；任务输入与训练数据仅驻留临时盘 `/content/`，关机即销毁 |
| **3 · 16 线程 SSD 预热** | 开机约 40 秒即可开始出图，切换模型仅需数秒 | `colab/server.py` 启动时通过 16 线程 `aria2c` 走 Hugging Face CDN（~350–500 MB/s）拉入 `/content/local_models/`，失败自动回退 Drive |
| **4 · 批量与自动恢复** | 整目录挂机出图、断连自动恢复、训练效果直观对比 | 原生支持文件夹断点归档与清单批处理、断连自动重启内核重试（最多 3 次）、每 100 步 LoRA 对比网格与 Windows 桌面弹窗提示音 |

---

## 🖼️ 效果展示与新手图文演示

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="./image.png" width="320" alt="示例原图（image.png）" /><br />
      <sub><b>原图（Before）</b> · 仓库自带示例原图 <code>image.png</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/images/image-result.png" width="320" alt="示例改图效果（docs/images/image-result.png）" /><br />
      <sub><b>效果图（After）</b> · <code>docs/images/image-result.png</code>（脸部、发型与姿势保持一致）</sub>
    </td>
  </tr>
</table>

| 演示项目 | 实际配置 |
| :--- | :--- |
| **执行命令** | `python cli/image.py --image "image.png" --prompt "Keep the person's face, hair, and pose identical, change her bikini to red bikini"` |
| **推理模型** | **Qwen-Image-2.1 Omni**（`INT8-ConvRot` 量化底模 + 8 步 Turbo LoRA） |
| **运行 GPU** | **Colab L4（24 GB 显存）** + `/content/local_models/` SSD 预热 |
| **隐私边界** | 原图仅上传至远端临时盘 `/content/`，成品 PNG 自动下载至本地 `images/`，全程不写入 Google Drive |

### 4 步终端上手流程

第一次使用？下面展示从冷启动 Colab GPU 到使用仓库自带示例图 [`image.png`](./image.png) 跑通第一条改图命令的完整 4 步操作（可将第 4 步的 `--prompt` 替换为任意中文或英文指令，渲染完成后成品 PNG 会自动拉回本地 `images/` 目录）：

```bash
# 1. 申请 Colab L4 GPU 会话
colab new -s vid-gpu --gpu L4

# 2. 按终端提示在浏览器授权并挂载 Google Drive（等待出现 Mounted at /content/drive）
colab drivemount -s vid-gpu

# 3. 启动远端无 UI ComfyUI 引擎并自动预热模型（等待 ComfyUI API is READY at http://127.0.0.1:8188）
colab exec -s vid-gpu --timeout 0 -f colab/server.py

# 4. 在本地终端运行第一条改图命令（支持任意中文或英文提示词）
python cli/image.py --image "image.png" --prompt "Keep the person's face, hair, and pose identical, change her bikini to red bikini"
```

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="./docs/images/step1_new_session.png" width="100%" alt="第 1 步：创建 Colab L4 GPU 会话" /><br />
      <sub><b>① 申请 Colab L4 GPU 会话</b> · <code>colab new -s vid-gpu --gpu L4</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/images/step2_drivemount.jpg" width="100%" alt="第 2 步：授权并挂载 Google Drive" /><br />
      <sub><b>② 授权并挂载 Google Drive</b> · 完成授权直至显示 <code>Mounted at /content/drive</code></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/images/step3_server_boot.png" width="100%" alt="第 3 步：启动 Colab 无 UI ComfyUI API 服务" /><br />
      <sub><b>③ 启动无 UI ComfyUI API 服务</b> · 等待 <code>Server is ready!</code> 就绪提示</sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/images/step4_run_image.png" width="100%" alt="第 4 步：使用 image.png 运行 cli/image.py" /><br />
      <sub><b>④ 运行第一条改图命令</b> · 渲染完成自动拉回成品至本地 <code>images/</code></sub>
    </td>
  </tr>
</table>

---

## 💡 为什么选择 Comfy Colab CLI？

| 维度 | ❌ 传统 Colab 网页 + ComfyUI 节点界面 | ⚡ Comfy Colab CLI |
| :--- | :--- | :--- |
| **触发与交互** | 需全程守着浏览器标签页、手工连线复杂节点图，逐张手动上传原图与下载成品 | 本地终端一行命令触发，无浏览器、无节点连线，成品自动拉回本地目录 |
| **连接稳定性** | 依赖不稳定的 Cloudflare / ngrok 隧道，标签页休眠或 WebSocket 断开即白跑 | 直连官方 `google-colab-cli`，零隧道；断连自动清理卡死进程、`restart-kernel` 并重试（最多 3 次） |
| **隐私与云盘整洁度** | 个人原图、训练照与成品容易散落在 Google Drive 中，既占空间又难清理 | Google Drive `AI_Model/` 仅存模型且默认只读；个人素材与成品仅存本地或临时盘 `/content/`（关机即销毁） |
| **模型加载速度** | 直接通过 Google Drive FUSE 缓慢读取大模型，冷启动与切模型等待时间长 | 开机 16 线程 `aria2c` 走 Hugging Face CDN（~350–500 MB/s）预热至本地 SSD，失败自动回退 Drive |
| **批量出图与 LoRA 训练** | 多图批处理与角色 LoRA 微调需手工反复改参数、切笔记本、人肉盯进度 | 原生支持文件夹断点续跑、清单多提示词批处理，以及 VLM 自动打标 + 每 100 步对比网格微调 |
| **本地依赖** | 常需折腾本地虚拟环境、第三方包冲突或浏览器扩展 | 仅需 Python 3.10+ 标准库与 `google-colab-cli`，零第三方本地 Python 依赖 |

---

## ✨ 核心特性

- **零第三方本地 Python 依赖**：所有 `cli/*.py` 均仅使用 Python 3.10+ 标准库编写，本地只需安装官方 `google-colab-cli`。
- **16 线程 SSD 高速预热 + 原子回退**：`colab/server.py` 启动后优先通过 16 线程 Hugging Face CDN（~350–500 MB/s）将 **Qwen-Image-2.1（~17.4 GB）** 拉入 `/content/local_models/`（约 40 秒即可出图），同时后台静默预热 **Wan 2.2 14B（~36.5 GB）**；私有 LoRA 从 Drive 拷贝，公开模型走 CDN，失败自动无缝回退 Drive。
- **Qwen-Image-2.1 Omni 生图与精准指令改图**：支持中英文提示词、单图/多图参考编辑、直接引用 Drive 图片、4 步/8 步 Turbo 与 35 步原版高质量采样、多自训 LoRA 权重叠加，以及 `--input-dir` 断点归档与 `--list` 清单批处理。
- **双视频模型引擎（Wan 2.2 14B & MiniMax H3）**：支持 **Wan 2.2 14B I2V**（默认 4 步 LightX2V 加速与双 LoRA）以及 **MiniMax H3**（文生/图生二合一 + 原生 24fps 立体声，4 步/8 步 Turbo），可直接承接 `cli/image.py` 成品一条龙转视频。
- **一站式角色 LoRA 微调流水线**：集成 `ostris/ai-toolkit`，只需 8–15 张角色照片即可自动完成打包私密上传、VLM 英文打标、每 100 步同种子对比网格（`comparison_grid.png`）、Loss 曲线绘制（`loss_curve.png`）、权重备份 Drive 与本地拉取。
- **断连自动恢复与 Windows 桌面通知**：内置卡死子进程强杀 + `colab restart-kernel` 最多 3 次自动重试；任务完成后 Windows 10/11 自动弹出桌面通知并播放提示音（macOS / Linux 自动静默跳过）。
- **低成本 CPU 下载与可选 Token 支持**：支持先开便宜 CPU 实例配合 `--env HF_TOKEN` 与 `--env CIVITAI_TOKEN` / `CIVITAI_SPEC` 补全 Hugging Face 受限模型或 Civitai 自定义 LoRA，绝不白耗 GPU 算力点。
- **内置密钥与大文件防泄露护栏**：仓库预置 `.gitignore`、`.gitleaks.toml`、`.gitleaksignore` 与 `.pre-commit-config.yaml`，提交前自动拦截误写入的 Token、私钥和超大文件。

---

## ☁️ Google Colab / Google AI 最低订阅要求

| 订阅方案 | 可用 GPU | 适用场景与云盘空间说明 |
| :--- | :--- | :--- |
| **Colab 免费版** *（不够用）* | 仅 T4（15 GB 显存） | 无法申请 `L4` / `A100` GPU，且默认 15 GB Google Drive 存不下完整模型包。 |
| **Google AI Plus** *（最低门槛一站式）* / **Colab Pay As You Go**（按量付费） | **`L4`（24 GB）** 与 **`A100`（40/80 GB）** | 运行 **Qwen-Image-2.1**、**Wan 2.2 14B 图生视频** 及轻度 **角色 LoRA 微调** 的最低可用门槛。**Google AI Plus** 每月自带 **50 个 Colab 算力点**（约可跑 25–29 小时 `L4`）+ **200–400 GB+ Google Drive**（足够放全套约 90 GB 模型；需支持 Colab 权益地区的正式付费订阅，不含试用期）。单独使用 **Colab Pay As You Go** 时还需备足 Drive 空间（仅存 Qwen-Image-2.1 约需 **20 GB**；若全套存放 Wan 2.2 + MiniMax H3 需 **100 GB+ Google One**）。 |
| **Colab Pro** / **Google AI Pro** *（主力推荐）* | **`L4`（24 GB）** 与 **`A100`（40/80 GB）** | 适合高频出图、生视频与练 LoRA：**Google AI Pro** 自带 **每月 200 个 Colab 算力点** + **2 TB+ Google Drive**；单独订阅 **Colab Pro** 每月含 **100 个算力点**（若存全套视频模型需配合 Google One 云盘扩容）。 |
| **Colab Pro+** / **Google AI Ultra** *（进阶高速）* | **`G4`** / **`H100`** + 后台持续运行 | 申请 `G4` / `H100` GPU、追求最快出片速度（含 **MiniMax H3**）、更高月度算力点及后台持续运行所需方案。 |

---

## 🚀 快速安装

1. **准备 Python 与订阅账号**：确认本地已安装 **Python 3.10+**，并拥有满足上表要求的 **Google Colab / Google AI** 订阅账号。
2. **安装并认证 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)**：
   ```bash
   # 方式 A：使用 uv（推荐）
   uv tool install google-colab-cli

   # 方式 B：使用 pip
   pip install -r requirements.txt
   ```
   按 `google-colab-cli` 文档完成 Google 账号授权后，运行 `colab sessions` 确认命令行正常工作。
3. **克隆本仓库**：
   ```bash
   git clone https://github.com/Gogeta999/comfy_colab.git
   cd comfy_colab
   ```
4. **用便宜 CPU 机一次性下载模型**（可选，将权重拉入 Google Drive `AI_Model/`；如需传入 HF / Civitai Token，详见下方「📦 模型下载与可选 Token 配置」一节）：
   ```bash
   colab new -s model-dl
   colab drivemount -s model-dl
   colab exec -s model-dl --timeout 0 -f colab/download_qwen21.py
   colab exec -s model-dl --timeout 0 -f colab/download_video_models.py
   colab stop -s model-dl
   ```
5. **（可选）开启本地防密钥泄露钩子**：
   仓库内置 `.gitleaks.toml`、`.gitleaksignore` 和 `.pre-commit-config.yaml`，可在 `git commit` 前自动拦截误写入的 HF / Civitai Token、私钥或超大文件：
   ```bash
   pip install pre-commit
   pre-commit install
   ```

---

## 🧩 支持的模型与工作流

| 任务 | 模型 / 引擎 | 推荐 GPU | 约占体积 | 对应脚本 / 文件 |
| :--- | :--- | :--- | :--- | :--- |
| **文生图 / 多图精准改图** | **Qwen-Image-2.1 Omni**（`INT8-ConvRot` + 4/8 步 Turbo） | `L4`（24 GB）起 | ~17.4 GB（5 个文件） | `cli/image.py` + `colab/render_image.py` |
| **图生视频（I2V）** | **Wan 2.2 14B I2V**（FP8 + 4 步 LightX2V 双 LoRA） | `L4`（24 GB）起 | ~36.5 GB | `cli/video.py --mode wan22` + `colab/render_video.py` |
| **文生/图生视频 + 立体声** | **MiniMax H3**（33B W6A8 + 原生 24fps 立体声） | `A100` / `G4` | ~36.3 GB | `cli/video.py --mode minimax` + `colab/render_video.py` |
| **角色 LoRA 微调训练** | **Qwen-Image-2.1** + **`ostris/ai-toolkit`**（VLM 自动打标） | `L4`（24 GB）起 | 复用底模 + 仅回传 `.safetensors` | `cli/train_lora.py` + `colab/train_lora.py` |
| **连载漫画 CLI 与本地工作台** | **Qwen-Image-2.1 Omni**（默认主力，多图角色一致）+ **Illustrious / SDXL** 双引擎 | `L4`（24 GB）起 | 复用 Qwen-2.1 或 ~7.9 GB 漫画包 | `cli/manga.py` + `cli/manga_web.py` + `colab/render_manga.py` |
| **私有 LLM OpenAI API 与网页对话** | **Qwen4-35B-A3B Uncensored GGUF**（官方 CUDA 预编译 `llama-server` + PLE 内存卸载 + Repair LoRA + 视觉） | `L4`（24 GB）起 | ~29.8 GB（`AD-IQ3_S` v6） | `cli/llm.py` + `colab/llm_server.py` |
| **可选网页端三合一工作流** | **FLUX / Illustrious / Z-Image** 懒加载切换工作流 | 视所选底模而定 | 按需自备底模 | `workflows/3in1_switch.json` |

<details>
<summary><b>📂 查看 Google Drive <code>MyDrive/AI_Model/</code> 完整模型文件清单</b></summary>

所有模型统一放在 Google Drive `MyDrive/AI_Model/` 下（`colab/server.py` 会自动生成 `extra_model_paths.yaml` 映射）：

- **生图 / 改图 — Qwen-Image-2.1 Omni**（运行 `colab/download_qwen21.py` 自动下载）：
  - `diffusion_models/Qwen-Image/`：`qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors`（6.76 GB）
  - `text_encoders/`：`qwen3vl_8b_int8_convrot.safetensors`（8.71 GB）
  - `vae/`：`qwen_image_2.1_vae_bf16.safetensors`（0.63 GB）
  - `loras/Qwen-Image/`：`chatrlabs-omni-turbo-8step-fp32.safetensors`（0.63 GB）、`chatrlabs-omni-turbo-4step-fp32.safetensors`（0.63 GB）
- **视频模型 — Wan 2.2 14B I2V**（运行 `colab/download_video_models.py` 自动下载）：
  - `diffusion_models/Wan2.2/`：`wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors`（13.31 GB）、`wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors`（13.31 GB）
  - `loras/Wan2.2/`：`wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors`（1.14 GB）、`low_noise`（1.14 GB）；可选自定义 LoRA（如 `--nsfw` 对应的 `NSFW-22-H-e8.safetensors` / `NSFW-22-L-e8.safetensors` 可通过 `CIVITAI_SPEC` 下载或自行放入）
  - `text_encoders/`：`umt5_xxl_fp8_e4m3fn_scaled.safetensors`（6.27 GB）
  - `vae/`：`wan_2.1_vae.safetensors`（0.24 GB）
- **视频模型 — MiniMax H3**（运行 `colab/download_video_models.py` 自动下载）：
  - `diffusion_models/MiniMax-H3/`：`minimax_h3_fl2va_pruned_w6a8.safetensors`（14.89 GB）
  - `text_encoders/`：`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（14.61 GB）
  - `vae/`：`minimax_h3_video_vae_int8_convrot.safetensors`（2.62 GB）、`minimax_h3_audio_vae_fp32.safetensors`（0.56 GB）
  - `loras/MiniMax-H3/`：`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`（1.82 GB）、`minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`（1.82 GB）；可选扩展 LoRA（如 `M3_Unlocked_V3.2_B.safetensors`）
- **网页工作流可选底模**（用于 `workflows/3in1_switch.json`）：
  - `checkpoints/FLUX/`：`flux1-dev-fp8.safetensors`
  - `checkpoints/Illustrious/`：`Illustrious-XL-v2.0.safetensors`
  - `diffusion_models/Z-Image/`：`z_image_turbo_bf16.safetensors`
  - `text_encoders/`：`qwen_3_4b_fp8_mixed.safetensors`；`vae/`：`ae.safetensors`

</details>

---

## ⚡ 日常使用流程

先进入项目根目录：

```bash
cd comfy_colab
```

> [!TIP]
> **新手推荐使用智能引导启动器（支持中英文一键切换）**：自动检测 `colab` 环境、活跃会话与 `.env` 密钥状态，用 `1、2、3` 编号手把手引导你完成首次模型下载、启动 GPU、打开漫画工作台、生图/生视频与一键关机：
> ```bash
> python cli/start.py            # 启动后可按 1/2 选语言，主菜单按 L 随时中英文切换
> python cli/start.py --lang zh  # 直接以简体中文进入
> ```

### ① 开机并启动无 UI 引擎

> [!TIP]
> 如果上次已经 `colab stop -s vid-gpu` 关机，按下面 3 步开新机（约 1–2 分钟）；如果通过 `colab sessions` 看到 `vid-gpu` 仍在运行，直接跳到第 ②/③ 步即可。

```bash
colab new -s vid-gpu --gpu L4
colab drivemount -s vid-gpu
colab exec -s vid-gpu --timeout 0 -f colab/server.py
```

- **GPU 选型**：
  - 跑 **Wan 2.2 14B I2V** 或 **Qwen-Image-2.1**：用 `--gpu L4`（24 GB）即可。
  - 想要最快出片或跑 **MiniMax H3**（33B）：将第一行改为 `--gpu A100` 或 `--gpu G4`。
  - `colab drivemount -s vid-gpu` 按终端提示在浏览器授权一次挂载即可。
- **本地 SSD 自动加速预热（已内置）**：`colab/server.py` 启动后会自动先通过 **16 线程 Hugging Face CDN（~350–500 MB/s）** 把 **Qwen 2.1（~17.4 GB）** 拉进本地高速盘 `/content/local_models/`（约 40 秒），然后**立刻开放 `cli/image.py`**；同时后台静默把 **Wan 2.2 14B（~36.5 GB）** 原子预热进本地盘（自定义私有 LoRA 自动从 Drive 拷贝，公开模型走 CDN，失败自动回退 Drive）。来回切模型只需几秒，无需重开引擎。
- **可选预热开关**（默认 `PRELOAD=qwen,wan22`）：
  - 跳过预热：`colab exec -s vid-gpu --env PRELOAD=none --timeout 0 -f colab/server.py`
  - 只预热 Wan 2.2：`--env PRELOAD=wan22`
  - 预热漫画模型包（Illustrious 底模 + 漫画 LoRA）：`--env PRELOAD=manga`（如需 Qwen-2.1 局部精修可用 `--env PRELOAD=manga,qwen`）
  - 连 MiniMax H3 一起预热（A100 / G4）：`--env PRELOAD=qwen,wan22,minimax`
  - 强制全从 Drive 拷贝不走 HF CDN：`--env PRELOAD_FROM_DRIVE=1`
  - 如遇 Hugging Face 限流可附带 Token：`--env HF_TOKEN=hf_xxx`

### ② 生图 / 精准指令改图（`cli/image.py`）

- **单图精准指令改图**（默认 8 步 Turbo，支持中英文）：
  ```bash
  python cli/image.py --image "portrait.jpg" --prompt "保持人物的脸部特征、发型和姿势完全不变，把她的衣服换成红色羊绒毛衣"
  ```
- **多图参考编辑**（重复传 `-i`）：
  ```bash
  python cli/image.py -i "person.png" -i "outfit.png" --prompt "把图1的人物穿上图2的服装"
  ```
- **引用 Google Drive `AI_Model/` 里已有的图**（省去上传）：
  ```bash
  python cli/image.py --drive-image "outputs/ComfyUI_00001_.png" --prompt "你的改图指令"
  ```
- **纯文生图**（不传 `--image`，加 `--steps 4` 走 4 步极速）：
  ```bash
  python cli/image.py --prompt "你的中英文提示词" --steps 4
  ```
- **高质量 35 步原版采样**（不用 Turbo LoRA）：
  ```bash
  python cli/image.py --image "portrait.jpg" --prompt "..." --no-turbo
  ```
- **挂载自训 LoRA 出图**（可传 Drive / 缓存里的文件名，或直接传本地 `.safetensors` 路径，默认强度 `0.9`）：
  ```bash
  python cli/image.py --lora "my_char_v1.safetensors" --lora-strength 0.9 -p "candid photo of ohwx woman in a red evening dress at a sunlit cafe"
  ```
  *支持重复传 `--lora` 叠加多个 LoRA 并分别指定强度，例如 `--lora "my_char_v1.safetensors:0.85" --lora "style.safetensors:0.5"`；若希望自训 LoRA 脸部还原最稳，可加 `--no-turbo --steps 25 --cfg 3.0`。*

**批量处理整个文件夹 / 清单（`--input-dir` / `--list` / `--count`）**：

- **整个文件夹逐张自动改图**（按文件名排序，每张自动上传 → 渲染 → 成品拉回 `images/` → **成功处理的原图自动移入 `assets_finished/`**；失败的留在 `assets/` 方便断点重跑）：
  ```bash
  python cli/image.py --input-dir assets --prompt "你的统一改图指令"
  ```
- **清单文件（每张图配不同提示词）**：建一个 UTF-8 文本 `jobs.txt`（支持 `图片路径 | 专属指令`，不写 `|` 则复用 `-p` 默认指令，`#` 开头为注释）：
  ```bash
  python cli/image.py --list jobs.txt
  ```
- **每张原图抽多张 + 指定输出子目录**（原图只上传一次，连续换种子出图极快）：
  ```bash
  python cli/image.py --input-dir assets --prompt "..." --count 3 -o images/batch1
  ```

<details>
<summary><b>📋 展开查看 <code>cli/image.py</code> 常用参数速查表</b></summary>

| 参数 | 说明 |
| :--- | :--- |
| `-s, --session` | 指定 Colab 会话名（默认 `vid-gpu`） |
| `--input-dir` | 批量处理指定文件夹下的图片（成功后自动将原图移至 `<文件夹名>_finished/`） |
| `--done-dir` | 手动指定已完成原图的归档目录 |
| `--keep-input` | 处理完成后保留原图在原文件夹内（不移动） |
| `--list` | 批量读取图片列表文件（`path \| prompt`） |
| `--count` | 每张图 / 每次文生图连续抽几张（默认 `1`） |
| `--stop-on-error` | 批量出错时立刻停止（默认跳过继续跑剩余图片） |
| `--steps` | 默认 `8`（可选 `4` 走 4 步 Turbo；加 `--no-turbo` 默认 `35`） |
| `--cfg` | 默认 Turbo `1.0` / 非 Turbo `5.0` |
| `--resolution` | 目标尺度基数，32 的倍数（默认 `1024`） |
| `--width` / `--height` | 手动指定宽高（默认 `0` 按首图比例自动对齐） |
| `--seed` | 固定随机种子 |
| `--lora` | 挂载自定义 LoRA（支持文件名或本地 `.safetensors` 路径，可附加 `:强度` 后缀如 `:0.85`，可重复传多个） |
| `--lora-strength` | `--lora` 未显式写 `:强度` 时的默认权重（默认 `0.9`） |
| `--save-drive` | 额外复制一份到 Drive `AI_Model/outputs/images/`（默认关闭） |
| `--no-notify` | 关闭完成时的 Windows 弹窗与提示音（默认开启） |
| `-o, --out` | 单图模式为输出文件路径；批量 / `--count > 1` 时为输出目录 |

</details>

### ③ 生视频（`cli/video.py`）

- **Wan 2.2 14B 图生视频**（默认 4 步加速）：
  ```bash
  python cli/video.py --mode wan22 --image "portrait.jpg" --prompt "slow cinematic camera push in, natural motion"
  ```
- **快速试水**（缩短为 3 秒，出片速度几乎翻倍）：
  ```bash
  python cli/video.py --mode wan22 --image "portrait.jpg" --seconds 3 --prompt "gentle smile, hair blowing in the wind"
  ```
- **改图 + 转视频一条龙**（把 `cli/image.py` 输出的新图直接喂给 `cli/video.py`）：
  ```bash
  python cli/video.py --mode wan22 --image "images/output.png" --prompt "natural breathing and subtle movement"
  ```
- **MiniMax H3 纯文生 / 图生视频**（自带原生 24fps 立体声；加 `-i` 就是图生视频）：
  ```bash
  python cli/video.py --mode minimax --image "images/output.png" --prompt "动作描述... Audio: 声音描述"
  ```

<details>
<summary><b>📋 展开查看 <code>cli/video.py</code> 常用参数速查表</b></summary>

| 参数 | 说明 |
| :--- | :--- |
| `--mode` | `wan22`（默认，必须配 `--image` 或 `--drive-image`）或 `minimax`（T2V / I2V 二合一） |
| `--seconds` | 目标时长秒数（默认 `5.0`） |
| `--nsfw` | 可选加载 Drive 里预置的扩展 LoRA（`wan22`：`NSFW-22-H/L-e8`；`minimax`：`M3_Unlocked_V3.2_B`） |
| `--nsfw-strength` | 额外 LoRA 权重（默认 `0.85`） |
| `--lora-high` / `--lora-low` | 手动指定自定义 LoRA 文件名（`minimax` 使用 `--lora-high`） |
| `--no-turbo` | 关闭 4 步 / 8 步加速 LoRA（质量更细，耗时更长） |
| `--minimax-steps` | MiniMax H3 Turbo LoRA 版本，`4` 或 `8`（默认 `8`） |
| `--save-drive` | 额外复制一份到 Drive `AI_Model/outputs/videos/`（默认关闭） |
| `--no-notify` | 关闭完成时的 Windows 弹窗与提示音（默认开启） |
| `-o, --out` | 自定义本地保存路径（默认 `videos/<时间戳>_<mode>.mp4`） |

</details>

### ④ 角色 LoRA 微调训练（`cli/train_lora.py`）

基于 **Qwen-Image-2.1** 与 **`ostris/ai-toolkit`**。准备 **8–15 张同一角色的不同服装/光线/角度照片**，一键全自动完成：**打包私密上传 → VLM 自动打标（加触发词）→ 每 100 步出同种子对比图 + 存盘 → 拉回本地对比网格、Loss 曲线和成品 `.safetensors`**。

> [!NOTE]
> **隐私安全边界**：训练照片**全程只留在 Colab 临时盘 `/content/train_data/`（关机即销毁），绝不写入 Google Drive**；只有训练完的 LoRA `.safetensors` 权重才会自动备份到 Google Drive `AI_Model/loras/Qwen-Image/` 并同步下载到本地 `trained_loras/<任务名>/`。

**一键入门命令（500 步实验，L4 约 5–10 分钟）**：

```bash
# 把 8-15 张同一角色的照片放进 train_data/（不同衣服、光线、背景最好）

colab new -s train-gpu --gpu L4
colab drivemount -s train-gpu
python cli/train_lora.py --data-dir train_data --name my_char_v1 --trigger "ohwx woman"
```

训练完成后：

1. 本地 `trained_loras/my_char_v1/` 会自动生成：
   - `comparison_grid.png`：**Step 0 → 100 → 200 → 300 → 400 → 500 同种子对比大图**
   - `loss_curve.png` + `loss_history.csv`：Loss 曲线与数值日志
   - `captions_summary.txt`：VLM 自动为每张照片生成的英文打标词
   - `my_char_v1.safetensors`：最终成品 LoRA 权重
2. 成品也会同步备份进 Drive `AI_Model/loras/Qwen-Image/my_char_v1/`（所有中间步数都有保存），可直接配合 `cli/image.py` 验货：
   ```bash
   python cli/image.py --lora "my_char_v1.safetensors" --lora-strength 0.9 -p "candid photo of ohwx woman in a red evening dress at a sunlit cafe"
   ```
3. 收工关机销毁临时盘与训练照片：
   ```bash
   colab stop -s train-gpu
   ```

**微调结果解读与核心调参**：

1. **怎么看 `comparison_grid.png`（比 Loss 更重要）**：
   - **Step 0（基准）**：底模尚未认识该角色，生成随机人脸。
   - **Step 100（欠拟合 / Underfitting）**：开始出现脸型轮廓，但神似度还不够。
   - **Step 200–400（甜点区 / Sweet Spot）**：五官神似，且能自由穿上提示词里的新衣服、待在全新场景里。**如果 Step 300 比 Step 500 更自然，直接在 Drive `AI_Model/loras/Qwen-Image/my_char_v1/` 里挑 300 步权重使用即可。**
   - **Step 500+（过拟合 / Overfitting）**：如果人像变僵硬、皮肤失真，或无论怎么改提示词都被拉回训练集里的旧衣服/旧背景，说明步数或学习率过高。
2. **怎么看 `loss_curve.png`**：
   - Flow-Matching 模型的单步 Loss 因随机采样噪声和时间步，**锯齿上下震荡完全正常**，重点看平滑趋势是否稳步下降后趋于平缓。
   - **不要迷信“Loss 越低越好”**：Loss 贴地不动通常意味着模型把训练集背景也死记硬背下来了（过拟合）。
3. **核心参数说明**：
   - `--base`：训练底模，默认 `official`（`Comfy-Org/Qwen-Image-2.1`），也可选 `uncensored`（`chatrlabs` `step90000`，与 `cli/image.py` 默认推理底模完全一致）。
   - `--trigger`（触发词，默认 `ohwx woman`）：给角色起的专属暗号（男性角色可改成 `--trigger "ohwx man"`）。
   - `--lr`（学习率，默认 `1e-4`）：不到 200 步就过拟合/崩坏时降到 `5e-5`；到 500 步还不像时升到 `2e-4`。
   - `--rank`（LoRA 秩，默认 `16`）：单角色推荐 `16`；复杂细节或特定画风可开 `32`。
   - `--steps`（总步数，默认 `500`）：照片 > 25 张时可加到 `800`；照片 < 6 张时留意 Step 200–300 中间档。
   - `--lora-strength`（推理权重，默认 `0.9`）：用 `cli/image.py` 出图感觉略僵硬时，降到 `0.7–0.8` 往往更自然。

### ⑤ 连载漫画 CLI 与本地轻量漫画工作台（`cli/manga.py` + `cli/manga_web.py`）

以 **Project → Episode → Page** 结构在本地 `manga_projects/` 管理连载漫画工程（`.gitignore` 严格忽略所有作品与角色素材，仅保留 `.gitkeep`，默认不写入 Google Drive），原生支持**双引擎切换**：
- **`qwen21`（默认推荐）**：由 **Qwen-Image-2.1 Omni** 驱动，原生理解中英文复杂剧情与分镜构图、局部上色指哪打哪，支持 **8 步快出 / 25 步精绘线稿**，并支持在角色库上传参考图（存 `characters/`）**自动保持整话人物同脸/同造型**（免练 LoRA）。
- **`illustrious`（可选 SDXL）**：驱动 `Manga-Vision-IL-V1` + `Manga_Mode_Illustrious` / `Monochrome_Comic_IL2.0` / `BandW-Manga` 等漫画 LoRA。

1. **启动 Colab**（主力用 Qwen-2.1 直接 `PRELOAD=qwen`；若同时切 Illustrious 可写 `PRELOAD=manga,qwen`）：
   ```bash
   colab exec -s vid-gpu --env PRELOAD=qwen --timeout 0 -f colab/server.py
   ```
2. **方式 A：启动本地轻量漫画网页工作台**（仅监听 `127.0.0.1:8788`，零 Node/npm、零公网隧道）：
   ```bash
   python cli/manga_web.py
   ```
   三栏深色创作界面：左侧切换/新建 Project 与 Episode、上传角色参考图并一键绑定；中间自由切换 **Qwen-Image-2.1 / Illustrious** 引擎、8 步快出/25 步精绘、3 种防串色预设（**纯黑白原稿** / **黑白局部上色** / **多格分镜页**），支持单页生成、换种子重抽、整话续跑与 Qwen-2.1 精修；右侧实时显示渲染日志、成品画廊与 `_history/` 历史版本左右对比。
3. **方式 B：命令行直接管理与渲染（`cli/manga.py`）**：
   ```bash
   python cli/manga.py init-project cyber_noir --title "暗夜连载" --engine qwen21
   python cli/manga.py new-episode cyber_noir ep01 --title "第一话：雨夜" --pages 0
   python cli/manga.py add-page cyber_noir ep01 --preset bw -p "1girl standing on a rainy Tokyo rooftop, dramatic wind"
   python cli/manga.py add-page cyber_noir ep01 --preset spot_color --accent "glowing red eyes, crimson scarf" -p "close-up dramatic gaze"
   python cli/manga.py render cyber_noir ep01              # 整话批量渲染（断点自动跳过已生成页）
   python cli/manga.py render cyber_noir ep01 --page p002 --hq --reroll
   python cli/manga.py render cyber_noir ep01 --page p002 --refine "保持人物脸和构图不变，修复右手五指并增强网点层次"
   ```

### ⑥ 私有 LLM OpenAI API 与网页对话（`cli/llm.py` + `colab/llm_server.py`）

在 Colab L4 / A100 上免编译运行 GGUF 大模型（默认自动识别 Google Drive `AI_Model/llm/Qwen4-35B-A3B-Uncensored-v6/`）：`colab/llm_server.py` 会自动拉取官方 CUDA 预编译 `llama-server`、把分片高速拷到 `/content/llm_models/` SSD、自动加 `-ot per_layer_token_embd=CPU`（将 PLE 查表留在 53 GB 系统内存）、挂载 v6 Repair LoRA 与视觉 `mmproj`，再由 `cli/llm.py` 通过原生 SSH 隧道安全映射到本机 **`http://127.0.0.1:8080/v1`**：

```bash
# 1. 单独开一台 GPU 会话（避免与 ComfyUI 抢 L4 24GB 显存）并启动 llama-server
colab new -s llm-gpu --gpu L4
colab drivemount -s llm-gpu
colab exec -s llm-gpu --timeout 0 -f colab/llm_server.py

# 2. 本机打通私密隧道（纯 API 网关模式 / 网页聊天+API 模式任选）
python cli/llm.py -s llm-gpu --api-only    # 纯 OpenAI API 模式（不弹浏览器）
python cli/llm.py -s llm-gpu               # API + 自动打开内置网页聊天界面

# 3. 另开一个终端快速测试连通性
python cli/llm.py --check
python cli/llm.py --prompt "用一句话自我介绍一下"
```

- 任何支持自定义 OpenAI 接口的工具（Cherry Studio、SillyTavern、Open WebUI、Python `openai` SDK 等）直接填 **`Base URL: http://127.0.0.1:8080/v1`**、**`Model: qwen4-35b-a3b-uncensored`**、API Key 任意填即可。
- 常用环境变量覆写（传给 `colab/llm_server.py`）：`LLM_MODEL_DIR`（切换其他 GGUF 目录）、`LLM_CTX_SIZE`（L4 默认 `32768`，A100 默认 `65536`）、`LLM_MMPROJ_FILE=none`（关闭看图省出更多显存）、`LLM_API_KEY=...`（开启 Bearer Key 鉴权）、`LLM_RESTART=1`（重启服务）。

### ⑦ 可选：私密 ComfyUI 网页 UI 模式（`cli/ui.py`）

偶尔想在浏览器里可视化调节点，或拖入 [`workflows/3in1_switch.json`](./workflows/3in1_switch.json) 跑图？`colab/server.py` 启动的本来就是完整 ComfyUI 服务，`cli/ui.py` 借助 `google-colab-cli` 原生的 `colab ssh --proxy-mode` 建立**纯私密加密的本地端口转发**（零 Cloudflare/ngrok、零公网链接暴露）：

```bash
python cli/ui.py                 # 将 vid-gpu:8188 映射到 http://127.0.0.1:8188 并自动打开浏览器
python cli/ui.py --port 8189     # 本地 8188 被占用时改用其他端口
python cli/ui.py --force         # 如遇 Colab SSH 返回 HTTP 429，清理残留连接后重连
```

- 与 `cli/image.py` / `cli/video.py` 共用同一个已预热 SSD 的 ComfyUI 后台引擎，随时切换互不冲突。
- 首次运行会自动生成专用无密码 ed25519 密钥（`~/.ssh/comfy_colab_ed25519`），不触碰你的个人 GitHub SSH 密钥（也可用 `-i <密钥路径>` 手动指定）。
- 按 `Ctrl+C` 仅关闭本地 UI 转发，不会关停远端 Colab GPU 运行时。

### ⑧ 收工关机（省算力点）

使用完**务必关机**，否则 GPU 会持续计费：

```bash
colab stop -s vid-gpu
colab sessions
colab usage
```

---

## 📦 模型下载与可选 Token 配置

用最低消耗的便宜 CPU 机把模型拉进 Google Drive `AI_Model/`，下完立刻关掉，不浪费 GPU 算力点：

```bash
colab new -s model-dl
colab drivemount -s model-dl
colab exec -s model-dl --timeout 0 -f colab/download_qwen21.py
colab exec -s model-dl --timeout 0 -f colab/download_video_models.py
colab stop -s model-dl
```

- **可选 Hugging Face Token（遇到 Colab 共享 IP 限流或受限仓库时）**：
  通过 `--env HF_TOKEN=hf_xxx` 临时传入，**不要写死进脚本**（`colab/download_qwen21.py`、`colab/download_video_models.py`、`colab/server.py` 均支持）：
  ```bash
  colab exec -s model-dl --timeout 0 --env HF_TOKEN=hf_xxx -f colab/download_qwen21.py
  ```
- **下载 Civitai 模型 / 自定义 LoRA（需要 `CIVITAI_TOKEN`）**：
  在 [Civitai Account → API Keys](https://civitai.com/user/account) 生成 API Key 后，通过 `--env CIVITAI_TOKEN=...` + `--env "CIVITAI_SPEC=相对路径=版本ID或链接"` 直接拉进 `AI_Model/`（脚本会自动先解析 302/307 跳转地址再交给 `aria2c`，避免云存储 400 冲突与 HTML 登录页陷阱；多项用英文分号 `;` 分隔）：
  ```bash
  # 仅下载指定 Civitai LoRA（通过 DL_MINIMAX_H3=0 / DL_WAN22_14B_I2V=0 跳过底模检查）
  colab exec -s model-dl --timeout 0 ^
    --env DL_MINIMAX_H3=0 ^
    --env DL_WAN22_14B_I2V=0 ^
    --env CIVITAI_TOKEN=YOUR_CIVITAI_TOKEN ^
    --env "CIVITAI_SPEC=loras/Wan2.2/my_lora_h.safetensors=1234567;loras/Wan2.2/my_lora_l.safetensors=7654321" ^
    -f colab/download_video_models.py
  ```
  *（macOS / Linux 请将换行符 `^` 换成 `\`，或合并成一行；也可以直接把 `(相对路径, URL, 最小MB)` 填进 `colab/download_video_models.py` 的 `CIVITAI_TASKS` 列表后再配合 `--env CIVITAI_TOKEN=...` 运行。）*

---

## 🏗️ 项目架构与目录结构

<p align="center">
  <img src="./docs/images/architecture.svg" width="100%" alt="Comfy Colab CLI 架构图" /><br />
  <i>本地终端通过官方 <code>google-colab-cli</code> 直连远端 Colab GPU 无 UI ComfyUI 引擎：公开模型经 16 线程 Hugging Face CDN 预热至临时 SSD，Google Drive <code>AI_Model/</code> 仅作只读模型仓库与回退。</i>
</p>

```text
comfy_colab/
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions CI（Python 3.10/3.12 校验、单元测试与 gitleaks 扫描）
├── cli/                         # 本地 CLI 与轻量工作台入口（仅使用 Python 标准库）
│   ├── start.py                 # 中英文智能引导启动器（1/2/3 编号向导，随时按 L 切换语言）
│   ├── image.py                 # Qwen-Image-2.1 文生图 / 改图 / 批量 / LoRA
│   ├── video.py                 # Wan 2.2 14B 图生视频 & MiniMax H3 文生/图生 + 立体声
│   ├── train_lora.py            # Qwen-Image-2.1 角色 LoRA 微调
│   ├── manga.py                 # 连载漫画 Project/Episode/Page 管理与 Colab 渲染 CLI
│   ├── manga_web.py             # 本地轻量漫画网页工作台（127.0.0.1:8788 挂远端 Colab GPU）
│   ├── manga_web_ui.html        # 自包含深色漫画工作台前端页面
│   ├── ui.py                    # 通过原生 colab ssh 转发私密打开远端 ComfyUI 网页端（:8188）
│   ├── llm.py                   # 通过原生 colab ssh 转发本地私密 LLM OpenAI API & 网页聊天（:8080）
│   └── notify.py                # Windows 10/11 桌面弹窗 + 提示音（macOS/Linux 自动跳过）
├── colab/                       # 远端 Colab 执行脚本（100% 纯 ASCII）
│   ├── server.py                # ComfyUI 安装、SSD 预热、:8188 无 UI API 服务
│   ├── llm_server.py            # 官方预编译 CUDA llama-server、SSD 拷贝、PLE 内存卸载与 :8080 API 服务
│   ├── render_image.py          # Qwen-Image-2.1 远端渲染器
│   ├── render_manga.py          # Illustrious/SDXL 漫画分镜远端渲染器
│   ├── render_video.py          # Wan 2.2 & MiniMax H3 远端渲染器
│   ├── train_lora.py            # ostris/ai-toolkit 远端 LoRA 训练器
│   ├── download_qwen21.py       # 便宜 CPU 机下载 Qwen-Image-2.1 权重
│   └── download_video_models.py # 便宜 CPU 机下载 Wan 2.2 / MiniMax H3 / Civitai 权重
├── docs/
│   └── images/                  # Logo、架构图、新手图文演示截图与 image-result.png 效果展示图
├── scripts/
│   └── ci_check.py              # 纯标准库仓库校验脚本（语法、ASCII 门禁、资源、链接与卫生检查）
├── tests/
│   ├── test_core.py             # 纯标准库离线单元测试（下载器、批量 CLI、UI 与渲染辅助函数）
│   ├── test_manga.py            # 纯标准库离线单元测试（漫画 CLI、预设防串色、工作流图与 Web 工作台）
│   ├── test_llm.py              # 纯标准库离线单元测试（GGUF 分片探测、llama-server 参数与 OpenAI API 隧道）
│   └── test_start.py            # 纯标准库离线单元测试（中英文智能启动器、密钥脱敏与命令生成）
├── workflows/
│   └── 3in1_switch.json         # 网页端 ComfyUI 三合一懒加载切换工作流
├── image.png                    # 可选示例原图，便于快速测试改图命令
├── assets/                      # 批量改图输入目录（通过 .gitkeep 预建）
├── images/                      # 生图 / 改图成品输出目录（通过 .gitkeep 预建）
├── videos/                      # 视频成品输出目录（通过 .gitkeep 预建）
├── train_data/                  # LoRA 训练照片目录（通过 .gitkeep 预建）
├── trained_loras/               # 训练完成的 LoRA 权重与对比网格目录（通过 .gitkeep 预建）
└── manga_projects/              # 连载漫画项目与分镜成品目录（通过 .gitkeep 预建）
```

| 文件 / 目录 | 作用 |
| :--- | :--- |
| `colab/server.py` | 在 Colab 上安装/更新 ComfyUI，挂载 `AI_Model/`，预热本地 SSD 模型并后台启动 `:8188` 无 UI 服务 |
| `cli/start.py` | 中英文智能引导启动器（`1/2/3` 编号菜单）：自动检测会话与 `.env`，一步步引导首次模型下载、开机预热、启动漫画工作台、出图/出视频与关机省算力点 |
| `cli/image.py` + `colab/render_image.py` | 本地入口 & 远端渲染器：**Qwen-Image-2.1 Omni**（文生图 / 多图精准指令改图 / 批量处理 / 挂载自训 LoRA） |
| `cli/train_lora.py` + `colab/train_lora.py` | 本地入口 & 远端训练器：**Qwen-Image-2.1 角色 LoRA 微调**（VLM 自动打标 + 分步对比图 + Loss 曲线） |
| `cli/video.py` + `colab/render_video.py` | 本地入口 & 远端渲染器：**Wan 2.2 14B I2V**（支持 4 步加速与双 LoRA）与 **MiniMax H3**（文生/图生 + 原生立体声） |
| `cli/manga.py` + `cli/manga_web.py` + `colab/render_manga.py` | **连载漫画 CLI 与本地轻量工作台**（`127.0.0.1:8788`）：驱动 Illustrious/SDXL 漫画模型、3 种防串色预设、角色库、`_history/` 历史对比与 Qwen-2.1 精修 |
| `colab/download_qwen21.py` | 用便宜 CPU Colab 一键下载 Qwen-Image-2.1 Omni 全套（5 个文件，约 17.4 GB）进 Drive |
| `colab/download_video_models.py` | 用便宜 CPU Colab 一键下载 MiniMax H3 / Wan 2.2 视频模型及可选 Civitai LoRA 进 Drive |
| `cli/ui.py` | 可选私密网页 UI 启动器：通过官方原生 `colab ssh --proxy-mode` 将远端 `:8188` 映射到本机 `http://127.0.0.1:8188`（零公网隧道） |
| `cli/notify.py` | 零依赖 Windows 10/11 桌面通知弹窗 + 完成提示音模块（非 Windows 自动跳过） |
| `workflows/3in1_switch.json` | 网页端 ComfyUI 三合一（FLUX / Illustrious / Z-Image）懒加载切换工作流 |
| `.github/workflows/ci.yml` | GitHub Actions CI 工作流：在 Python 3.10 & 3.12 上自动运行仓库校验、单元测试与 `gitleaks` 密钥扫描 |
| `scripts/ci_check.py` + `tests/test_core.py` | 零第三方依赖的仓库一致性校验（语法、`colab/*.py` 纯 ASCII 门禁、JSON/TOML/SVG、链接与工作区隔离）与离线 `unittest` 测试集 |
| `docs/images/` | `README.md` 与 `README.zh-CN.md` 使用的 Logo、架构图、新手图文演示截图及前后对比效果图（`image-result.png`） |
| `image.png` | 仓库根目录的可选示例原图，方便首次上手快速测试 `cli/image.py` |
| `assets/`、`images/`、`videos/`、`train_data/`、`trained_loras/`、`manga_projects/` | 预建本地工作区与输出目录（通过 `.gitkeep` 保留空目录，所有个人素材与成品均由 `.gitignore` 忽略） |

> [!NOTE]
> **编码约定**：所有通过 `colab exec -f` 发送到远端执行的脚本（`colab/*.py`）均保持 **100% 纯 ASCII**，以避免中文 Windows 默认 GBK 编码下 `google-colab-cli` 读取文件报错。

---

## 🔐 隐私与安全

- **Google Drive 默认只读**：`MyDrive/AI_Model/` 仅用于持久存放模型权重；个人输入原图、LoRA 训练照片与输出成品**默认绝不写入 Google Drive**（仅在显式附加 `--save-drive` 时才会额外备份成品）。
- **临时盘关机即销毁**：推理输入、缓存模型与训练数据集全程仅驻留于 Colab 临时盘 `/content/`，执行 `colab stop -s <会话名>` 后即刻销毁，既节省算力点又不留痕。
- **本地与 CI 防密钥与隐私泄露护栏**：仓库内置 `.gitignore`（自动忽略所有本地素材与产出目录）、`.gitleaks.toml`、`.gitleaksignore` 与 `.pre-commit-config.yaml`，开启 `pre-commit install` 后可在本地提交前拦截误写入的敏感信息与超大文件；同时 GitHub Actions（`.github/workflows/ci.yml` + `scripts/ci_check.py`）会在每次推送与 PR 上自动执行 `gitleaks` 密钥扫描、`colab/*.py` 纯 ASCII 门禁以及工作区 `.gitkeep` 隐私边界校验。
- **Token 仅通过 `--env` 注入**：`HF_TOKEN` 与 `CIVITAI_TOKEN` 均仅在运行时通过 `colab exec --env` 临时传入远端进程，请勿硬编码进任何脚本或提交至仓库。
- **合规使用提醒**：严禁生成或训练涉及未成年人或未经授权的真实人物侵权内容，请遵守当地法律法规以及 Google Colab 与各模型的使用协议。

---

## 🛠️ 常见问题速查

1. **如何查看后台 SSD 预热进度？**
   ```bash
   colab download -s vid-gpu /content/preload.log preload.log
   ```
2. **提示 `Connection was lost.` 或 `Read timed out.` 怎么办？**
   - `cli/image.py`、`cli/video.py` 与 `cli/train_lora.py` 已内置自动强杀卡死子进程 → `colab restart-kernel` → 最多重试 3 次，通常会自动恢复。
   - 如果是在**提交渲染之后**断连（屏幕已打印 `Submitted prompt_id=...`），远端 ComfyUI 仍在继续出片，等 1–2 分钟手动把成品拉回本地即可：
     ```bash
     colab download -s vid-gpu /content/last_video.mp4 ./videos/out.mp4
     colab download -s vid-gpu /content/last_image.png ./images/out.png
     ```
   - 手动重连远端内核：
     ```bash
     colab restart-kernel -s vid-gpu
     ```
3. **新模型提示找不到节点（例如 `MiniMaxH3ImageToVideo` 或 `TextEncodeQwenImage21`）？**
   ```bash
   colab exec -s vid-gpu --env UPDATE_COMFY=1 --timeout 0 -f colab/server.py
   ```

---

## 💖 致谢与开源鸣谢

本项目站在许多优秀开源项目与云平台之上，特此诚挚感谢：

- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** 与 **[Comfy-Org](https://huggingface.co/Comfy-Org)** —— 感谢提供强大的模块化推理引擎、简洁的 REST API 以及开箱即用的量化/拆分模型权重包，让无 UI 自动化成为可能。
- **[Google Colab](https://colab.research.google.com/)** 与 **[google-colab-cli](https://github.com/googlecolab/google-colab-cli)** —— 感谢提供高性价比的云端 GPU（L4 / A100 / G4）与官方 CLI 工具，让我们无需浏览器即可在本地终端直接调度云端算力与传输文件。
- **[ostris/ai-toolkit](https://github.com/ostris/ai-toolkit)** —— 感谢提供高质量的 Qwen-Image-2.1 角色 LoRA 训练框架。
- **开源模型团队与社区** —— 感谢 **[Qwen 团队](https://huggingface.co/Qwen)**（Qwen-Image-2.1 & Qwen3-VL）、**[阿里 Wan 团队](https://huggingface.co/Wan-AI)**（Wan 2.2）、**[MiniMax](https://huggingface.co/MiniMaxAI)**（MiniMax H3）、**[chatrlabs](https://huggingface.co/chatrlabs)** 以及 **[Hugging Face](https://huggingface.co/)** 与 **[Civitai](https://civitai.com/)** 社区的所有贡献者。
- **高效基础设施工具** —— 感谢 **[aria2](https://aria2.github.io/)**（提供 16 线程高速 SSD 模型预热下载）与 **[uv](https://docs.astral.sh/uv/)**（提供极速清爽的 Python 工具安装体验）。

---

## 📄 开源协议

本项目基于 **MIT License** 开源，详见 [LICENSE](./LICENSE)。

本项目所引用的所有开源模型、LoRA 权重与工作流均各自保留其原始协议与使用条款。Google Colab 为 Google LLC 的商标，ComfyUI 归属 Comfy Org；本项目为独立开源项目，与 Google 及 Comfy Org 均无官方关联。
