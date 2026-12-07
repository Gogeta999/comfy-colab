# Comfy Colab CLI

[English](./README.md) | **简体中文**

无 UI 的 Google Colab 命令行 **生图 / 改图 / 生视频 / 角色 LoRA 微调** 工具箱。

不用打开浏览器、不用手连 ComfyUI 节点、不用开 Cloudflare 隧道：在本地终端里用 `colab` CLI 遥控远端 Colab GPU 后台无 UI 引擎运行 **Qwen-Image-2.1**、**Wan 2.2 14B**、**MiniMax H3** 以及 **ostris/ai-toolkit** LoRA 微调，成品自动拉回本地电脑。

---

## 为什么做这个项目

现在主流开源生图、视频和 LoRA 微调模型（**Qwen-Image-2.1**、**Wan 2.2 14B**、**MiniMax H3** 等）动辄需要 24–80 GB 显存，普通笔记本或家用显卡很难流畅本地跑起来。

而传统的 Colab + ComfyUI 网页用法又很折腾：要一直守着浏览器标签页、折腾不稳定的 Cloudflare/ngrok 隧道、手连复杂节点图、一张张传图下载，还容易把个人素材或成品留在 Google Drive 里，或者 WebSocket 一断就白跑。

借助 **[Google Colab](https://colab.research.google.com/)** 官方推出的 **[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)** 与 **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** 的 REST API，本项目把云端 GPU 封装成一个干净、可脚本化的**无 UI 命令行工作站**：

* **Google Drive (`AI_Model/`) 只存模型（默认只读）**：持久存放底模、LoRA、Text Encoder、VAE，**默认绝不写入任何输入原图、训练照片或输出成品**。
* **Colab GPU 跑无 UI 后台引擎 + 16 线程 SSD 预热**：在临时高速盘 `/content/` 运行 ComfyUI `:8188` 后台服务，开机通过 16 线程 `aria2c` 从 HuggingFace CDN 预热模型到 `/content/local_models/`（关机即销毁，不留痕）。
* **本地零第三方 Python 依赖（仅需 `google-colab-cli`）**：所有本地脚本仅使用 Python 3.10+ 标准库，自动传图 → 远端渲染/训练 → 断连自动重试 → 下载回本地 `images/`、`videos/` 或 `trained_loras/`（Windows 自动弹窗 + 提示音；macOS/Linux 自动静默跳过）。

---

## 1. 前置条件与快速安装

### Google Colab / Google AI 最低订阅要求

| 订阅方案 | 可用 GPU | 适用场景与云盘空间说明 |
| --- | --- | --- |
| **Colab 免费版** *（不够用）* | 仅 T4（15 GB 显存） | 无法申请 `L4` / `A100` GPU，且默认 15 GB Google Drive 存不下完整模型包。 |
| **Colab Pay As You Go**（按量购买算力点）/ **Colab Pro** / **Google AI Pro** *（最低可用）* | **`L4`（24 GB）** 与 **`A100`（40/80 GB）** | 运行 **Qwen-Image-2.1**、**Wan 2.2 14B 图生视频** 与 **角色 LoRA 微调** 的最低要求。**Google AI Pro** 是最省心的一站式方案（自带 Colab 算力点 + **2 TB Google Drive**）；单独使用 **Colab Pay As You Go** 或 **Colab Pro** 时还需备足 Drive 空间（仅存 Qwen-Image-2.1 需约 20 GB；若同时存放 Wan 2.2 + MiniMax H3 需 **100 GB+ Google One** 存储空间）。 |
| **Colab Pro+** / **Google AI Ultra** *（进阶高速）* | **`G4`** / **`H100`** + 后台持续运行 | 申请 `G4` / `H100` GPU、追求最快出片速度（含 **MiniMax H3**）及后台持续运行所需方案。 |

### 快速安装

1. **Python 3.10+** 与满足上表要求的 **Google Colab / Google AI** 订阅账号。
2. **安装并登录 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)**：
   ```bash
   # 方式 A：使用 uv（推荐）
   uv tool install google-colab-cli

   # 方式 B：使用 pip
   pip install -r requirements.txt
   ```
   按 `google-colab-cli` 文档完成 Google 账号授权后，运行 `colab sessions` 确认命令行可用。
3. **克隆本仓库**：
   ```bash
   git clone https://github.com/Gogeta999/comfy_colab.git
   cd comfy_colab
   ```
4. **首次准备模型**（可选，用便宜 CPU 机一次性拉入 Google Drive `AI_Model/`，详见第 5 节）：
   ```bash
   colab new -s model-dl
   colab drivemount -s model-dl
   colab exec -s model-dl --timeout 0 -f colab/download_qwen21.py
   colab exec -s model-dl --timeout 0 -f colab/download_video_models.py
   colab stop -s model-dl
   ```
5. **（可选）开启本地防密钥泄露钩子**：
   仓库内置了 `.gitleaks.toml`、`.gitleaksignore` 和 `.pre-commit-config.yaml`，可在 `git commit` 前自动拦截误写入的 HF/Civitai Token、私钥或超大文件：
   ```bash
   pip install pre-commit
   pre-commit install
   ```

---

## 2. 目录与脚本说明

```text
comfy_colab/
├── cli/                         # 本地 CLI 入口（仅使用 Python 标准库）
│   ├── image.py                 # Qwen-Image-2.1 文生图 / 改图 / 批量 / LoRA
│   ├── video.py                 # Wan 2.2 14B 图生视频 & MiniMax H3 文生/图生 + 立体声
│   ├── train_lora.py            # Qwen-Image-2.1 角色 LoRA 微调
│   └── notify.py                # Windows 10/11 桌面弹窗 + 提示音（macOS/Linux 自动跳过）
├── colab/                       # 远端 Colab 执行脚本（100% 纯 ASCII）
│   ├── server.py                # ComfyUI 安装、SSD 预热、:8188 无 UI API 服务
│   ├── render_image.py          # Qwen-Image-2.1 远端渲染器
│   ├── render_video.py          # Wan 2.2 & MiniMax H3 远端渲染器
│   ├── train_lora.py            # ostris/ai-toolkit 远端 LoRA 训练器
│   ├── download_qwen21.py       # 便宜 CPU 机下载 Qwen-Image-2.1 权重
│   └── download_video_models.py # 便宜 CPU 机下载 Wan 2.2 / MiniMax H3 / Civitai 权重
├── docs/
│   └── images/                  # README 新手图文演示截图与 image-result.png 效果展示图
├── workflows/
│   └── 3in1_switch.json         # 网页端 ComfyUI 三合一懒加载切换工作流
├── image.png                    # 可选示例原图，便于快速测试改图命令
├── assets/                      # 批量改图输入目录（通过 .gitkeep 预建）
├── images/                      # 生图 / 改图成品输出目录（通过 .gitkeep 预建）
├── videos/                      # 视频成品输出目录（通过 .gitkeep 预建）
├── train_data/                  # LoRA 训练照片目录（通过 .gitkeep 预建）
└── trained_loras/               # 训练完成的 LoRA 权重与对比网格目录（通过 .gitkeep 预建）
```

| 文件 / 目录 | 作用 |
| --- | --- |
| `colab/server.py` | 在 Colab 上安装/更新 ComfyUI，挂载 `AI_Model/`，预热本地 SSD 模型并后台启动 `:8188` 无 UI 服务 |
| `cli/image.py` + `colab/render_image.py` | 本地入口 & 远端渲染器：**Qwen-Image-2.1 Omni**（文生图 / 多图精准指令改图 / 批量处理 / 挂载自训 LoRA） |
| `cli/train_lora.py` + `colab/train_lora.py` | 本地入口 & 远端训练器：**Qwen-Image-2.1 角色 LoRA 微调**（VLM 自动打标 + 分步对比图 + Loss 曲线） |
| `cli/video.py` + `colab/render_video.py` | 本地入口 & 远端渲染器：**Wan 2.2 14B I2V**（支持 4 步加速与双 LoRA）与 **MiniMax H3**（文生/图生 + 原生立体声） |
| `colab/download_qwen21.py` | 用便宜 CPU Colab 一键下载 Qwen-Image-2.1 Omni 全套（5 个文件，约 17.4 GB）进 Drive |
| `colab/download_video_models.py` | 用便宜 CPU Colab 一键下载 MiniMax H3 / Wan 2.2 视频模型及可选 Civitai LoRA 进 Drive |
| `cli/notify.py` | 零依赖 Windows 10/11 桌面通知弹窗 + 完成提示音模块（非 Windows 自动跳过） |
| `workflows/3in1_switch.json` | 网页端 ComfyUI 三合一（FLUX / Illustrious / Z-Image）懒加载切换工作流 |
| `docs/images/` | `README.md` 与 `README.zh-CN.md` 使用的新手图文演示截图及前后对比效果图（`image-result.png`） |
| `image.png` | 仓库根目录的可选示例原图，方便首次上手快速测试 `cli/image.py` |
| `assets/`、`images/`、`videos/`、`train_data/`、`trained_loras/` | 预建本地工作区与输出目录（通过 `.gitkeep` 保留空目录，所有个人素材与成品均由 `.gitignore` 忽略） |

> **编码约定**：所有通过 `colab exec -f` 发送到远端执行的脚本（`colab/*.py`）均保持 **100% 纯 ASCII**，以避免中文 Windows 默认 GBK 编码下 `google-colab-cli` 读取文件报错。

---

## 3. 日常使用流程

先进入项目根目录：

```bash
cd comfy_colab
```

### 新手图文演示

第一次上手？下面展示从冷启动 Colab GPU 到使用仓库自带示例图 [`image.png`](./image.png) 跑通第一条改图命令的完整 4 步终端流程：

1. **申请 Colab GPU 实例（`L4`）**：
   ```bash
   colab new -s vid-gpu --gpu L4
   ```

   ![第 1 步：创建 Colab L4 GPU 会话](./docs/images/step1_new_session.png)

2. **挂载 Google Drive（`AI_Model/`）**：
   ```bash
   colab drivemount -s vid-gpu
   ```
   按终端提示在浏览器中完成 Google 授权，回到终端按回车，直到出现 `Mounted at /content/drive`。

   ![第 2 步：授权并挂载 Google Drive](./docs/images/step2_drivemount.jpg)

3. **启动远端无 UI ComfyUI 引擎并预热模型**：
   ```bash
   colab exec -s vid-gpu --timeout 0 -f colab/server.py
   ```
   等待输出 `ComfyUI API is READY at http://127.0.0.1:8188` 与 `Server is ready! Run cli/image.py or cli/video.py from your PC.` 即可开始出图。

   ![第 3 步：启动 Colab 无 UI ComfyUI API 服务](./docs/images/step3_server_boot.png)

4. **在本地终端运行第一条改图命令**：
   ```bash
   python cli/image.py --image "image.png" --prompt "Keep the person's face, hair, and pose identical, change her bikini to red bikini"
   ```
   将 `--prompt` 替换为任意中文或英文指令，渲染完成后成品 PNG 会自动下载到本地 `images/` 目录。

   ![第 4 步：使用 image.png 运行 cli/image.py](./docs/images/step4_run_image.png)

**改图前后效果对比**：

| 原图（`image.png`） | 效果图（`docs/images/image-result.png`） |
| :---: | :---: |
| <img src="./image.png" alt="示例原图" width="320" /> | <img src="./docs/images/image-result.png" alt="示例改图效果" width="320" /> |

---

### ① 开机并启动无 UI 引擎（每次新开机跑一次）

> 如果上次已经 `colab stop -s vid-gpu` 关机了，按下面 3 步开新机（约 1–2 分钟）；如果通过 `colab sessions` 看到 `vid-gpu` 仍在运行，直接跳到第 ②/③ 步即可。

```bash
colab new -s vid-gpu --gpu L4
colab drivemount -s vid-gpu
colab exec -s vid-gpu --timeout 0 -f colab/server.py
```

* 跑 **Wan 2.2 14B I2V** 或 **Qwen-Image-2.1**：用 `--gpu L4`（24 GB）即可。
* 想要最快出片或跑 **MiniMax H3**（33B）：将第一行改为 `--gpu A100` 或 `--gpu G4`。
* `colab drivemount -s vid-gpu` 按终端提示在浏览器授权一次挂载即可。
* **本地 SSD 自动加速预热（已内置）**：`colab/server.py` 启动后会自动先通过 **16 线程 HuggingFace CDN（~350–500 MB/s）** 把 **Qwen 2.1（~17.4 GB）** 拉进本地高速盘 `/content/local_models/`（约 40 秒），然后**立刻开放 `cli/image.py`**；同时后台静默把 **Wan 2.2 14B（~36.5 GB）** 原子预热进本地盘（自定义私有 LoRA 自动从 Drive 拷贝，公开模型走 CDN，失败自动回退 Drive）。来回切模型只需几秒，无需重开引擎。
  * 可选预热开关（默认 `PRELOAD=qwen,wan22`）：
    * 跳过预热：`colab exec -s vid-gpu --env PRELOAD=none --timeout 0 -f colab/server.py`
    * 只预热 Wan 2.2：`--env PRELOAD=wan22`
    * 连 MiniMax H3 一起预热（A100/G4）：`--env PRELOAD=qwen,wan22,minimax`
    * 强制全从 Drive 拷贝不走 HF CDN：`--env PRELOAD_FROM_DRIVE=1`
    * 如遇 HuggingFace 限流可附带 Token：`--env HF_TOKEN=hf_xxx`

---

### ② 生图 / 精准指令改图（`cli/image.py` — Qwen-Image-2.1 Omni）

* **单图精准指令改图（默认 8 步 Turbo，支持中英文）**：
  ```bash
  python cli/image.py --image "portrait.jpg" --prompt "保持人物的脸部特征、发型和姿势完全不变，把她的衣服换成红色羊绒毛衣"
  ```
* **多图参考编辑**（重复传 `-i`）：
  ```bash
  python cli/image.py -i "person.png" -i "outfit.png" --prompt "把图1的人物穿上图2的服装"
  ```
* **引用 Google Drive `AI_Model/` 里已有的图**（省去上传）：
  ```bash
  python cli/image.py --drive-image "outputs/ComfyUI_00001_.png" --prompt "你的改图指令"
  ```
* **纯文生图（不传 `--image`，加 `--steps 4` 走 4 步极速）**：
  ```bash
  python cli/image.py --prompt "你的中英文提示词" --steps 4
  ```
* **高质量 35 步原版采样（不用 Turbo LoRA）**：
  ```bash
  python cli/image.py --image "portrait.jpg" --prompt "..." --no-turbo
  ```
* **挂载自训 LoRA 出图**（可传 Drive/缓存里的文件名，或直接传本地 `.safetensors` 路径，默认强度 `0.9`）：
  ```bash
  python cli/image.py --lora "my_char_v1.safetensors" --lora-strength 0.9 -p "candid photo of ohwx woman in a red evening dress at a sunlit cafe"
  ```
  *(支持重复传 `--lora` 叠加多个 LoRA 并分别指定强度，例如 `--lora "my_char_v1.safetensors:0.85" --lora "style.safetensors:0.5"`；若希望自训 LoRA 脸部还原最稳，可加 `--no-turbo --steps 25 --cfg 3.0`。)*

**批量处理整个文件夹 / 清单（`--input-dir` / `--list` / `--count`）**：
* **整个文件夹逐张自动改图**（按文件名排序，每张自动上传 → 渲染 → 成品拉回 `images/` → **成功处理的原图自动移入 `assets_finished/`**；失败的留在 `assets/` 方便断点重跑）：
  ```bash
  python cli/image.py --input-dir assets --prompt "你的统一改图指令"
  ```
* **清单文件（每张图配不同提示词）**：建一个 UTF-8 文本 `jobs.txt`（支持 `图片路径 | 专属指令`，不写 `|` 则复用 `-p` 默认指令，`#` 开头为注释）：
  ```bash
  python cli/image.py --list jobs.txt
  ```
* **每张原图抽多张 + 指定输出子目录**（原图只上传一次，连续换种子出图极快）：
  ```bash
  python cli/image.py --input-dir assets --prompt "..." --count 3 -o images/batch1
  ```

**常用参数速查（`cli/image.py`）**：
* `-s, --session`：指定 Colab 会话名（默认 `vid-gpu`）
* `--input-dir`：批量处理指定文件夹下的图片（成功后自动将原图移至 `<文件夹名>_finished/`）
* `--done-dir`：手动指定已完成原图的归档目录
* `--keep-input`：处理完成后保留原图在原文件夹内（不移动）
* `--list`：批量读取图片列表文件（`path | prompt`）
* `--count`：每张图/每次文生图连续抽几张（默认 `1`）
* `--stop-on-error`：批量出错时立刻停止（默认跳过继续跑剩余图片）
* `--steps`：默认 `8`（可选 `4` 走 4 步 Turbo；加 `--no-turbo` 默认 `35`）
* `--cfg`：默认 Turbo `1.0` / 非 Turbo `5.0`
* `--resolution`：目标尺度基数，32 的倍数（默认 `1024`）
* `--width` / `--height`：手动指定宽高（默认 `0` 按首图比例自动对齐）
* `--seed`：固定随机种子
* `--lora`：挂载自定义 LoRA（支持文件名或本地 `.safetensors` 路径，可附加 `:强度` 后缀如 `:0.85`，可重复传多个）
* `--lora-strength`：`--lora` 未显式写 `:强度` 时的默认权重（默认 `0.9`）
* `--save-drive`：额外复制一份到 Drive `AI_Model/outputs/images/`（默认关闭）
* `--no-notify`：关闭完成时的 Windows 弹窗与提示音（默认开启）
* `-o, --out`：单图模式为输出文件路径；批量/`--count > 1` 时为输出目录

---

### ③ 生视频（`cli/video.py` — Wan 2.2 14B & MiniMax H3）

* **Wan 2.2 14B 图生视频（默认 4 步加速）**：
  ```bash
  python cli/video.py --mode wan22 --image "portrait.jpg" --prompt "slow cinematic camera push in, natural motion"
  ```
* **快速试水（缩短为 3 秒，出片速度几乎翻倍）**：
  ```bash
  python cli/video.py --mode wan22 --image "portrait.jpg" --seconds 3 --prompt "gentle smile, hair blowing in the wind"
  ```
* **改图 + 转视频一条龙**（把 `cli/image.py` 输出的新图直接喂给 `cli/video.py`）：
  ```bash
  python cli/video.py --mode wan22 --image "images/output.png" --prompt "natural breathing and subtle movement"
  ```
* **MiniMax H3 纯文生 / 图生视频（自带原生 24fps 立体声；加 `-i` 就是图生视频）**：
  ```bash
  python cli/video.py --mode minimax --image "images/output.png" --prompt "动作描述... Audio: 声音描述"
  ```

**常用参数速查（`cli/video.py`）**：
* `--mode`：`wan22`（默认，必须配 `--image` 或 `--drive-image`）或 `minimax`（T2V / I2V 二合一）
* `--seconds`：目标时长秒数（默认 `5.0`）
* `--nsfw`：可选加载 Drive 里预置的扩展 LoRA（`wan22`: `NSFW-22-H/L-e8`；`minimax`: `M3_Unlocked_V3.2_B`）
* `--nsfw-strength`：额外 LoRA 权重（默认 `0.85`）
* `--lora-high` / `--lora-low`：手动指定自定义 LoRA 文件名（`minimax` 使用 `--lora-high`）
* `--no-turbo`：关闭 4 步/8 步加速 LoRA（质量更细，耗时更长）
* `--minimax-steps`：MiniMax H3 Turbo LoRA 版本，`4` 或 `8`（默认 `8`）
* `--save-drive`：额外复制一份到 Drive `AI_Model/outputs/videos/`（默认关闭）
* `--no-notify`：关闭完成时的 Windows 弹窗与提示音（默认开启）
* `-o, --out`：自定义本地保存路径（默认 `videos/<时间戳>_<mode>.mp4`）

---

### ④ 角色 LoRA 微调训练（`cli/train_lora.py` — Qwen-Image-2.1 + `ostris/ai-toolkit`）

准备 **8–15 张同一角色的不同服装/光线/角度照片**，一键全自动完成：**打包私密上传 → VLM 自动打标（加触发词）→ 每 100 步出同种子对比图 + 存盘 → 拉回本地对比网格、Loss 曲线和成品 `.safetensors`**。

* **隐私安全边界**：训练照片**全程只留在 Colab 临时盘 `/content/train_data/`（关机即销毁），绝不写入 Google Drive**；只有训练完的 LoRA `.safetensors` 权重才会自动备份到 Google Drive `AI_Model/loras/Qwen-Image/` 并同步下载到本地 `trained_loras/<任务名>/`。

#### 一键入门命令（500 步实验，L4 约 5–10 分钟）

```bash
# 把 8-15 张同一角色的照片放进 train_data/（不同衣服、光线、背景最好）

colab new -s train-gpu --gpu L4
colab drivemount -s train-gpu
python cli/train_lora.py --data-dir train_data --name my_char_v1 --trigger "ohwx woman"
```

训练完成后：
1. 本地 `trained_loras/my_char_v1/` 会自动生成：
   * `comparison_grid.png`：**Step 0 → 100 → 200 → 300 → 400 → 500 同种子对比大图**
   * `loss_curve.png` + `loss_history.csv`：Loss 曲线与数值日志
   * `captions_summary.txt`：VLM 自动为每张照片生成的英文打标词
   * `my_char_v1.safetensors`：最终成品 LoRA 权重
2. 成品也会同步备份进 Drive `AI_Model/loras/Qwen-Image/my_char_v1/`（所有中间步数都有保存），可直接配合 `cli/image.py` 验货：
   ```bash
   python cli/image.py --lora "my_char_v1.safetensors" --lora-strength 0.9 -p "candid photo of ohwx woman in a red evening dress at a sunlit cafe"
   ```
3. 收工关机销毁临时盘与训练照片：
   ```bash
   colab stop -s train-gpu
   ```

#### 微调结果解读与核心调参

1. **怎么看 `comparison_grid.png`（比 Loss 更重要）**：
   * **Step 0（基准）**：底模尚未认识该角色，生成随机人脸。
   * **Step 100（欠拟合 / Underfitting）**：开始出现脸型轮廓，但神似度还不够。
   * **Step 200–400（甜点区 / Sweet Spot）**：五官神似，且能自由穿上提示词里的新衣服、待在全新场景里。**如果 Step 300 比 Step 500 更自然，直接在 Drive `AI_Model/loras/Qwen-Image/my_char_v1/` 里挑 300 步权重使用即可。**
   * **Step 500+（过拟合 / Overfitting）**：如果人像变僵硬、皮肤失真，或无论怎么改提示词都被拉回训练集里的旧衣服/旧背景，说明步数或学习率过高。
2. **怎么看 `loss_curve.png`**：
   * Flow-Matching 模型的单步 Loss 因随机采样噪声和时间步，**锯齿上下震荡完全正常**，重点看平滑趋势是否稳步下降后趋于平缓。
   * **不要迷信“Loss 越低越好”**：Loss 贴地不动通常意味着模型把训练集背景也死记硬背下来了（过拟合）。
3. **核心参数说明**：
   * `--base`：训练底模，默认 `official`（`Comfy-Org/Qwen-Image-2.1`），也可选 `uncensored`（`chatrlabs` `step90000`，与 `cli/image.py` 默认推理底模完全一致）。
   * `--trigger`（触发词，默认 `ohwx woman`）：给角色起的专属暗号（男性角色可改成 `--trigger "ohwx man"`）。
   * `--lr`（学习率，默认 `1e-4`）：不到 200 步就过拟合/崩坏时降到 `5e-5`；到 500 步还不像时升到 `2e-4`。
   * `--rank`（LoRA 秩，默认 `16`）：单角色推荐 `16`；复杂细节或特定画风可开 `32`。
   * `--steps`（总步数，默认 `500`）：照片 > 25 张时可加到 `800`；照片 < 6 张时留意 Step 200–300 中间档。
   * `--lora-strength`（推理权重，默认 `0.9`）：用 `cli/image.py` 出图感觉略僵硬时，降到 `0.7–0.8` 往往更自然。

---

### ⑤ 收工关机（省算力点）

使用完**务必关机**，否则 GPU 会持续计费：

```bash
colab stop -s vid-gpu
colab sessions
colab usage
```

---

## 4. Google Drive `AI_Model/` 目录结构与模型清单

所有模型统一放在 Google Drive `MyDrive/AI_Model/` 下（`colab/server.py` 会自动生成 `extra_model_paths.yaml` 映射）：

* **生图 / 改图 — Qwen-Image-2.1 Omni**（运行 `colab/download_qwen21.py` 自动下载）：
  * `diffusion_models/Qwen-Image/`：`qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors`（6.76 GB）
  * `text_encoders/`：`qwen3vl_8b_int8_convrot.safetensors`（8.71 GB）
  * `vae/`：`qwen_image_2.1_vae_bf16.safetensors`（0.63 GB）
  * `loras/Qwen-Image/`：`chatrlabs-omni-turbo-8step-fp32.safetensors`（0.63 GB）、`chatrlabs-omni-turbo-4step-fp32.safetensors`（0.63 GB）
* **视频模型 — Wan 2.2 14B I2V**（运行 `colab/download_video_models.py` 自动下载）：
  * `diffusion_models/Wan2.2/`：`wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors`（13.31 GB）、`wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors`（13.31 GB）
  * `loras/Wan2.2/`：`wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors`（1.14 GB）、`low_noise`（1.14 GB）；可选自定义 LoRA（如 `--nsfw` 对应的 `NSFW-22-H-e8.safetensors` / `NSFW-22-L-e8.safetensors` 可通过 `CIVITAI_SPEC` 下载或自行放入）
  * `text_encoders/`：`umt5_xxl_fp8_e4m3fn_scaled.safetensors`（6.27 GB）
  * `vae/`：`wan_2.1_vae.safetensors`（0.24 GB）
* **视频模型 — MiniMax H3**（运行 `colab/download_video_models.py` 自动下载）：
  * `diffusion_models/MiniMax-H3/`：`minimax_h3_fl2va_pruned_w6a8.safetensors`（14.89 GB）
  * `text_encoders/`：`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（14.61 GB）
  * `vae/`：`minimax_h3_video_vae_int8_convrot.safetensors`（2.62 GB）、`minimax_h3_audio_vae_fp32.safetensors`（0.56 GB）
  * `loras/MiniMax-H3/`：`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`（1.82 GB）、`minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`（1.82 GB）；可选扩展 LoRA（如 `M3_Unlocked_V3.2_B.safetensors`）
* **网页工作流可选底模**（用于 `workflows/3in1_switch.json`）：
  * `checkpoints/FLUX/`：`flux1-dev-fp8.safetensors`
  * `checkpoints/Illustrious/`：`Illustrious-XL-v2.0.safetensors`
  * `diffusion_models/Z-Image/`：`z_image_turbo_bf16.safetensors`
  * `text_encoders/`：`qwen_3_4b_fp8_mixed.safetensors`；`vae/`：`ae.safetensors`

---

## 5. 用便宜 CPU 机补下载模型（支持 HF / Civitai Token）

用最低消耗的 CPU 机把模型拉进 Google Drive `AI_Model/`，下完立刻关掉，不浪费 GPU 算力点：

```bash
colab new -s model-dl
colab drivemount -s model-dl
colab exec -s model-dl --timeout 0 -f colab/download_qwen21.py
colab exec -s model-dl --timeout 0 -f colab/download_video_models.py
colab stop -s model-dl
```

* **可选 HuggingFace Token（遇到 Colab 共享 IP 限流或受限仓库时）**：
  通过 `--env HF_TOKEN=hf_xxx` 临时传入，**不要写死进脚本**（`colab/download_qwen21.py`、`colab/download_video_models.py`、`colab/server.py` 均支持）：
  ```bash
  colab exec -s model-dl --timeout 0 --env HF_TOKEN=hf_xxx -f colab/download_qwen21.py
  ```
* **下载 Civitai 模型 / 自定义 LoRA（需要 `CIVITAI_TOKEN`）**：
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
  *(macOS/Linux 将换行符 `^` 换成 `\`，或合并成一行；也可以直接把 `(相对路径, URL, 最小MB)` 填进 `colab/download_video_models.py` 的 `CIVITAI_TASKS` 列表后再配合 `--env CIVITAI_TOKEN=...` 运行。)*

---

## 6. 常见问题速查

1. **如何查看后台 SSD 预热进度？**
   ```bash
   colab download -s vid-gpu /content/preload.log preload.log
   ```
2. **提示 `Connection was lost.` 或 `Read timed out.` 怎么办？**
   * `cli/image.py`、`cli/video.py` 与 `cli/train_lora.py` 已内置自动强杀卡死子进程 → `colab restart-kernel` → 最多重试 3 次，通常会自动恢复。
   * 如果是在**提交渲染之后**断连（屏幕已打印 `Submitted prompt_id=...`），远端 ComfyUI 仍在继续出片，等 1–2 分钟手动把成品拉回本地即可：
     ```bash
     colab download -s vid-gpu /content/last_video.mp4 ./videos/out.mp4
     colab download -s vid-gpu /content/last_image.png ./images/out.png
     ```
   * 手动重连远端内核：`colab restart-kernel -s vid-gpu`
3. **新模型提示找不到节点（例如 `MiniMaxH3ImageToVideo` 或 `TextEncodeQwenImage21`）？**
   ```bash
   colab exec -s vid-gpu --env UPDATE_COMFY=1 --timeout 0 -f colab/server.py
   ```
4. **隐私与合规建议**
   * 成品默认仅保存在本地 `images/` 与 `videos/`，不写入 Google Drive；
   * 严禁生成或训练涉及未成年人或未经授权的真实人物侵权内容；
   * 用完顺手 `colab stop -s vid-gpu`，既省算力点又销毁 `/content/` 临时盘里的所有中间文件。

---

## 致谢

本项目站在许多优秀开源项目与云平台之上，特此诚挚感谢：

* **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** 与 **[Comfy-Org](https://huggingface.co/Comfy-Org)** —— 感谢提供了强大的模块化推理引擎、简洁的 REST API 以及开箱即用的量化/拆分模型权重包，让无 UI 自动化成为可能。
* **[Google Colab](https://colab.research.google.com/)** 与 **[google-colab-cli](https://github.com/googlecolab/google-colab-cli)** —— 感谢提供了高性价比的云端 GPU（L4 / A100 / G4）与官方 CLI 工具，让我们无需浏览器即可在本地终端直接调度云端算力与传输文件。
* **[ostris/ai-toolkit](https://github.com/ostris/ai-toolkit)** —— 感谢提供了高质量的 Qwen-Image-2.1 LoRA 训练框架。
* **开源模型社区** —— 感谢 **Qwen 团队**（Qwen-Image-2.1 & Qwen3-VL）、**Wan 团队**（Wan 2.2）、**MiniMax**（MiniMax H3）、**chatrlabs** 以及 **HuggingFace** 与 **Civitai** 社区的所有贡献者。

---

## License

MIT License — 详见 [LICENSE](./LICENSE)。
