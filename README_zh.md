<div align="center">
<pre>
██████╗  ███████╗███╗   ██╗██╗███████╗
██╔════╝ ██╔════╝████╗  ██║██║██╔════╝
██║  ███╗█████╗  ██╔██╗ ██║██║█████╗  
██║   ██║██╔══╝  ██║╚██╗██║██║██╔══╝  
╚██████╔╝███████╗██║ ╚████║██║███████╗
 ╚═════╝ ╚══════╝╚═╝  ╚═══╝╚═╝╚══════╝
</pre>
</div>

<div align="center">

# 🔮 GENIE: [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 轻量级推理引擎

**在 CPU 上体验近乎即时的语音合成**

[简体中文](./README_zh.md) | [English](./README.md)

</div>

---

**GENIE** 是一个基于开源 TTS 项目 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 构建的轻量级推理引擎。它集成了 TTS
推理、ONNX 模型转换、API 服务端以及其他核心功能，旨在提供极致的性能和便利性。

* **✅ 支持的模型版本：** GPT-SoVITS V2, V2ProPlus
* **✅ 支持的语言：** 日语、英语、中文、韩语
* **✅ 支持的 Python 版本：** >= 3.10

---

## 🎬 演示视频

- **[➡️ 观看演示视频（中文）](https://www.bilibili.com/video/BV1d2hHzJEz9)**

---

## 🚀 性能优势

GENIE 针对原始模型进行了优化，以实现出色的 CPU 性能。

| 特性         |  🔮 GENIE   | 官方 PyTorch 模型 | 官方 ONNX 模型 |
|:-----------|:-----------:|:-------------:|:----------:|
| **首次推理延迟** |  **1.13s**  |     1.35s     |   3.57s    |
| **运行时大小**  | **\~200MB** |    \~数 GB     | 与 GENIE 相似 |
| **模型大小**   | **\~230MB** |  与 GENIE 相似   |  \~750MB   |

> 📝 **延迟测试说明：** 所有延迟数据均基于 100 个日语句子（每句约 20 个字符）的测试集取平均值。测试环境为 CPU i7-13620H。

---

## 🏁 快速开始

> **⚠️ 重要提示：** 建议在 **管理员模式** 下运行 GENIE，以避免潜在的性能下降。

### 📦 安装

通过 pip 安装：

```bash
pip install genie-tts
```

## 📥 预训练模型

首次运行 GENIE 时，需要下载资源文件（**~391MB**）。您可以按照库的提示自动下载。

> 或者，您可以从 [HuggingFace](https://huggingface.co/High-Logic/Genie/tree/main/GenieData) 手动下载文件并将其放置在本地文件夹中。然后在导入库
**之前** 设置 `GENIE_DATA_DIR` 环境变量：

```python
import os

# 设置手动下载的资源文件路径
# 注意：请在导入 genie_tts 之前执行此操作
os.environ["GENIE_DATA_DIR"] = r"C:\path\to\your\GenieData"

import genie_tts as genie

# 库现在将从指定目录加载资源
```

如果你想启用**仅用于中文推理**、用于改善中文韵律的可选 Chinese RoBERTa 文本特征，也可以这样下载：

```python
import genie_tts as genie

# 只下载可选的 Chinese RoBERTa 资源
genie.download_roberta_data()

# 或者直接走内置的完整资源下载流程，
# 该流程现在也会顺带下载可选的 Chinese RoBERTa 资源
genie.download_genie_data()
```

这些 RoBERTa 特征仅用于**中文**路径，以改善中文韵律；
它们**不应该用于**日语 / 英语 / 韩语推理。

### ⚡️ 快速试用

还没有 GPT-SoVITS 模型？没问题！
GENIE 包含几个预定义的说话人角色，您可以立即使用 —— 例如：

* **Mika (聖園ミカ)** — *蔚蓝档案 (Blue Archive)* (日语)
* **ThirtySeven (37)** — *重返未来：1999 (Reverse: 1999)* (英语)
* **Feibi (菲比)** — *鸣潮 (Wuthering Waves)* (中文)

您可以在此处浏览所有可用角色：
**[https://huggingface.co/High-Logic/Genie/tree/main/CharacterModels](
https://huggingface.co/High-Logic/Genie/tree/main/CharacterModels)**

使用以下示例进行尝试：

```python
import genie_tts as genie
import time

# 首次运行时自动下载所需文件
genie.load_predefined_character('mika')

genie.tts(
    character_name='mika',
    text='どうしようかな……やっぱりやりたいかも……！',
    play=True,  # 直接播放生成的音频
)

genie.wait_for_playback_done()  # 确保音频播放完成
```

### 🎤 TTS 最佳实践

一个简单的 TTS 推理示例：

```python
import genie_tts as genie

# 第一步：加载角色语音模型
genie.load_character(
    character_name='<CHARACTER_NAME>',  # 替换为您的角色名称
    onnx_model_dir=r"<PATH_TO_CHARACTER_ONNX_MODEL_DIR>",  # 包含 ONNX 模型的文件夹
    language='<LANGUAGE_CODE>',  # 替换为语言代码，例如 'en', 'zh', 'jp', 'kr'
)

# 第二步：设置参考音频（用于情感和语调克隆）
genie.set_reference_audio(
    character_name='<CHARACTER_NAME>',  # 必须与加载的角色名称匹配
    audio_path=r"<PATH_TO_REFERENCE_AUDIO>",  # 参考音频的路径
    audio_text="<REFERENCE_AUDIO_TEXT>",  # 对应的文本
)

# 第三步：运行 TTS 推理并生成音频
genie.tts(
    character_name='<CHARACTER_NAME>',  # 必须与加载的角色匹配
    text="<TEXT_TO_SYNTHESIZE>",  # 要合成的文本
    play=True,  # 直接播放音频
    save_path="<OUTPUT_AUDIO_PATH>",  # 输出音频文件路径
)

genie.wait_for_playback_done()  # 确保音频播放完成

print("🎉 Audio generation complete!")
```

---

## 🔧 模型转换（零 PyTorch 依赖 · 支持 v2 / v2Pro / v2ProPlus / v4 / v5dev / v5turbo 与 HuggingFace 仓库直转）

内置转换工具采用**纯 Python/NumPy 延迟解析器 + 编程式 ONNX 构图器**，无需安装 PyTorch 即可直接转换标准 GPT-SoVITS **v2、v2Pro、v2ProPlus、v4、v5dev、v5turbo** 的 `.ckpt`/`.pth`/`.safetensors` 权重（包括 FP16 导出权重、Lightning `state_dict`、原始训练 `G_*.pth`、**V4/V5 PEFT LoRA 权重纯 NumPy 自动合并**、**48 kHz HiFi-GAN 声码器转换**以及嵌套 `s1/`+`s2/` 多轮仓库如 `Moear/AzurLane-GPT-SoVITS-v2ProPlus`），并自动识别架构、校验 `SHA256SUMS` 与外部权重偏移：

### 1. 直接转换 HuggingFace 仓库（推荐，仅按需下载选定的单组权重）

```python
import genie_tts as genie

# 预览仓库内所有可用 .ckpt / .pth 及推荐配对（不下载权重）
info = genie.list_hf_checkpoints("https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus")

# 直接拉取并转换（例如挑选中文推荐的第 14 轮 GPT 搭配共享第 8 轮 SoVITS）
genie.convert_from_huggingface(
    "https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus",
    output_dir=r"./CharacterModels/azurlane_zh",
    ckpt_filter="e14",   # 日语可改为 "e12"
)
```

### 2. 转换本地单文件对或嵌套目录（含 V4 / V5 全量与 LoRA）

```python
import genie_tts as genie

# 方式 A：指定本地 .ckpt 与 .pth（自动识别 v2/v2Pro/v2ProPlus/v4/v5dev/v5turbo）
genie.convert_to_onnx(
    torch_pth_path=r"<YOUR .PTH MODEL FILE>",
    torch_ckpt_path=r"<YOUR .CKPT CHECKPOINT FILE>",
    output_dir=r"<ONNX MODEL OUTPUT DIRECTORY>",
    # 若离线转换 V4/V5 LoRA 或将 48 kHz 声码器一并打包进角色目录，可额外传入：
    # base_model_path=r"./s2Gv5turbo.pth",
    # vocoder_pth_path=r"./vocoder.pth",
)

# 方式 B：自动递归扫描本地目录（兼容 all-characters/s1 + s2 等嵌套布局）
genie.convert_directory(
    source_dir=r"./AzurLane-GPT-SoVITS-v2ProPlus",
    output_dir=r"./CharacterModels/azurlane_jp",
    ckpt_filter="e12",
)

# 方式 C：单独转换 48 kHz HiFi-GAN 声码器（可选；首次加载 V4/V5 模型时会自动下载并共享缓存）
genie.convert_vocoder(r"./vocoder.pth", r"./GenieData/Vocoders/v5")
```

### 3. 命令行工具（`genie-convert` / `python -m genie_tts.Converter`）

```bash
# 查看 HuggingFace 仓库内所有可选权重
python -m genie_tts.Converter --hf https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus --list

# 按筛选条件直接下载并转换，同时执行 ONNX Runtime 加载校验
python -m genie_tts.Converter \
  --hf https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus \
  --ckpt-filter e14 \
  --output ./CharacterModels/azurlane_zh \
  --verify-ort

# 转换 V4 / V5（v5turbo / v5dev）LoRA 权重（不传 --base-model 时会自动拉取官方对应底模合并）
python -m genie_tts.Converter \
  --ckpt ./my_v5turbo.ckpt \
  --pth ./my_v5turbo_lora.pth \
  --base-model ./s2Gv5turbo.pth \
  --output ./CharacterModels/my_v5turbo \
  --verify-ort

# 单独转换 V4/V5 48 kHz HiFi-GAN 声码器
python -m genie_tts.Converter --vocoder-only ./vocoder.pth --output ./GenieData/Vocoders/v5

# 检查本地权重架构（无需加载全部权重入内存）
python -m genie_tts.Converter --inspect ./model.pth
```

> 亦可直接通过 FastAPI `POST /v1/convert`（支持传入 `hf_repo`、`base_model_path`、`vocoder_pth_path` 与 `load_as_voice` 实现转换后热加载）或 `GET /v1/convert/hf` 远程调用。V4/V5 音色自动输出原生 **48 kHz** 音频（CPU 推荐优先使用 4 步 `v5turbo`；`v4` 默认 8 步，`v5dev` 默认 32 步 + CFG 1.30），单次请求亦可通过 `sample_steps` / `cfg_rate` 动态调节。仅极早期 PyTorch < 1.6 非 ZIP 格式权重才需回退安装 `torch`。

---

## 🌐 内置 TTS Web 网关与 FastAPI 语音服务

GENIE 内置开箱即用的**轻量自部署 TTS Web 网关**（`http://127.0.0.1:8000/`，零构建、零外部 CDN）与 FastAPI 语音服务，涵盖 **在线合成体验**、**可用模型广场与在线转换**、**SQLite 持久化 API 密钥管理**（默认打码、随时查看复制、按 Key 限流）、**运行状态监控与调用日志**，以及 **OpenAI 兼容接口**、**多格式音频编码**（`mp3`/`wav`/`opus`/`ogg`/`flac`/`pcm`）、**HTTP / WebSocket 双向流式合成** 与 Swagger 文档（`/docs`）：

```python
import genie_tts as genie

# 启动服务与内置 Web 网关（也可直接运行 `python -m genie_tts.Server`）
genie.start_server(
    host="0.0.0.0",  # 主机地址
    port=8000,  # 端口
    workers=1  # 工作进程数
)
```

### Web 网关与主要 API 一览

| 类别 | 端点 | 说明 |
| :--- | :--- | :--- |
| **内置 Web 网关** | `GET /` · `/gateway/public/*` · `/gateway/admin/*` | 极简四标签工具界面（**在线合成 / 可用模型 / 密钥管理 / 状态与日志**），深浅主题与中英切换，内置 SQLite 落盘（`GenieData/gateway.db`），支持 `GENIE_ADMIN_PASSWORD` 口令解锁与访客 IP 限流试听 |
| **OpenAI 兼容** | `POST /v1/audio/speech` · `GET /v1/models` | 直接兼容 OpenAI Python/JS SDK、OpenWebUI、LobeChat、Dify、SillyTavern 等，支持 `mp3`/`wav`/`opus`/`ogg`/`flac`/`pcm`、语速 `speed`（WSOLA 变调保持）、`voice:preset` 情感切换与 `stream=true` |
| **标准/流式合成** | `POST /v1/tts` · `GET /v1/tts` | 支持二进制流或 JSON+Base64 返回、采样率重采样、句间停顿 `pause_ms`、响度归一化、V4/V5 `sample_steps` 与 `cfg_rate`，以及浏览器 `<audio src="/v1/tts?voice=mika&text=...&format=mp3">` 直连 |
| **实时 WebSocket** | `WS /v1/tts/ws` | 面向 LLM 语音对话代理的双向流式输入输出（自动按句切分并实时回传音频帧） |
| **批量/多角色对话** | `POST /v1/tts/batch` | 批量合成或跨角色拼接单轨音频，支持返回逐句毫秒级时间戳 |
| **长文本异步任务** | `POST /v1/tasks/tts` · `GET /v1/tasks/{id}` · `GET /v1/tasks/{id}/audio` | 提交长文本后台合成（`202 Accepted`）、轮询进度、下载成品音频或取消任务 |
| **音色与参考音频** | `GET/POST/DELETE /v1/voices` · `/v1/voices/{id}/references[/upload]` | 查询/加载/卸载音色，支持 Base64 或 `multipart/form-data` 在线上传参考音频并管理多情感预设 |
| **可观测性与运维** | `GET /docs` · `GET /v1/status` · `GET /v1/metrics` · `POST /v1/system/trim` | Swagger 文档、CPU/RSS 内存监控、平均 RTF 指标与手动释放内存接口 |

### OpenAI SDK 零改动接入示例

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-genie-YOUR_KEY")
with client.audio.speech.with_streaming_response.create(
    model="genie-tts",
    voice="mika",  # 或 "mika:happy" 指定情感预设
    input="你好！欢迎使用 Genie-TTS 语音合成服务。",
    response_format="mp3",
    speed=1.0,
) as response:
    response.stream_to_file("output.mp3")
```

> 可在 Web 网关「密钥管理」页直接创建密钥，或通过环境变量 `GENIE_API_KEY` / `GENIE_API_KEYS` 开启鉴权（支持 `Authorization: Bearer`、`X-API-Key` 或 `?api_key=`）。公网部署建议设置 `GENIE_ADMIN_PASSWORD` 锁定管理页，同时访客仍可通过受 IP 限流与字数限制的通道在线试听。原有 `/load_character`、`/set_reference_audio`、`/tts` 等旧版端点全部保留兼容。


---

## 🐳 Docker 部署（含 1GB–2GB 低配服务器常驻方案）

Genie-TTS 提供多阶段精简构建的 CPU `Dockerfile`、标准 `docker-compose.yml` 与低配专用 `docker-compose.lite.yml`，支持 `linux/amd64` 与 `linux/arm64` 双架构：

- **`ghcr.io/fanqiecd/genie-tts:latest`**：完整中/英/日/韩四语种（已剔除 `hf_xet`、`sounddevice`、`watchfiles`、`pip`/`wheel`、`onnx/backend/test` 与冗余字节码）。
- **`ghcr.io/fanqiecd/genie-tts:slim`**：中英双语超轻量镜像（按需构建 `GENIE_LANGS=zh,en`，跳过日语/韩语大型 MeCab 词典，再省 ~180MB 镜像体积）。

### 快速启动

```bash
# 方式 A：标准部署（四语种全功能，默认已开启低内存常驻优化）
cp .env.example .env
docker compose pull && docker compose up -d

# 方式 B：低配服务器超轻量常驻（1C/1GB - 2C/2GB VPS 推荐，拉取 :slim 镜像并跳过 RoBERTa）
docker compose -f docker-compose.lite.yml pull && docker compose -f docker-compose.lite.yml up -d

# 或本地按需仅打包指定语种（例如仅中英：GENIE_LANGS=zh,en）
# GENIE_LANGS=zh,en docker compose up -d --build

# 检查服务健康状态与实时 RSS 内存
curl http://127.0.0.1:8000/v1/status
```

> **中国大陆网络环境：** 如需本地构建，在执行 `docker compose up -d --build` 前取消 `.env` 中 `APT_MIRROR`、`PIP_INDEX_URL` 和 `HF_ENDPOINT=https://hf-mirror.com` 的注释即可自动使用国内镜像加速构建与模型下载。

### 低内存常驻优化机制

Docker 镜像默认启用 `GENIE_MEMORY_PROFILE=low` 与 `MALLOC_ARENA_MAX=2`，让低成本 VPS 也能轻松 24/7 常驻运行：

1. **零拷贝外部权重加载（`add_external_initializers`）**：消除加载模型时 250–500MB 的 protobuf 序列化内存尖峰，防止小内存服务器 OOM。
2. **关闭 ORT Arena 常驻膨胀 + Linux `malloc_trim(0)`**：单角色推理活跃内存较默认模式再降约 **50%+**，且自动适配容器 cgroup CPU 配额与关闭忙等自旋（`GENIE_ORT_ALLOW_SPINNING=0`）。
3. **一次性辅助模型用后即放（`GENIE_RELEASE_AUX_MODELS=1`）**：CN-HuBERT（~400MB）与声纹模型（~80MB）在提取参考音特征缓存后立即释放，并支持 RoBERTa `fp16` 下载（体积减半）+ 动态 `int8` 量化（内存降约 4x）。
4. **空闲自动卸载 + 无感重载（`GENIE_IDLE_UNLOAD_SECONDS=300`）**：服务空闲达到阈值后自动释放 ONNX 会话（常驻 RSS 降至 ~80–120MB），下次请求到达时透明热重载；亦支持随时调用 `POST /v1/system/trim` 手动回收内存。

### 使用预设角色快速测试

```bash
# 加载预设角色（可选 mika / feibi / thirtyseven）
curl -X POST http://127.0.0.1:8000/load_predefined_character \
  -H "Content-Type: application/json" \
  -d '{"character_name": "mika"}'

# 合成语音并保存到挂载目录 ./Output/demo.wav
curl -X POST http://127.0.0.1:8000/tts \
  -H "Content-Type: application/json" \
  -d '{"character_name": "mika", "text": "どうしようかな……やっぱりやりたいかも……！", "save_path": "/app/Output/demo.wav"}' \
  --output /dev/null
```

### 挂载目录与常用环境变量

| 挂载目录 / 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `./GenieData:/app/GenieData` | 首次启动自动下载 | 基础模型与 G2P 资源目录（含可选中文 RoBERTa） |
| `./CharacterModels:/app/CharacterModels` | 空 | 自定义或预设角色 ONNX 模型目录 |
| `./ReferenceAudios:/app/ReferenceAudios` | 空 | 参考音频目录（支持 `.wav`/`.mp3`/`.flac`/`.ogg`/`.aiff`） |
| `./Output:/app/Output` | 空 | `/tts` 传入 `save_path` 时的输出目录 |
| `GENIE_MEMORY_PROFILE` | Docker:`low` / 本机:`balanced` | 内存策略：`low`（低配 VPS 推荐）、`balanced`（Arena 推理后自动收缩）或 `performance`（极限速度） |
| `GENIE_RELEASE_AUX_MODELS` | Docker:`1` | 提取参考音嵌入后立即释放 CN-HuBERT / 声纹模型（节省 ~450MB 常驻内存） |
| `GENIE_IDLE_UNLOAD_SECONDS` | Docker:`300` | 空闲自动释放 ONNX 会话秒数（`0` 关闭；释放后下次请求自动重载） |
| `GENIE_TASK_MAX_MEMORY_MB` | `64` (`low`) / `256` | 异步长文本任务结果音频在内存中的总占用上限（MB） |
| `GENIE_AUTO_DOWNLOAD` | `1` | 挂载目录为空时自动下载 `GenieData` |
| `GENIE_DOWNLOAD_ROBERTA` / `GENIE_ROBERTA_VARIANT` / `GENIE_ROBERTA_PRECISION` | `1` / `fp16` / `int8` | 中文 RoBERTa 开关、下载精度（`fp16` 省一半磁盘）与运行量化精度（`int8` 省约 4x 内存）；低配可设 `GENIE_DOWNLOAD_ROBERTA=0` |
| `GENIE_LANGS` *(构建参数)* | `all` | 镜像内打包语种：`all` 或子集如 `zh,en`（`:slim` 镜像默认值，约小 180MB） |
| `GENIE_ADMIN_PASSWORD` | *(空 = 本地开放)* | Web 网关管理口令（设置后锁定密钥管理、模型加载/转换与日志页；本地或内网自用可留空） |
| `GENIE_ALLOW_GUEST_PLAYGROUND` / `GENIE_GATEWAY_DB_PATH` | `1` / `GenieData/gateway.db` | 开启管理口令后是否允许访客免密在线试听；SQLite 密钥与日志落盘路径 |
| `GENIE_T2S_PRECISION` | `int8` | T2S CPU 优化模式：`int8`（默认，融合 Transformer + `DynamicQuantizeMatMul`）、`fp32`（无损融合）或 `raw` |
| `GENIE_CFM_PRECISION` | `int8` | V4/V5 CFM DiT CPU 优化模式：`int8`（默认，`DynamicQuantizeMatMul` + 融合 `MultiHeadAttention`）或 `fp32` |
| `GENIE_CFM_STEPS` / `GENIE_CFM_CFG_RATE` | *(按模型默认)* | 全局覆写 V4/V5 CFM 采样步数（默认 `v5turbo=4`、`v4=8`、`v5dev=32`）与 CFG 引导强度（`v5dev=1.30`，其余 `0.0`） |
| `GENIE_FOLD_VITS_WEIGHT_NORM` | `1` | 加载时无损预折叠 VITS `weight_norm` 权重（`1`/`0`） |
| `GENIE_ORT_INTRA_THREADS` / `GENIE_ORT_T2S_STAGE_THREADS` | *(自动)* | 可选 ONNX Runtime 线程数覆写（默认按物理核与容器 cgroup CPU 配额自动调优） |
| `HF_ENDPOINT` | `https://huggingface.co` | HuggingFace 地址（国内可设为 `https://hf-mirror.com`） |

---

## 📝 路线图

* [x] **🌐 语言扩展**

    * [x] 添加对 **中文** 和 **英文** 的支持。

* [x] **🚀 模型兼容性**

    * [x] 支持 `V2`、`V2Pro` 与 `V2ProPlus`。
    * [x] 支持 `V4`、`V5dev` 与 `V5turbo`（零 PyTorch 转换、LoRA 自动合并、48 kHz HiFi-GAN、CPU INT8 DiT 加速）。
    * [ ] 支持旧版 `V3`（24 kHz BigVGAN）与后续新版本。

* [x] **📦 简易部署**

    * [x] 提供 **Docker 部署方案**（`Dockerfile` 与 `docker-compose.yml`）。
    * [x] 提供开箱即用的 **Windows 整合包**。

---
