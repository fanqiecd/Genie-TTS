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

# 🔮 GENIE: [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) Lightweight Inference Engine

**Experience near-instantaneous speech synthesis on your CPU**

[简体中文](./README_zh.md) | [English](./README.md)

</div>

---

**GENIE** is a lightweight inference engine built on the open-source TTS
project [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS). It integrates TTS inference, ONNX model conversion, API
server, and other core features, aiming to provide ultimate performance and convenience.

* **✅ Supported Model Version:** GPT-SoVITS V2, V2ProPlus
* **✅ Supported Language:** Japanese, English, Chinese, Korean
* **✅ Supported Python Version:** >= 3.10

---

## 🎬 Demo Video

- **[➡️ Watch the demo video (Chinese)](https://www.bilibili.com/video/BV1d2hHzJEz9)**

---

## 🚀 Performance Advantages

GENIE optimizes the original model for outstanding CPU performance.

| Feature                     |  🔮 GENIE   | Official PyTorch Model | Official ONNX Model |
|:----------------------------|:-----------:|:----------------------:|:-------------------:|
| **First Inference Latency** |  **1.13s**  |         1.35s          |        3.57s        |
| **Runtime Size**            | **\~200MB** |      \~several GB      |  Similar to GENIE   |
| **Model Size**              | **\~230MB** |    Similar to GENIE    |       \~750MB       |

> 📝 **Latency Test Info:** All latency data is based on a test set of 100 Japanese sentences (\~20 characters each),
> averaged. Tested on CPU i7-13620H.

---

## 🏁 QuickStart

> **⚠️ Important:** It is recommended to run GENIE in **Administrator mode** to avoid potential performance degradation.

### 📦 Installation

Install via pip:

```bash
pip install genie-tts
```

## 📥 Pretrained Models

When running GENIE for the first time, it requires downloading resource files (**~391MB**). You can follow the library's
prompts to download them automatically.

> Alternatively, you can manually download the files
> from [HuggingFace](https://huggingface.co/High-Logic/Genie/tree/main/GenieData)
> and place them in a local folder. Then set the `GENIE_DATA_DIR` environment variable **before** importing the library:

```python
import os

# Set the path to your manually downloaded resource files
# Note: Do this BEFORE importing genie_tts
os.environ["GENIE_DATA_DIR"] = r"C:\path\to\your\GenieData"

import genie_tts as genie

# The library will now load resources from the specified directory
```

If you want the optional Chinese RoBERTa text features used only for **Chinese inference**
to improve Chinese prosody, you can also download them with:

```python
import genie_tts as genie

# Download only the optional Chinese RoBERTa assets
genie.download_roberta_data()

# Or use the built-in full resource download flow,
# which now also downloads the optional Chinese RoBERTa assets
genie.download_genie_data()
```

These RoBERTa features are intended only for the **Chinese** path to improve Chinese prosody.
They **should not be used** for non-Chinese inference (Japanese / English / Korean).

### ⚡️ Quick Tryout

No GPT-SoVITS model yet? No problem!
GENIE includes several predefined speaker characters you can use immediately —
for example:

* **Mika (聖園ミカ)** — *Blue Archive* (Japanese)
* **ThirtySeven (37)** — *Reverse: 1999* (English)
* **Feibi (菲比)** — *Wuthering Waves* (Chinese)

You can browse all available characters here:
**[https://huggingface.co/High-Logic/Genie/tree/main/CharacterModels](
https://huggingface.co/High-Logic/Genie/tree/main/CharacterModels)**

Try it out with the example below:

```python
import genie_tts as genie
import time

# Automatically downloads required files on first run
genie.load_predefined_character('mika')

genie.tts(
    character_name='mika',
    text='どうしようかな……やっぱりやりたいかも……！',
    play=True,  # Play the generated audio directly
)

genie.wait_for_playback_done()  # Ensure audio playback completes
```

### 🎤 TTS Best Practices

A simple TTS inference example:

```python
import genie_tts as genie

# Step 1: Load character voice model
genie.load_character(
    character_name='<CHARACTER_NAME>',  # Replace with your character name
    onnx_model_dir=r"<PATH_TO_CHARACTER_ONNX_MODEL_DIR>",  # Folder containing ONNX model
    language='<LANGUAGE_CODE>',  # Replace with language code, e.g., 'en', 'zh', 'jp', 'kr'
)

# Step 2: Set reference audio (for emotion and intonation cloning)
genie.set_reference_audio(
    character_name='<CHARACTER_NAME>',  # Must match loaded character name
    audio_path=r"<PATH_TO_REFERENCE_AUDIO>",  # Path to reference audio
    audio_text="<REFERENCE_AUDIO_TEXT>",  # Corresponding text
)

# Step 3: Run TTS inference and generate audio
genie.tts(
    character_name='<CHARACTER_NAME>',  # Must match loaded character
    text="<TEXT_TO_SYNTHESIZE>",  # Text to synthesize
    play=True,  # Play audio directly
    save_path="<OUTPUT_AUDIO_PATH>",  # Output audio file path
)

genie.wait_for_playback_done()  # Ensure audio playback completes

print("🎉 Audio generation complete!")
```

---

## 🔧 Model Conversion (Zero-PyTorch · v2 / v2Pro / v2ProPlus & Direct HuggingFace Import)

The built-in converter uses a **pure-Python/NumPy lazy checkpoint reader** — **PyTorch is no longer required** for standard GPT-SoVITS **v2, v2Pro, and v2ProPlus** `.ckpt`/`.pth`/`.safetensors` weights (including FP16 checkpoints under 150 MB, PyTorch Lightning `state_dict` checkpoints, raw training `G_*.pth` checkpoints, and multi-epoch nested `s1/`+`s2/` HuggingFace repos such as `Moear/AzurLane-GPT-SoVITS-v2ProPlus`). Architecture is detected directly from weight tensors, with `SHA256SUMS` and post-conversion integrity checks built in:

### 1. Convert Directly from a HuggingFace Repository (Selective Pair Download)

```python
import genie_tts as genie

# Preview available .ckpt / .pth files and pairings without downloading weights
info = genie.list_hf_checkpoints("https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus")

# Download only the selected pair and convert directly to Genie ONNX
genie.convert_from_huggingface(
    "https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus",
    output_dir=r"./CharacterModels/azurlane_zh",
    ckpt_filter="e14",  # Use "e12" for Japanese
)
```

### 2. Convert Local Files or Nested Directories

```python
import genie_tts as genie

# Option A: Explicit local .ckpt + .pth paths
genie.convert_to_onnx(
    torch_pth_path=r"<YOUR .PTH MODEL FILE>",
    torch_ckpt_path=r"<YOUR .CKPT CHECKPOINT FILE>",
    output_dir=r"<ONNX MODEL OUTPUT DIRECTORY>",
)

# Option B: Recursive directory discovery (supports nested s1/ + s2/ folders)
genie.convert_directory(
    source_dir=r"./AzurLane-GPT-SoVITS-v2ProPlus",
    output_dir=r"./CharacterModels/azurlane_jp",
    ckpt_filter="e12",
)
```

### 3. CLI (`genie-convert` / `python -m genie_tts.Converter`)

```bash
# List checkpoints in a HuggingFace repository
python -m genie_tts.Converter --hf https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus --list

# Convert a specific epoch and verify with ONNX Runtime
python -m genie_tts.Converter \
  --hf https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus \
  --ckpt-filter e14 \
  --output ./CharacterModels/azurlane_zh \
  --verify-ort

# Instantly inspect local checkpoint architecture
python -m genie_tts.Converter --inspect ./model.pth
```

> Also available via FastAPI (`GET /v1/convert/hf`, `POST /v1/convert/inspect`, and `POST /v1/convert` with optional `load_as_voice` hot-loading). PyTorch is only needed as a fallback for legacy pre-1.6 non-ZIP pickle checkpoints.

---

## 🌐 Launch Commercial-Grade FastAPI TTS Service

GENIE ships with a full-featured FastAPI TTS server offering **drop-in OpenAI TTS compatibility**, **multi-format audio encoding** (`mp3`, `wav`, `opus`, `ogg`, `flac`, `pcm`), **HTTP & bidirectional WebSocket streaming**, **reference audio uploads & multi-emotion presets**, **multi-speaker batch/dialogue synthesis**, **async long-text jobs**, a **built-in zero-CDN Web Playground** (`http://127.0.0.1:8000/`), and Swagger UI (`/docs`):

```python
import genie_tts as genie

# Start server (or run `python -m genie_tts.Server`)
genie.start_server(
    host="0.0.0.0",  # Host address
    port=8000,  # Port
    workers=1  # Number of workers
)
```

### API Highlights

| Category | Endpoints | Description |
| :--- | :--- | :--- |
| **OpenAI Compatible** | `POST /v1/audio/speech` · `GET /v1/models` | Drop-in compatible with OpenAI Python/JS SDKs, OpenWebUI, LobeChat, Dify, SillyTavern; supports `mp3`/`wav`/`opus`/`ogg`/`flac`/`pcm`, pitch-preserving WSOLA `speed`, `voice:preset` style shorthand, and `stream=true` |
| **Rich & Streaming TTS** | `POST /v1/tts` · `GET /v1/tts` | Binary or JSON+Base64 output, `soxr` sample rate conversion, inter-sentence `pause_ms`, loudness normalization, and `<audio src="/v1/tts?voice=mika&text=...&format=mp3">` direct playback |
| **Bidirectional WebSocket** | `WS /v1/tts/ws` | Real-time LLM-to-TTS streaming with automatic sentence-boundary flushing and binary audio frame delivery |
| **Batch & Dialogue** | `POST /v1/tts/batch` | Multi-line or multi-voice dialogue synthesis with optional single-track merging and per-segment millisecond timestamps |
| **Async Long-Text Jobs** | `POST /v1/tasks/tts` · `GET /v1/tasks/{id}` · `GET /v1/tasks/{id}/audio` | Non-blocking background synthesis (`202 Accepted`), progress polling, audio download, and cancellation |
| **Voices & References** | `GET/POST/DELETE /v1/voices` · `/v1/voices/{id}/references[/upload]` | Discover/load/unload voices, upload reference audio via Base64 or `multipart/form-data`, and manage named emotion presets |
| **Observability & UI** | `GET /` · `GET /docs` · `GET /v1/status` · `GET /v1/metrics` | Interactive HTML5 playground, Swagger/ReDoc docs, CPU optimization status, and live RTF telemetry |

### OpenAI Python SDK Drop-in Example

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
with client.audio.speech.with_streaming_response.create(
    model="genie-tts",
    voice="mika",  # or "mika:happy" for a named emotion preset
    input="Hello from Genie-TTS!",
    response_format="mp3",
    speed=1.0,
) as response:
    response.stream_to_file("output.mp3")
```

> Set `GENIE_API_KEY` (or comma-separated `GENIE_API_KEYS`) to enable optional authentication (`Authorization: Bearer`, `X-API-Key`, or `?api_key=`). All legacy endpoints (`/load_character`, `/set_reference_audio`, `/tts`, etc.) remain 100% backward compatible; see [API Server Tutorial](./Tutorial/English/API%20Server%20Tutorial.py).


---

## 🐳 Docker Deployment

Genie-TTS provides a multi-stage CPU `Dockerfile` and `docker-compose.yml` supporting both `linux/amd64` and `linux/arm64` (including Chinese, English, Japanese, and Korean TTS).

### Quick Start

```bash
# 1. (Optional) Copy environment template and customize mirrors/settings
cp .env.example .env

# 2. Pull the prebuilt multi-arch image from GitHub Packages and start (recommended)
docker compose pull && docker compose up -d

# Or build locally instead:
# docker compose up -d --build

# 3. Verify server health
curl http://127.0.0.1:8000/health
```

Prebuilt multi-arch images (`linux/amd64`, `linux/arm64`) are published automatically via GitHub Actions to `ghcr.io/fanqiecd/genie-tts:latest`.

> **Mainland China users:** Uncomment `APT_MIRROR`, `PIP_INDEX_URL`, and `HF_ENDPOINT=https://hf-mirror.com` in `.env` before building or running.

### Quick API Test with Predefined Character

```bash
# Load predefined character (e.g. mika / feibi / thirtyseven)
curl -X POST http://127.0.0.1:8000/load_predefined_character \
  -H "Content-Type: application/json" \
  -d '{"character_name": "mika"}'

# Synthesize speech (streams raw 16-bit 32kHz mono PCM; or specify save_path inside /app/Output)
curl -X POST http://127.0.0.1:8000/tts \
  -H "Content-Type: application/json" \
  -d '{"character_name": "mika", "text": "どうしようかな……やっぱりやりたいかも……！", "save_path": "/app/Output/demo.wav"}' \
  --output /dev/null
```

### Volumes & Key Environment Variables

| Mount / Variable | Default | Description |
| :--- | :--- | :--- |
| `./GenieData:/app/GenieData` | Auto-downloaded | Shared base models (`chinese-hubert-base`, `speaker_encoder.onnx`, G2P assets, optional RoBERTa) |
| `./CharacterModels:/app/CharacterModels` | Empty | Custom or predefined ONNX character models |
| `./ReferenceAudios:/app/ReferenceAudios` | Empty | Reference audio files (`.wav`, `.mp3`, `.flac`, `.ogg`, `.aiff`) |
| `./Output:/app/Output` | Empty | Output directory when `save_path` is passed to `/tts` |
| `GENIE_AUTO_DOWNLOAD` | `1` | Auto-download `GenieData` on first startup if empty |
| `GENIE_DOWNLOAD_ROBERTA` | `1` | Download optional Chinese RoBERTa (`0` to skip ~1.2GB download if not using Chinese) |
| `GENIE_PRELOAD_CHARACTERS` | *(empty)* | Comma-separated predefined characters to preload at startup (e.g. `mika,feibi`) |
| `GENIE_T2S_PRECISION` | `int8` | T2S CPU optimization mode: `int8` (fused Transformer + `DynamicQuantizeMatMul`, ~2x faster & ~4x less T2S RAM), `fp32` (lossless fused FP32), or `raw` |
| `GENIE_FOLD_VITS_WEIGHT_NORM` | `1` | Lossless load-time folding of VITS `weight_norm` layers (`1`/`0`) |
| `GENIE_ORT_INTRA_THREADS` / `GENIE_ORT_T2S_STAGE_THREADS` | *(auto)* | Optional ONNX Runtime CPU thread count overrides (auto-tuned to physical cores by default) |
| `HF_ENDPOINT` | `https://huggingface.co` | HuggingFace endpoint (set `https://hf-mirror.com` for China mirror) |

---

## 📝 Roadmap

* [x] **🌐 Language Expansion**

    * [x] Add support for **Chinese** and **English**.

* [x] **🚀 Model Compatibility**

    * [x] Support for `V2ProPlus`.
    * [ ] Support for `V3`, `V4`, and more.

* [x] **📦 Easy Deployment**

    * [x] Provide **Docker deployment** (`Dockerfile` & `docker-compose.yml`).
    * [x] Provide out-of-the-box **Windows bundles**.

---
