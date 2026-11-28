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

## 🔧 Model Conversion (Zero-PyTorch · v2 / v2Pro / v2ProPlus / v4 / v5dev / v5turbo & Direct HuggingFace Import)

The built-in converter uses a **pure-Python/NumPy lazy checkpoint reader & programmatic ONNX graph builder** — **PyTorch is not required** for standard GPT-SoVITS **v2, v2Pro, v2ProPlus, v4, v5dev, and v5turbo** `.ckpt`/`.pth`/`.safetensors` weights (including FP16 checkpoints under 150 MB, PyTorch Lightning `state_dict` checkpoints, raw training `G_*.pth` checkpoints, **V4/V5 PEFT LoRA checkpoints with automatic pure-NumPy base-model merging**, **48 kHz HiFi-GAN vocoder conversion**, and multi-epoch nested `s1/`+`s2/` HuggingFace repos such as `Moear/AzurLane-GPT-SoVITS-v2ProPlus`). Architecture is detected directly from weight tensors, with `SHA256SUMS` and post-conversion integrity checks built in:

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

### 2. Convert Local Files or Nested Directories (Including V4 / V5 Full & LoRA)

```python
import genie_tts as genie

# Option A: Explicit local .ckpt + .pth paths (auto-detects v2/v2Pro/v2ProPlus/v4/v5dev/v5turbo)
genie.convert_to_onnx(
    torch_pth_path=r"<YOUR .PTH MODEL FILE>",
    torch_ckpt_path=r"<YOUR .CKPT CHECKPOINT FILE>",
    output_dir=r"<ONNX MODEL OUTPUT DIRECTORY>",
    # Optional for offline V4/V5 LoRA merging or bundling a local 48 kHz vocoder:
    # base_model_path=r"./s2Gv5turbo.pth",
    # vocoder_pth_path=r"./vocoder.pth",
)

# Option B: Recursive directory discovery (supports nested s1/ + s2/ folders)
genie.convert_directory(
    source_dir=r"./AzurLane-GPT-SoVITS-v2ProPlus",
    output_dir=r"./CharacterModels/azurlane_jp",
    ckpt_filter="e12",
)

# Option C: Standalone 48 kHz HiFi-GAN vocoder conversion (optional; auto-downloaded & cached on first V4/V5 load)
genie.convert_vocoder(r"./vocoder.pth", r"./GenieData/Vocoders/v5")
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

# Convert a V4 / V5 (v5turbo / v5dev) LoRA checkpoint with optional offline base weights
python -m genie_tts.Converter \
  --ckpt ./my_v5turbo.ckpt \
  --pth ./my_v5turbo_lora.pth \
  --base-model ./s2Gv5turbo.pth \
  --output ./CharacterModels/my_v5turbo \
  --verify-ort

# Convert a standalone V4/V5 48 kHz HiFi-GAN vocoder.pth
python -m genie_tts.Converter --vocoder-only ./vocoder.pth --output ./GenieData/Vocoders/v5

# Instantly inspect local checkpoint architecture
python -m genie_tts.Converter --inspect ./model.pth
```

> Also available via FastAPI (`GET /v1/convert/hf`, `POST /v1/convert/inspect`, and `POST /v1/convert` with optional `base_model_path`, `vocoder_pth_path`, and `load_as_voice` hot-loading). V4/V5 voices output native **48 kHz** audio automatically (`v5turbo` defaults to 4-step CFM for fast CPU inference; `v4` defaults to 8 steps; `v5dev` defaults to 32 steps with CFG 1.30), with optional per-request `sample_steps` / `cfg_rate` overrides. PyTorch is only needed as a fallback for legacy pre-1.6 non-ZIP pickle checkpoints.

---

## 🌐 Built-in TTS Web Gateway & FastAPI Service

GENIE ships with a **zero-build, zero-CDN built-in TTS Web Gateway** (`http://127.0.0.1:8000/`) alongside its FastAPI TTS server — offering **online speech synthesis**, **auto-discovered model catalog & in-browser model conversion**, **SQLite-persisted API key management** (masked by default, reveal/copy anytime, per-key RPM), **status & request logs with 1-click memory trim**, **drop-in OpenAI TTS compatibility**, **multi-format audio encoding** (`mp3`, `wav`, `opus`, `ogg`, `flac`, `pcm`), **HTTP & bidirectional WebSocket streaming**, and Swagger UI (`/docs`):

```python
import genie_tts as genie

# Start server + Web Gateway (or run `python -m genie_tts.Server`)
genie.start_server(
    host="0.0.0.0",  # Host address
    port=8000,  # Port
    workers=1  # Number of workers
)
```

### API & Web Gateway Highlights

| Category | Endpoints | Description |
| :--- | :--- | :--- |
| **Built-in Web Gateway** | `GET /` · `/gateway/public/*` · `/gateway/admin/*` | Clean 4-tab self-hosted portal (**Synthesize**, **Models**, **API Keys**, **Status & Logs**), dark/light & ZH/EN toggle, SQLite persistence (`GenieData/gateway.db`), optional `GENIE_ADMIN_PASSWORD` protection with IP-rate-limited guest trial |
| **OpenAI Compatible** | `POST /v1/audio/speech` · `GET /v1/models` | Drop-in compatible with OpenAI Python/JS SDKs, OpenWebUI, LobeChat, Dify, SillyTavern; supports `mp3`/`wav`/`opus`/`ogg`/`flac`/`pcm`, pitch-preserving WSOLA `speed`, `voice:preset` style shorthand, and `stream=true` |
| **Rich & Streaming TTS** | `POST /v1/tts` · `GET /v1/tts` | Binary or JSON+Base64 output, `soxr` sample rate conversion, inter-sentence `pause_ms`, loudness normalization, V4/V5 `sample_steps` & `cfg_rate`, and `<audio src="/v1/tts?voice=mika&text=...&format=mp3">` direct playback |
| **Bidirectional WebSocket** | `WS /v1/tts/ws` | Real-time LLM-to-TTS streaming with automatic sentence-boundary flushing and binary audio frame delivery |
| **Batch & Dialogue** | `POST /v1/tts/batch` | Multi-line or multi-voice dialogue synthesis with optional single-track merging and per-segment millisecond timestamps |
| **Async Long-Text Jobs** | `POST /v1/tasks/tts` · `GET /v1/tasks/{id}` · `GET /v1/tasks/{id}/audio` | Non-blocking background synthesis (`202 Accepted`), progress polling, audio download, and cancellation |
| **Voices & References** | `GET/POST/DELETE /v1/voices` · `/v1/voices/{id}/references[/upload]` | Discover/load/unload voices, upload reference audio via Base64 or `multipart/form-data`, and manage named emotion presets |
| **Observability & Ops** | `GET /docs` · `GET /v1/status` · `GET /v1/metrics` · `POST /v1/system/trim` | Swagger/ReDoc docs, CPU/RSS memory telemetry, live RTF stats, and on-demand memory trim |

### OpenAI Python SDK Drop-in Example

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-genie-YOUR_KEY")
with client.audio.speech.with_streaming_response.create(
    model="genie-tts",
    voice="mika",  # or "mika:happy" for a named emotion preset
    input="Hello from Genie-TTS!",
    response_format="mp3",
    speed=1.0,
) as response:
    response.stream_to_file("output.mp3")
```

> Create API keys directly in the Web Gateway's **API Keys** tab or via `GENIE_API_KEY` / `GENIE_API_KEYS` (`Authorization: Bearer`, `X-API-Key`, or `?api_key=`). For public deployments, set `GENIE_ADMIN_PASSWORD` to lock management tabs behind a simple password while keeping the online trial & model catalog accessible to guests (with configurable IP rate limits & character caps). All legacy endpoints (`/load_character`, `/set_reference_audio`, `/tts`, etc.) remain 100% backward compatible.


---

## 🐳 Docker Deployment (Low-Cost 1GB–2GB VPS Ready)

Genie-TTS provides a slim multi-stage CPU `Dockerfile`, standard `docker-compose.yml`, and low-memory `docker-compose.lite.yml` for both `linux/amd64` and `linux/arm64`:

- **`ghcr.io/fanqiecd/genie-tts:latest`**: Full 4-language image (`zh,en,ja,ko`), stripped of `hf_xet`, `sounddevice`, `watchfiles`, `pip`/`wheel`, `onnx/backend/test`, and bytecode.
- **`ghcr.io/fanqiecd/genie-tts:slim`**: Ultra-lightweight Chinese+English image (`GENIE_LANGS=zh,en`), omitting Japanese/Korean MeCab dictionaries (~180MB smaller).

### Quick Start

```bash
# Option A: Full 4-language image (low-memory resident defaults enabled)
cp .env.example .env
docker compose pull && docker compose up -d

# Option B: Ultra-lightweight 1C/1GB - 2C/2GB VPS preset (:slim image, skips RoBERTa)
docker compose -f docker-compose.lite.yml pull && docker compose -f docker-compose.lite.yml up -d

# Or build locally with only the languages you need (e.g. GENIE_LANGS=zh,en)
# GENIE_LANGS=zh,en docker compose up -d --build

# Check service health and live RSS memory
curl http://127.0.0.1:8000/v1/status
```

> **Mainland China users:** Uncomment `APT_MIRROR`, `PIP_INDEX_URL`, and `HF_ENDPOINT=https://hf-mirror.com` in `.env` before building or running.

### Low-Memory Resident Optimizations

Docker defaults to `GENIE_MEMORY_PROFILE=low` and `MALLOC_ARENA_MAX=2` so budget VPS instances can keep Genie-TTS resident 24/7:

1. **Zero-copy ORT external initializers (`add_external_initializers`)**: Eliminates the 250–500MB protobuf serialization RAM spike during model load to prevent OOM kills.
2. **Arena-free low-RAM mode + Linux `malloc_trim(0)`**: Cuts active single-voice RSS by **>50%**, detects container cgroup CPU quotas, and disables ORT busy-wait spinning (`GENIE_ORT_ALLOW_SPINNING=0`).
3. **Transient auxiliary extractors (`GENIE_RELEASE_AUX_MODELS=1`)**: Immediately unloads CN-HuBERT (~400MB) and Speaker Verification (~80MB) after caching reference embeddings; supports `fp16` RoBERTa downloads (half disk size) and dynamic `int8` quantization (~4x lower RAM).
4. **Idle session auto-eviction (`GENIE_IDLE_UNLOAD_SECONDS=300`)**: Drops idle ONNX sessions down to ~80–120MB RSS and transparently reloads registered voices on the next request; manual trim is also exposed via `POST /v1/system/trim`.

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
| `GENIE_MEMORY_PROFILE` | Docker:`low` / Local:`balanced` | Memory policy: `low` (budget VPS), `balanced` (arena shrinkage after run), or `performance` |
| `GENIE_RELEASE_AUX_MODELS` | Docker:`1` | Release CN-HuBERT & SV immediately after reference embedding extraction (~450MB saved) |
| `GENIE_IDLE_UNLOAD_SECONDS` | Docker:`300` | Auto-evict idle ONNX sessions after N seconds (`0` disables; voices reload transparently) |
| `GENIE_TASK_MAX_MEMORY_MB` | `64` (`low`) / `256` | RAM ceiling (MB) for completed async task audio payloads |
| `GENIE_AUTO_DOWNLOAD` | `1` | Auto-download `GenieData` on first startup if empty |
| `GENIE_DOWNLOAD_ROBERTA` / `GENIE_ROBERTA_VARIANT` / `GENIE_ROBERTA_PRECISION` | `1` / `fp16` / `int8` | Optional Chinese RoBERTa download toggle, variant (`fp16` = half disk), and runtime quantization (`int8` = ~4x less RAM) |
| `GENIE_LANGS` *(build arg)* | `all` | Language G2P packs bundled in image (`all` or subset like `zh,en` for `:slim`, ~180MB smaller) |
| `GENIE_ADMIN_PASSWORD` | *(empty = local open)* | Admin unlock password for Web Gateway management tabs (keys, model load/convert, logs); leave empty for local/LAN open access |
| `GENIE_ALLOW_GUEST_PLAYGROUND` / `GENIE_GATEWAY_DB_PATH` | `1` / `GenieData/gateway.db` | Toggle guest online trial when `GENIE_ADMIN_PASSWORD` is set; SQLite path for keys, settings, and request logs |
| `GENIE_T2S_PRECISION` | `int8` | T2S CPU optimization mode: `int8` (fused Transformer + `DynamicQuantizeMatMul`), `fp32` (lossless fused), or `raw` |
| `GENIE_CFM_PRECISION` | `int8` | V4/V5 CFM DiT CPU optimization mode: `int8` (`DynamicQuantizeMatMul` + fused `MultiHeadAttention`) or `fp32` |
| `GENIE_CFM_STEPS` / `GENIE_CFM_CFG_RATE` | *(per model)* | Global override for V4/V5 CFM ODE sampling steps (defaults: `v5turbo=4`, `v4=8`, `v5dev=32`) and CFG rate (`v5dev=1.30`, others `0.0`) |
| `GENIE_FOLD_VITS_WEIGHT_NORM` | `1` | Lossless load-time folding of VITS `weight_norm` layers (`1`/`0`) |
| `GENIE_ORT_INTRA_THREADS` / `GENIE_ORT_T2S_STAGE_THREADS` | *(auto)* | Optional ORT thread count overrides (auto-tuned to physical cores & cgroup CPU limits) |
| `HF_ENDPOINT` | `https://huggingface.co` | HuggingFace endpoint (set `https://hf-mirror.com` for China mirror) |

---

## 📝 Roadmap

* [x] **🌐 Language Expansion**

    * [x] Add support for **Chinese** and **English**.

* [x] **🚀 Model Compatibility**

    * [x] Support for `V2`, `V2Pro`, and `V2ProPlus`.
    * [x] Support for `V4`, `V5dev`, and `V5turbo` (zero-PyTorch conversion, LoRA merging, 48 kHz HiFi-GAN, INT8 CPU DiT).
    * [ ] Support for legacy `V3` (24 kHz BigVGAN) and future versions.

* [x] **📦 Easy Deployment**

    * [x] Provide **Docker deployment** (`Dockerfile` & `docker-compose.yml`).
    * [x] Provide out-of-the-box **Windows bundles**.

---
