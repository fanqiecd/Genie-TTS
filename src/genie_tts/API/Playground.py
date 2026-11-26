"""Self-contained zero-CDN HTML5 interactive TTS playground served at GET / and /playground."""

PLAYGROUND_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Genie-TTS API Playground</title>
<style>
  :root {
    --bg: #0f172a;
    --card: #1e293b;
    --card-border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #6366f1;
    --accent-hover: #818cf8;
    --success: #22c55e;
    --danger: #ef4444;
    --input-bg: #0f172a;
    --code-bg: #020617;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .container { max-width: 1120px; margin: 0 auto; padding: 24px 16px 48px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 24px; padding-bottom: 16px; border-bottom: 1px solid var(--card-border);
  }
  .brand h1 { margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; }
  .brand p { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
  .links { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .badge, .nav-btn {
    display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px;
    border-radius: 999px; font-size: 0.82rem; text-decoration: none;
    border: 1px solid var(--card-border); background: var(--card); color: var(--text);
  }
  .nav-btn:hover { border-color: var(--accent); color: #fff; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .dot.ok { background: var(--success); }
  .grid { display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 12px; padding: 18px; margin-bottom: 18px;
  }
  .card h2 { margin: 0 0 14px; font-size: 1.05rem; display: flex; align-items: center; justify-content: space-between; }
  label { display: block; font-size: 0.82rem; color: var(--muted); margin: 10px 0 4px; }
  input, select, textarea {
    width: 100%; padding: 9px 11px; border-radius: 8px;
    border: 1px solid var(--card-border); background: var(--input-bg); color: var(--text);
    font-size: 0.92rem; font-family: inherit;
  }
  textarea { min-height: 112px; resize: vertical; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .row-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
  @media (max-width: 560px) { .row, .row-3 { grid-template-columns: 1fr; } }
  .checks { display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px; }
  .checks label { display: inline-flex; align-items: center; gap: 6px; margin: 0; color: var(--text); cursor: pointer; }
  .checks input { width: auto; }
  button {
    cursor: pointer; border: none; border-radius: 8px; padding: 10px 16px;
    font-size: 0.92rem; font-weight: 600; transition: background 0.15s;
  }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-primary:hover { background: var(--accent-hover); }
  .btn-primary:disabled { opacity: 0.55; cursor: not-allowed; }
  .btn-secondary { background: #334155; color: var(--text); }
  .btn-secondary:hover { background: #475569; }
  .btn-sm { padding: 6px 11px; font-size: 0.8rem; }
  .actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; align-items: center; }
  audio { width: 100%; margin-top: 12px; }
  .stats {
    display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; font-size: 0.8rem; color: var(--muted);
  }
  .stat-pill { background: var(--input-bg); border: 1px solid var(--card-border); padding: 4px 9px; border-radius: 6px; }
  .status-msg { margin-top: 10px; font-size: 0.85rem; min-height: 1.2em; color: var(--muted); }
  .status-msg.err { color: var(--danger); }
  .status-msg.ok { color: var(--success); }
  pre {
    background: var(--code-bg); border: 1px solid var(--card-border); border-radius: 8px;
    padding: 12px; overflow-x: auto; font-size: 0.8rem; color: #cbd5e1; margin: 8px 0 0;
  }
  .tabs { display: flex; gap: 6px; margin-bottom: 6px; }
  .tab { background: var(--input-bg); color: var(--muted); border: 1px solid var(--card-border); padding: 5px 10px; border-radius: 6px; font-size: 0.78rem; }
  .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .voice-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .voice-chip {
    font-size: 0.78rem; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--card-border); background: var(--input-bg); color: var(--text); cursor: pointer;
  }
  .voice-chip.loaded { border-color: var(--success); }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="brand">
      <h1>Genie-TTS API Playground</h1>
      <p>OpenAI-compatible &amp; Vendor-grade CPU Text-to-Speech Service</p>
    </div>
    <div class="links">
      <span class="badge"><span id="statusDot" class="dot"></span><span id="statusText">Checking...</span></span>
      <a class="nav-btn" href="/docs" target="_blank">Swagger /docs</a>
      <a class="nav-btn" href="/redoc" target="_blank">ReDoc</a>
      <a class="nav-btn" href="/v1/status" target="_blank">System Status</a>
    </div>
  </header>

  <div class="grid">
    <div>
      <div class="card">
        <h2>
          <span>Speech Synthesis</span>
          <button class="btn-secondary btn-sm" onclick="refreshVoices()">Refresh Voices</button>
        </h2>

        <div class="row">
          <div>
            <label for="voiceSelect">Voice</label>
            <select id="voiceSelect" onchange="onVoiceChanged()"></select>
          </div>
          <div>
            <label for="refSelect">Reference Preset (Emotion / Style)</label>
            <select id="refSelect"><option value="">(default)</option></select>
          </div>
        </div>

        <label for="textInput">Text to Synthesize</label>
        <textarea id="textInput" placeholder="Enter Chinese, Japanese, English, or Korean text...">你好！欢迎使用 Genie-TTS 语音合成服务。</textarea>

        <div class="row-3">
          <div>
            <label for="formatSelect">Output Format</label>
            <select id="formatSelect">
              <option value="mp3" selected>MP3 (audio/mpeg)</option>
              <option value="wav">WAV (audio/wav)</option>
              <option value="opus">Opus (audio/ogg)</option>
              <option value="ogg">OGG Vorbis</option>
              <option value="flac">FLAC (Lossless)</option>
              <option value="pcm">PCM (16-bit LE)</option>
            </select>
          </div>
          <div>
            <label for="srSelect">Sample Rate</label>
            <select id="srSelect">
              <option value="">Auto (32kHz / 24kHz Opus)</option>
              <option value="48000">48000 Hz</option>
              <option value="32000">32000 Hz</option>
              <option value="24000">24000 Hz</option>
              <option value="16000">16000 Hz</option>
            </select>
          </div>
          <div>
            <label for="speedRange">Speed: <span id="speedVal">1.00</span>x</label>
            <input id="speedRange" type="range" min="0.5" max="2.0" step="0.05" value="1.0" oninput="document.getElementById('speedVal').textContent=parseFloat(this.value).toFixed(2)">
          </div>
        </div>

        <div class="row">
          <div>
            <label for="pauseInput">Sentence Pause (ms)</label>
            <input id="pauseInput" type="number" min="0" max="2000" step="50" value="0">
          </div>
          <div>
            <label for="apiKeyInput">API Key (Optional)</label>
            <input id="apiKeyInput" type="password" placeholder="Bearer / X-API-Key if server auth is enabled">
          </div>
        </div>

        <div class="checks">
          <label><input id="splitCheck" type="checkbox" checked> Auto split sentences</label>
          <label><input id="streamCheck" type="checkbox"> Stream response</label>
          <label><input id="normCheck" type="checkbox"> Normalize loudness</label>
        </div>

        <div class="actions">
          <button id="synthBtn" class="btn-primary" onclick="synthesize()">Synthesize Speech</button>
          <button class="btn-secondary" onclick="downloadAudio()" id="dlBtn" disabled>Download Audio</button>
          <button class="btn-secondary" onclick="stopTTS()">Stop</button>
        </div>

        <div id="synthMsg" class="status-msg"></div>
        <audio id="player" controls></audio>
        <div id="statsBar" class="stats"></div>
      </div>

      <div class="card">
        <h2>Integration Code Snippets</h2>
        <div class="tabs">
          <button class="tab active" onclick="showTab('openai', this)">OpenAI Python SDK</button>
          <button class="tab" onclick="showTab('curl', this)">cURL (/v1/tts)</button>
          <button class="tab" onclick="showTab('ws', this)">WebSocket Streaming</button>
        </div>
        <pre id="codeBlock"></pre>
      </div>
    </div>

    <div>
      <div class="card">
        <h2>Voice Manager</h2>
        <div style="font-size:0.82rem;color:var(--muted);">Quick-load predefined characters (green border = loaded):</div>
        <div id="voiceChips" class="voice-list"></div>
        <div class="actions" style="margin-top:12px;">
          <button class="btn-secondary btn-sm" onclick="loadPredefined('mika')">Load Mika (JP)</button>
          <button class="btn-secondary btn-sm" onclick="loadPredefined('feibi')">Load Feibi (ZH)</button>
          <button class="btn-secondary btn-sm" onclick="loadPredefined('thirtyseven')">Load 37 (EN)</button>
        </div>
        <div id="voiceMsg" class="status-msg"></div>
      </div>

      <div class="card">
        <h2>Upload Reference Audio (Zero-Shot / Preset)</h2>
        <label for="refVoice">Target Voice ID</label>
        <input id="refVoice" placeholder="e.g. mika">
        <div class="row">
          <div>
            <label for="refId">Preset Name</label>
            <input id="refId" value="custom" placeholder="e.g. happy, angry, default">
          </div>
          <div>
            <label for="refLang">Language (Optional)</label>
            <select id="refLang">
              <option value="">Auto (inherit voice)</option>
              <option value="zh">Chinese</option>
              <option value="jp">Japanese</option>
              <option value="en">English</option>
              <option value="kr">Korean</option>
              <option value="hybrid">Hybrid-Chinese-English</option>
            </select>
          </div>
        </div>
        <label for="refText">Reference Transcript</label>
        <input id="refText" placeholder="Exact text spoken in the reference audio">
        <label for="refFile">Audio File (.wav / .mp3 / .flac / .ogg)</label>
        <input id="refFile" type="file" accept="audio/*">
        <div class="actions">
          <button class="btn-primary btn-sm" onclick="uploadRef()">Upload &amp; Set Preset</button>
        </div>
        <div id="refMsg" class="status-msg"></div>
      </div>
    </div>
  </div>
</div>

<script>
let voicesData = [];
let lastBlobUrl = null;
let lastExt = 'mp3';
let currentTab = 'openai';

function authHeaders(extra = {}) {
  const key = document.getElementById('apiKeyInput').value.trim();
  const h = Object.assign({}, extra);
  if (key) h['Authorization'] = 'Bearer ' + key;
  return h;
}

function setMsg(id, text, cls = '') {
  const el = document.getElementById(id);
  el.textContent = text;
  el.className = 'status-msg ' + cls;
}

async function refreshStatus() {
  try {
    const r = await fetch('/v1/status', { headers: authHeaders() });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();
    document.getElementById('statusDot').className = 'dot ok';
    const prec = (d.cpu_optimization && d.cpu_optimization.t2s_precision) || 'int8';
    document.getElementById('statusText').textContent =
      `Online · ${d.loaded_voices_count} loaded · T2S ${prec.toUpperCase()} · RTF ${d.metrics.average_rtf}`;
  } catch (e) {
    document.getElementById('statusDot').className = 'dot';
    document.getElementById('statusText').textContent = 'Status unavailable';
  }
}

async function refreshVoices() {
  try {
    const r = await fetch('/v1/voices', { headers: authHeaders() });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const data = await r.json();
    voicesData = data.voices || [];
    const sel = document.getElementById('voiceSelect');
    const prev = sel.value;
    sel.innerHTML = '';
    const chips = document.getElementById('voiceChips');
    chips.innerHTML = '';

    voicesData.forEach(v => {
      const opt = document.createElement('option');
      opt.value = v.voice_id;
      opt.textContent = `${v.voice_id} (${v.language || '?'}) ${v.loaded ? '● loaded' : '○ unloaded'}`;
      sel.appendChild(opt);

      const chip = document.createElement('span');
      chip.className = 'voice-chip' + (v.loaded ? ' loaded' : '');
      chip.textContent = `${v.voice_id}${v.loaded ? ' ✓' : ''}`;
      chip.onclick = () => {
        sel.value = v.voice_id;
        document.getElementById('refVoice').value = v.voice_id;
        onVoiceChanged();
      };
      chips.appendChild(chip);
    });

    if (prev && voicesData.some(v => v.voice_id === prev)) {
      sel.value = prev;
    } else {
      const firstLoaded = voicesData.find(v => v.loaded);
      if (firstLoaded) sel.value = firstLoaded.voice_id;
    }
    if (sel.value && !document.getElementById('refVoice').value) {
      document.getElementById('refVoice').value = sel.value;
    }
    onVoiceChanged();
    updateSnippets();
  } catch (e) {
    setMsg('voiceMsg', 'Failed to fetch voices: ' + e.message, 'err');
  }
}

function onVoiceChanged() {
  const vid = document.getElementById('voiceSelect').value;
  const v = voicesData.find(x => x.voice_id === vid);
  const refSel = document.getElementById('refSelect');
  refSel.innerHTML = '<option value="">(default)</option>';
  if (v && Array.isArray(v.references)) {
    v.references.forEach(ref => {
      const o = document.createElement('option');
      o.value = ref.reference_id;
      o.textContent = ref.display_name + (ref.is_default ? ' (default)' : '');
      refSel.appendChild(o);
    });
  }
  updateSnippets();
}

async function loadPredefined(name) {
  setMsg('voiceMsg', `Loading predefined character "${name}" (first run may download weights)...`);
  try {
    const r = await fetch('/v1/voices', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ voice_id: name, predefined: true })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || (d.error && d.error.message) || r.statusText);
    setMsg('voiceMsg', `Loaded "${d.voice.voice_id}" successfully!`, 'ok');
    await refreshVoices();
    await refreshStatus();
  } catch (e) {
    setMsg('voiceMsg', 'Load failed: ' + e.message, 'err');
  }
}

async function uploadRef() {
  const voice = document.getElementById('refVoice').value.trim() || document.getElementById('voiceSelect').value;
  const refId = document.getElementById('refId').value.trim() || 'custom';
  const refText = document.getElementById('refText').value.trim();
  const refLang = document.getElementById('refLang').value;
  const fileInput = document.getElementById('refFile');
  if (!voice || !refText || !fileInput.files.length) {
    setMsg('refMsg', 'Please provide target voice, transcript, and audio file.', 'err');
    return;
  }
  const fd = new FormData();
  fd.append('file', fileInput.files[0]);
  fd.append('audio_text', refText);
  fd.append('reference_id', refId);
  if (refLang) fd.append('language', refLang);
  fd.append('set_as_default', 'true');

  setMsg('refMsg', 'Uploading reference audio...');
  try {
    const r = await fetch(`/v1/voices/${encodeURIComponent(voice)}/references/upload`, {
      method: 'POST',
      headers: authHeaders(),
      body: fd
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || (d.error && d.error.message) || r.statusText);
    setMsg('refMsg', `Preset "${d.reference.reference_id}" registered for "${voice}".`, 'ok');
    await refreshVoices();
  } catch (e) {
    setMsg('refMsg', 'Upload failed: ' + e.message, 'err');
  }
}

async function synthesize() {
  const voice = document.getElementById('voiceSelect').value;
  const refId = document.getElementById('refSelect').value;
  const text = document.getElementById('textInput').value.trim();
  const fmt = document.getElementById('formatSelect').value;
  const srVal = document.getElementById('srSelect').value;
  const speed = parseFloat(document.getElementById('speedRange').value);
  const pauseMs = parseInt(document.getElementById('pauseInput').value || '0', 10);
  const split = document.getElementById('splitCheck').checked;
  const stream = document.getElementById('streamCheck').checked;
  const normalize = document.getElementById('normCheck').checked;

  if (!voice || !text) {
    setMsg('synthMsg', 'Please select a voice and enter text.', 'err');
    return;
  }

  const btn = document.getElementById('synthBtn');
  btn.disabled = true;
  setMsg('synthMsg', 'Synthesizing...');
  const t0 = performance.now();

  const body = {
    voice, text, response_format: fmt, speed, pause_ms: pauseMs,
    split_sentence: split, stream, normalize
  };
  if (refId) body.reference_id = refId;
  if (srVal) body.sample_rate = parseInt(srVal, 10);

  try {
    const r = await fetch('/v1/tts', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(body)
    });
    if (!r.ok) {
      let msg = r.statusText;
      try { const j = await r.json(); msg = j.detail || (j.error && j.error.message) || msg; } catch (_) {}
      throw new Error(msg);
    }
    const blob = await r.blob();
    const clientMs = Math.round(performance.now() - t0);
    if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
    lastBlobUrl = URL.createObjectURL(blob);
    lastExt = fmt;
    document.getElementById('dlBtn').disabled = false;

    const player = document.getElementById('player');
    if (fmt === 'pcm') {
      setMsg('synthMsg', `Synthesized ${blob.size} bytes raw PCM in ${clientMs} ms (download to inspect).`, 'ok');
    } else {
      player.src = lastBlobUrl;
      player.play().catch(() => {});
      setMsg('synthMsg', `Synthesized ${(blob.size / 1024).toFixed(1)} KB (${fmt.toUpperCase()}) in ${clientMs} ms.`, 'ok');
    }

    const pills = [
      ['Client RTT', clientMs + ' ms'],
      ['Server Time', (r.headers.get('X-Synthesis-Time-Ms') || 'stream') + (r.headers.get('X-Synthesis-Time-Ms') ? ' ms' : '')],
      ['Duration', (r.headers.get('X-Audio-Duration-Ms') || '-') + (r.headers.get('X-Audio-Duration-Ms') ? ' ms' : '')],
      ['RTF', r.headers.get('X-RTF') || '-'],
      ['Sample Rate', (r.headers.get('X-Audio-Sample-Rate') || '-') + ' Hz'],
      ['Request ID', r.headers.get('X-Request-Id') || '-']
    ];
    document.getElementById('statsBar').innerHTML = pills
      .map(([k, v]) => `<span class="stat-pill"><b>${k}:</b> ${v}</span>`).join('');
    refreshStatus();
  } catch (e) {
    setMsg('synthMsg', 'Synthesis error: ' + e.message, 'err');
  } finally {
    btn.disabled = false;
  }
}

function downloadAudio() {
  if (!lastBlobUrl) return;
  const a = document.createElement('a');
  a.href = lastBlobUrl;
  a.download = `genie_tts.${lastExt}`;
  a.click();
}

async function stopTTS() {
  await fetch('/stop', { method: 'POST', headers: authHeaders() });
  setMsg('synthMsg', 'Stop signal sent.');
}

function showTab(tab, el) {
  currentTab = tab;
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  if (el) el.classList.add('active');
  updateSnippets();
}

function updateSnippets() {
  const origin = window.location.origin;
  const wsOrigin = origin.replace(/^http/, 'ws');
  const voice = document.getElementById('voiceSelect').value || 'mika';
  const refId = document.getElementById('refSelect').value;
  const voiceSpec = refId ? `${voice}:${refId}` : voice;
  const fmt = document.getElementById('formatSelect').value || 'mp3';
  const text = (document.getElementById('textInput').value || 'Hello from Genie-TTS!').replace(/"/g, '\\"');
  const block = document.getElementById('codeBlock');

  if (currentTab === 'openai') {
    block.textContent = `from openai import OpenAI

client = OpenAI(base_url="${origin}/v1", api_key="not-needed")
with client.audio.speech.with_streaming_response.create(
    model="genie-tts",
    voice="${voiceSpec}",
    input="${text}",
    response_format="${fmt}",
    speed=1.0,
) as response:
    response.stream_to_file("output.${fmt}")`;
  } else if (currentTab === 'curl') {
    block.textContent = `curl -X POST "${origin}/v1/tts" \\
  -H "Content-Type: application/json" \\
  -d '{"voice":"${voiceSpec}","text":"${text}","response_format":"${fmt}","speed":1.0}' \\
  --output output.${fmt}`;
  } else {
    block.textContent = `const ws = new WebSocket("${wsOrigin}/v1/tts/ws?voice=${encodeURIComponent(voiceSpec)}&format=pcm");
ws.binaryType = "arraybuffer";
ws.onopen = () => {
  ws.send(JSON.stringify({ type: "text", text: "${text}" }));
  ws.send(JSON.stringify({ type: "end" }));
};
ws.onmessage = (ev) => {
  if (typeof ev.data === "string") console.log("event:", JSON.parse(ev.data));
  else console.log("audio bytes:", ev.data.byteLength);
};`;
  }
}

refreshStatus();
refreshVoices();
</script>
</body>
</html>
"""
