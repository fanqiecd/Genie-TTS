/* Online Speech Synthesis Studio View — Clean Composer & Audio Deck */

import { copyText, esc, formatDurationMs, isV4V5Model } from "/webui/api.js";
import { getState, showToast, switchTab } from "/webui/app.js";
import { ICONS } from "/webui/icons.js";
import { t } from "/webui/i18n.js";

let rootEl = null;
let lastBlobUrl = null;
let lastExt = "mp3";
let currentAbort = null;
let codeTab = "openai";
const historyItems = [];
let previewAudio = null;

const SAMPLES = {
  zh: "你好！欢迎使用 Genie-TTS 轻量级语音合成网关，支持 V2 与 V4/V5 高清音色。",
  jp: "こんにちは！Genie-TTS の音声合成デモへようこそ。",
  en: "Hello! Welcome to Genie-TTS, a lightweight CPU text-to-speech gateway.",
};

export function mountStudio(container) {
  rootEl = container;
  const savedKey = sessionStorage.getItem("genie_custom_api_key") || "";

  container.innerHTML = `
    <div class="studio-grid">
      <div>
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title-row">
                <span class="card-title-icon">${ICONS.audioLines}</span>
                <h2 class="card-title">${esc(t("studio.title"))}</h2>
              </div>
              <p class="card-subtitle">${esc(t("studio.subtitle"))}</p>
            </div>
            <button class="btn btn-sm btn-outline" type="button" id="stGoModels">
              <span>${esc(t("studio.goModels"))}</span>${ICONS.arrowRight}
            </button>
          </div>

          <div id="stGuestNotice" class="inline-ok" hidden></div>
          <div id="stNoVoiceWarn" class="inline-error" hidden></div>

          <div class="form-grid">
            <div class="field">
              <label for="stVoice">
                <span>${esc(t("studio.voice"))}</span>
                <span id="stVoiceMeta" class="tag tag-mono" hidden></span>
              </label>
              <select id="stVoice"></select>
            </div>
            <div class="field">
              <label for="stPreset">
                <span>${esc(t("studio.preset"))}</span>
                <button class="btn-link" type="button" id="stPreviewRefBtn" hidden>${ICONS.playSm}<span>${esc(t("studio.previewRef"))}</span></button>
              </label>
              <select id="stPreset"><option value="">${esc(t("studio.defaultPreset"))}</option></select>
            </div>
          </div>

          <div class="field">
            <label for="stText">${esc(t("studio.text"))}</label>
            <div class="composer-frame">
              <textarea id="stText" placeholder="${esc(t("studio.textPlaceholder"))}">${esc(SAMPLES.zh)}</textarea>
              <div class="composer-bar">
                <div class="composer-chips">
                  <button class="chip-btn" type="button" data-sample="zh">中文示例</button>
                  <button class="chip-btn" type="button" data-sample="jp">日本語</button>
                  <button class="chip-btn" type="button" data-sample="en">English</button>
                </div>
                <span id="stCharCount" class="char-counter">0</span>
              </div>
            </div>
          </div>

          <div class="form-grid-3">
            <div class="field">
              <label for="stFormat">${esc(t("studio.format"))}</label>
              <select id="stFormat">
                <option value="mp3" selected>MP3</option>
                <option value="wav">WAV</option>
                <option value="opus">Opus</option>
                <option value="ogg">OGG</option>
                <option value="flac">FLAC</option>
                <option value="pcm">PCM (16-bit)</option>
              </select>
            </div>
            <div class="field">
              <label for="stSr">${esc(t("studio.sampleRate"))}</label>
              <select id="stSr">
                <option value="">${esc(t("studio.srAuto"))}</option>
                <option value="48000">48 kHz</option>
                <option value="32000">32 kHz</option>
                <option value="24000">24 kHz</option>
                <option value="16000">16 kHz</option>
              </select>
            </div>
            <div class="field">
              <label for="stPause">${esc(t("studio.pause"))}</label>
              <input id="stPause" type="number" min="0" max="2000" step="50" value="0">
            </div>
          </div>

          <div class="controls-strip">
            <div class="slider-group">
              <div class="slider-head">
                <span>${esc(t("studio.speed"))}</span>
                <span id="stSpeedVal" class="mono">1.00x</span>
              </div>
              <input id="stSpeed" class="range-slider" type="range" min="0.5" max="2.0" step="0.05" value="1.0">
            </div>
            <div class="switch-row">
              <label class="switch-label"><input id="stSplit" class="switch-input" type="checkbox" checked><span>${esc(t("studio.split"))}</span></label>
              <label class="switch-label"><input id="stStream" class="switch-input" type="checkbox"><span>${esc(t("studio.stream"))}</span></label>
              <label class="switch-label"><input id="stNorm" class="switch-input" type="checkbox"><span>${esc(t("studio.normalize"))}</span></label>
            </div>
          </div>

          <div id="stCfmBox" class="cfm-panel" hidden>
            <div class="cfm-panel-head">
              <span class="card-title-row">${ICONS.sliders}<span>${esc(t("studio.cfmTitle"))}</span></span>
              <span id="stCfmHint" class="tag tag-mono tag-accent"></span>
            </div>
            <div class="form-grid">
              <div class="field">
                <label for="stSteps">${esc(t("studio.sampleSteps"))}</label>
                <input id="stSteps" type="number" min="1" max="64" placeholder="Auto">
              </div>
              <div class="field">
                <label for="stCfg">${esc(t("studio.cfgRate"))}</label>
                <input id="stCfg" type="number" min="0" max="5" step="0.05" placeholder="Auto">
              </div>
            </div>
          </div>

          <details class="collapse" ${savedKey ? "open" : ""}>
            <summary>${ICONS.key}<span>${esc(t("studio.customKeySummary"))}</span></summary>
            <div class="field" style="margin:0;">
              <input id="stCustomKey" type="password" value="${esc(savedKey)}" placeholder="${esc(t("studio.customKeyPlaceholder"))}">
            </div>
          </details>

          <div class="btn-row" style="margin-top:16px;">
            <button class="btn btn-primary" type="button" id="stSynthBtn">${ICONS.play}<span>${esc(t("studio.synthesize"))}</span></button>
            <button class="btn btn-outline" type="button" id="stStopBtn" disabled>${ICONS.stop}<span>${esc(t("studio.stop"))}</span></button>
            <button class="btn btn-outline" type="button" id="stDownloadBtn" disabled>${ICONS.download}<span>${esc(t("studio.download"))}</span></button>
          </div>

          <div id="stError" class="inline-error" hidden></div>

          <div class="player-deck">
            <div class="player-deck-body">
              <audio id="stAudio" controls></audio>
            </div>
            <div class="player-deck-foot">
              <div id="stMetaStrip" class="meta-strip">
                <span class="muted-text" style="margin:0;font-size:12px;">Ready</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div>
        <div class="card card-compact">
          <div class="card-header" style="margin-bottom:12px;">
            <div class="card-title-row">
              <span class="card-title-icon">${ICONS.history}</span>
              <h3 class="card-title">${esc(t("studio.history"))}</h3>
            </div>
            <button class="btn btn-xs btn-ghost" type="button" id="stClearHistory">${esc(t("studio.clearHistory"))}</button>
          </div>
          <div id="stHistoryList" class="history-list"></div>
        </div>

        <div class="card card-compact">
          <div class="card-header" style="margin-bottom:12px;">
            <div class="card-title-row">
              <span class="card-title-icon">${ICONS.code}</span>
              <h3 class="card-title">${esc(t("studio.codeTitle"))}</h3>
            </div>
          </div>
          <div class="code-window">
            <div class="code-window-bar">
              <div class="code-tabs" id="stCodeTabs">
                <button class="code-tab active" data-code="openai">Python</button>
                <button class="code-tab" data-code="curl">cURL</button>
                <button class="code-tab" data-code="js">JS</button>
                <button class="code-tab" data-code="ws">WebSocket</button>
              </div>
              <button class="code-copy-btn" type="button" id="stCopyCode">${ICONS.copy}<span>${esc(t("common.copy"))}</span></button>
            </div>
            <pre id="stCodeBlock" class="code-block"></pre>
          </div>
        </div>
      </div>
    </div>
  `;

  bindStudioEvents();
  renderHistory();
}

function bindStudioEvents() {
  const $ = (id) => rootEl.querySelector(`#${id}`);

  $("stGoModels").addEventListener("click", () => switchTab("models"));

  rootEl.addEventListener("click", (e) => {
    const sampleBtn = e.target.closest("[data-sample]");
    if (sampleBtn) {
      $("stText").value = SAMPLES[sampleBtn.dataset.sample] || "";
      updateCharCount();
      renderCodeSnippet();
    }
  });

  $("stVoice").addEventListener("change", () => {
    syncPresetAndCfmUI();
    renderCodeSnippet();
  });
  $("stPreset").addEventListener("change", () => {
    updatePreviewRefButton();
    renderCodeSnippet();
  });
  $("stPreviewRefBtn").addEventListener("click", () => {
    const url = $("stPreviewRefBtn").dataset.audioUrl;
    if (!url) return;
    if (previewAudio) {
      previewAudio.pause();
      previewAudio = null;
    }
    previewAudio = new Audio(url);
    previewAudio.play().catch((err) => showToast(err.message, "err"));
  });

  for (const id of ["stText", "stFormat", "stSr", "stPause", "stSteps", "stCfg", "stSplit", "stStream", "stNorm"]) {
    $(id).addEventListener("input", () => {
      if (id === "stText") updateCharCount();
      renderCodeSnippet();
    });
    $(id).addEventListener("change", renderCodeSnippet);
  }

  $("stSpeed").addEventListener("input", () => {
    $("stSpeedVal").textContent = `${parseFloat($("stSpeed").value).toFixed(2)}x`;
    renderCodeSnippet();
  });

  $("stCustomKey").addEventListener("input", () => {
    sessionStorage.setItem("genie_custom_api_key", $("stCustomKey").value.trim());
    updateGuestNotice();
    renderCodeSnippet();
  });

  $("stSynthBtn").addEventListener("click", runSynthesize);
  $("stStopBtn").addEventListener("click", stopSynthesize);
  $("stDownloadBtn").addEventListener("click", () => {
    if (!lastBlobUrl) return;
    const a = document.createElement("a");
    a.href = lastBlobUrl;
    a.download = `genie_tts.${lastExt}`;
    a.click();
  });

  $("stClearHistory").addEventListener("click", () => {
    for (const item of historyItems) URL.revokeObjectURL(item.url);
    historyItems.length = 0;
    renderHistory();
  });

  $("stCodeTabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-code]");
    if (!btn) return;
    codeTab = btn.dataset.code;
    for (const b of rootEl.querySelectorAll("#stCodeTabs .code-tab")) {
      b.classList.toggle("active", b.dataset.code === codeTab);
    }
    renderCodeSnippet();
  });

  $("stCopyCode").addEventListener("click", async () => {
    await copyText($("stCodeBlock").textContent || "");
    const btn = $("stCopyCode");
    btn.innerHTML = `${ICONS.check}<span>${esc(t("common.copied"))}</span>`;
    setTimeout(() => {
      btn.innerHTML = `${ICONS.copy}<span>${esc(t("common.copy"))}</span>`;
    }, 1500);
  });
}

export function refreshStudio(preferredVoiceId = null) {
  if (!rootEl) return;
  const { models } = getState();
  const sel = rootEl.querySelector("#stVoice");
  const prev = preferredVoiceId || getState().selectedVoiceForStudio || sel.value;
  getState().selectedVoiceForStudio = null;

  const readyModels = models.filter((m) => m.loaded);
  const warnEl = rootEl.querySelector("#stNoVoiceWarn");
  if (!readyModels.length) {
    sel.innerHTML = `<option value="">--</option>`;
    warnEl.textContent = t("studio.noReadyVoices");
    warnEl.hidden = false;
  } else {
    warnEl.hidden = true;
    sel.innerHTML = readyModels
      .map((m) => {
        const srK = Math.round((m.sample_rate || 32000) / 1000);
        const readyMark = m.ready ? "" : " (!ref)";
        return `<option value="${esc(m.voice_id)}">${esc(m.voice_id)} (${esc(m.model_type)} · ${srK}kHz)${readyMark}</option>`;
      })
      .join("");
    if (prev && readyModels.some((m) => m.voice_id === prev)) {
      sel.value = prev;
    }
  }

  syncPresetAndCfmUI();
  updateGuestNotice();
  updateCharCount();
  renderCodeSnippet();
}

function getSelectedModel() {
  const vk = rootEl?.querySelector("#stVoice")?.value || "";
  return getState().models.find((m) => m.voice_id === vk) || null;
}

function syncPresetAndCfmUI() {
  const m = getSelectedModel();
  const metaEl = rootEl.querySelector("#stVoiceMeta");
  const presetSel = rootEl.querySelector("#stPreset");
  const cfmBox = rootEl.querySelector("#stCfmBox");

  if (!m) {
    metaEl.hidden = true;
    presetSel.innerHTML = `<option value="">${esc(t("studio.defaultPreset"))}</option>`;
    cfmBox.hidden = true;
    updatePreviewRefButton();
    return;
  }

  const v4v5 = isV4V5Model(m.model_type);
  metaEl.hidden = false;
  metaEl.className = `tag tag-mono ${v4v5 ? "tag-accent" : ""}`.trim();
  metaEl.textContent = `${m.model_type} · ${Math.round((m.sample_rate || 32000) / 1000)}kHz`;

  const refs = m.references || [];
  const opts = [`<option value="">${esc(t("studio.defaultPreset"))}${m.default_reference ? ` (${esc(m.default_reference)})` : ""}</option>`];
  for (const r of refs) {
    opts.push(`<option value="${esc(r.reference_id)}" data-audio-url="${esc(r.audio_url || "")}">${esc(r.display_name || r.reference_id)}</option>`);
  }
  presetSel.innerHTML = opts.join("");
  updatePreviewRefButton();

  if (v4v5) {
    cfmBox.hidden = false;
    const mt = String(m.model_type).toLowerCase();
    const defSteps = mt === "v5turbo" ? "4" : mt === "v4" ? "8" : "32";
    const defCfg = mt === "v5dev" ? "1.30" : "0.0";
    rootEl.querySelector("#stSteps").placeholder = `Default ${defSteps}`;
    rootEl.querySelector("#stCfg").placeholder = `Default ${defCfg}`;
    rootEl.querySelector("#stCfmHint").textContent = `${m.model_type} · steps=${defSteps} · cfg=${defCfg}`;
  } else {
    cfmBox.hidden = true;
  }
}

function updatePreviewRefButton() {
  const m = getSelectedModel();
  const presetSel = rootEl.querySelector("#stPreset");
  const btn = rootEl.querySelector("#stPreviewRefBtn");
  if (!m || !(m.references && m.references.length)) {
    btn.hidden = true;
    return;
  }
  const chosenId = presetSel.value || m.default_reference || m.references[0].reference_id;
  const found = m.references.find((r) => r.reference_id === chosenId) || m.references[0];
  if (found && found.audio_url) {
    btn.dataset.audioUrl = found.audio_url;
    btn.hidden = false;
  } else {
    btn.hidden = true;
  }
}

function isGuestMode() {
  const { auth } = getState();
  const customKey = rootEl?.querySelector("#stCustomKey")?.value.trim();
  return auth.admin_protected && !auth.is_admin && !customKey;
}

function updateGuestNotice() {
  const notice = rootEl.querySelector("#stGuestNotice");
  const { auth } = getState();
  if (!isGuestMode()) {
    notice.hidden = true;
    return;
  }
  notice.hidden = false;
  if (!auth.allow_guest_playground) {
    notice.className = "inline-error";
    notice.textContent = t("studio.guestDisabled");
  } else {
    notice.className = "inline-ok";
    notice.textContent = t("studio.guestHint", { max: auth.guest_max_chars, rpm: auth.guest_rpm_limit });
  }
}

function updateCharCount() {
  const txt = rootEl.querySelector("#stText").value.trim();
  const cntEl = rootEl.querySelector("#stCharCount");
  if (isGuestMode() && getState().auth.allow_guest_playground) {
    const max = getState().auth.guest_max_chars;
    cntEl.textContent = `${txt.length} / ${max}`;
    cntEl.style.color = txt.length > max ? "var(--err)" : "";
  } else {
    cntEl.textContent = `${txt.length} chars`;
    cntEl.style.color = "";
  }
}

function buildPayload() {
  const $ = (id) => rootEl.querySelector(`#${id}`);
  const m = getSelectedModel();
  const payload = {
    voice: $("stVoice").value,
    text: $("stText").value.trim(),
    response_format: $("stFormat").value,
    speed: parseFloat($("stSpeed").value) || 1.0,
    pause_ms: parseInt($("stPause").value, 10) || 0,
    split_sentence: $("stSplit").checked,
    stream: $("stStream").checked,
    normalize: $("stNorm").checked,
  };
  const sr = $("stSr").value;
  if (sr) payload.sample_rate = parseInt(sr, 10);
  const preset = $("stPreset").value;
  if (preset) payload.reference_id = preset;
  if (m && isV4V5Model(m.model_type)) {
    const st = $("stSteps").value.trim();
    const cfg = $("stCfg").value.trim();
    if (st) payload.sample_steps = parseInt(st, 10);
    if (cfg) payload.cfg_rate = parseFloat(cfg);
  }
  return payload;
}

async function runSynthesize() {
  const $ = (id) => rootEl.querySelector(`#${id}`);
  const errEl = $("stError");
  errEl.hidden = true;
  const payload = buildPayload();
  if (!payload.voice) {
    errEl.textContent = t("studio.noReadyVoices");
    errEl.hidden = false;
    return;
  }
  if (!payload.text) return;

  const btn = $("stSynthBtn");
  const stopBtn = $("stStopBtn");
  btn.disabled = true;
  btn.innerHTML = `<span>${esc(t("studio.synthesizing"))}</span>`;
  stopBtn.disabled = false;
  currentAbort = new AbortController();

  const headers = { "Content-Type": "application/json" };
  const customKey = $("stCustomKey").value.trim();
  if (customKey) headers["Authorization"] = `Bearer ${customKey}`;

  const t0 = performance.now();
  try {
    const resp = await fetch("/gateway/public/tts", {
      method: "POST",
      credentials: "same-origin",
      headers,
      body: JSON.stringify(payload),
      signal: currentAbort.signal,
    });
    if (!resp.ok) {
      const errText = await resp.text();
      let msg = `HTTP ${resp.status}`;
      try {
        const j = JSON.parse(errText);
        msg = j.error?.message || j.detail || msg;
      } catch {
        if (errText) msg = errText;
      }
      throw new Error(msg);
    }

    const blob = await resp.blob();
    const elapsed = Math.round(performance.now() - t0);
    const fmt = resp.headers.get("X-Audio-Format") || payload.response_format;
    const sr = resp.headers.get("X-Audio-Sample-Rate") || "";
    const durMs = parseInt(resp.headers.get("X-Audio-Duration-Ms") || "0", 10);
    const synthMs = resp.headers.get("X-Synthesis-Time-Ms") || String(elapsed);
    const rtf = resp.headers.get("X-RTF") || "";

    lastExt = fmt;
    const url = URL.createObjectURL(blob);
    lastBlobUrl = url;

    const player = $("stAudio");
    player.src = url;
    player.play().catch(() => {});
    $("stDownloadBtn").disabled = false;

    const pills = [
      `${fmt.toUpperCase()}`,
      sr ? `${Math.round(Number(sr) / 1000)} kHz` : null,
      durMs ? formatDurationMs(durMs) : null,
      `${synthMs} ms`,
      rtf ? `RTF ${rtf}` : null,
    ].filter(Boolean);
    $("stMetaStrip").innerHTML = pills.map((p) => `<span class="tag tag-mono">${esc(p)}</span>`).join("");

    historyItems.unshift({
      url,
      voice: payload.voice,
      text: payload.text,
      fmt,
      sr,
      durMs,
      time: new Date().toLocaleTimeString(),
    });
    if (historyItems.length > 15) {
      const dropped = historyItems.pop();
      if (dropped && dropped.url !== lastBlobUrl) URL.revokeObjectURL(dropped.url);
    }
    renderHistory();
  } catch (err) {
    if (err.name !== "AbortError") {
      errEl.textContent = err.message;
      errEl.hidden = false;
    }
  } finally {
    btn.disabled = false;
    btn.innerHTML = `${ICONS.play}<span>${esc(t("studio.synthesize"))}</span>`;
    stopBtn.disabled = true;
    currentAbort = null;
  }
}

function stopSynthesize() {
  if (currentAbort) currentAbort.abort();
  const player = rootEl?.querySelector("#stAudio");
  if (player) {
    player.pause();
    player.currentTime = 0;
  }
}

function renderHistory() {
  const list = rootEl?.querySelector("#stHistoryList");
  if (!list) return;
  if (!historyItems.length) {
    list.innerHTML = `<div class="empty-state">${esc(t("studio.noHistory"))}</div>`;
    return;
  }
  list.innerHTML = historyItems
    .map(
      (it, idx) => `
      <div class="history-item">
        <button class="history-play" type="button" data-hist-play="${idx}" title="${esc(t("studio.play"))}">${ICONS.playSm}</button>
        <div class="history-body">
          <div class="history-text" title="${esc(it.text)}">${esc(it.text)}</div>
          <div class="history-meta">${esc(it.voice)} · ${esc(it.fmt.toUpperCase())}${it.sr ? ` · ${Math.round(Number(it.sr) / 1000)}k` : ""} · ${esc(it.time)}</div>
        </div>
        <a class="btn btn-icon btn-ghost" href="${it.url}" download="genie_${idx + 1}.${esc(it.fmt)}" title="${esc(t("studio.download"))}">${ICONS.download}</a>
      </div>`
    )
    .join("");

  for (const btn of list.querySelectorAll("[data-hist-play]")) {
    btn.addEventListener("click", () => {
      const it = historyItems[Number(btn.dataset.histPlay)];
      if (!it) return;
      const player = rootEl.querySelector("#stAudio");
      player.src = it.url;
      player.play().catch(() => {});
    });
  }
}

function renderCodeSnippet() {
  const pre = rootEl?.querySelector("#stCodeBlock");
  if (!pre) return;
  const origin = window.location.origin;
  const p = buildPayload();
  const voice = p.voice || "mika";
  const voiceWithPreset = p.reference_id ? `${voice}:${p.reference_id}` : voice;
  const text = (p.text || "你好！").replaceAll('"', '\\"');
  const key = rootEl.querySelector("#stCustomKey").value.trim() || "sk-genie-YOUR_KEY";

  const extra = {};
  if (p.sample_rate) extra.sample_rate = p.sample_rate;
  if (p.pause_ms) extra.pause_ms = p.pause_ms;
  if (p.sample_steps) extra.sample_steps = p.sample_steps;
  if (p.cfg_rate !== undefined) extra.cfg_rate = p.cfg_rate;

  if (codeTab === "openai") {
    const extraLine = Object.keys(extra).length ? `,\n    extra_body=${JSON.stringify(extra)}` : "";
    pre.textContent = `from openai import OpenAI

client = OpenAI(base_url="${origin}/v1", api_key="${key}")
with client.audio.speech.with_streaming_response.create(
    model="genie-tts",
    voice="${voiceWithPreset}",
    input="${text}",
    response_format="${p.response_format}",
    speed=${p.speed}${extraLine},
) as resp:
    resp.stream_to_file("output.${p.response_format}")`;
  } else if (codeTab === "curl") {
    const body = { voice: voiceWithPreset, text: p.text || "你好！", response_format: p.response_format, speed: p.speed, ...extra };
    pre.textContent = `curl -X POST "${origin}/v1/tts" \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify(body)}' \\
  --output output.${p.response_format}`;
  } else if (codeTab === "js") {
    const body = { voice: voiceWithPreset, text: p.text || "你好！", response_format: p.response_format, speed: p.speed, ...extra };
    pre.textContent = `const resp = await fetch("${origin}/v1/tts", {
  method: "POST",
  headers: {
    "Authorization": "Bearer ${key}",
    "Content-Type": "application/json",
  },
  body: JSON.stringify(${JSON.stringify(body, null, 2)}),
});
const blob = await resp.blob();
new Audio(URL.createObjectURL(blob)).play();`;
  } else {
    const wsUrl = origin.replace(/^http/, "ws");
    pre.textContent = `const ws = new WebSocket("${wsUrl}/v1/tts/ws?voice=${encodeURIComponent(voice)}&format=pcm&api_key=${encodeURIComponent(key)}");
ws.onopen = () => {
  ws.send(JSON.stringify({ type: "text", text: "${text}", end: true }));
};
ws.onmessage = (ev) => {
  if (ev.data instanceof Blob) console.log("PCM chunk:", ev.data.size);
};`;
  }
}
