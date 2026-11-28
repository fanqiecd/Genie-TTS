/* Lightweight Status Overview, Memory Trim, Gateway Settings & Request Logs View */

import { apiJson, esc, formatDurationMs, formatNumber, formatTime } from "/webui/api.js";
import { refreshAuthAndModels, showToast } from "/webui/app.js";
import { ICONS } from "/webui/icons.js";
import { t } from "/webui/i18n.js";

let rootEl = null;

export function mountOps(container) {
  rootEl = container;
  container.innerHTML = `
    <div class="card">
      <div class="card-header">
        <div class="card-title-row">
          <span class="card-title-icon">${ICONS.activity}</span>
          <h2 class="card-title">${esc(t("ops.title"))}</h2>
        </div>
        <div class="btn-row">
          <label class="switch-label"><input id="opsEvictChars" class="switch-input" type="checkbox"><span>${esc(t("ops.trimEvictChars"))}</span></label>
          <button class="btn btn-sm btn-outline" type="button" id="opsTrimBtn">${ICONS.zap}<span>${esc(t("ops.trimBtn"))}</span></button>
          <button class="btn btn-sm btn-outline" type="button" id="opsRefreshBtn">${ICONS.refresh}<span>${esc(t("common.refresh"))}</span></button>
        </div>
      </div>

      <div id="opsMetrics" class="metric-grid"></div>
    </div>

    <div class="card card-compact">
      <div class="card-header" style="margin-bottom:12px;">
        <div class="card-title-row">
          <span class="card-title-icon">${ICONS.sliders}</span>
          <h3 class="card-title">${esc(t("ops.settingsTitle"))}</h3>
        </div>
      </div>
      <form id="opsSettingsForm">
        <div class="switch-row" style="margin-bottom:14px;">
          <label class="switch-label"><input id="setAllowGuest" class="switch-input" type="checkbox"><span>${esc(t("ops.allowGuest"))}</span></label>
        </div>
        <div class="form-grid-3">
          <div class="field">
            <label for="setGuestRpm">${esc(t("ops.guestRpm"))}</label>
            <input id="setGuestRpm" type="number" min="1" max="600" value="12">
          </div>
          <div class="field">
            <label for="setGuestChars">${esc(t("ops.guestMaxChars"))}</label>
            <input id="setGuestChars" type="number" min="10" max="5000" value="200">
          </div>
          <div class="field">
            <label for="setLogMax">${esc(t("ops.logMaxRows"))}</label>
            <input id="setLogMax" type="number" min="50" max="50000" value="1000">
          </div>
        </div>
        <div class="btn-row" style="margin-top:12px;">
          <button class="btn btn-primary btn-sm" type="submit" id="opsSaveSetBtn">${esc(t("ops.saveSettings"))}</button>
        </div>
      </form>
    </div>

    <div class="card">
      <div class="card-header">
        <div class="card-title-row">
          <span class="card-title-icon">${ICONS.history}</span>
          <h3 class="card-title">${esc(t("ops.logsTitle"))}</h3>
        </div>
        <button class="btn btn-xs btn-danger" type="button" id="opsClearLogsBtn">${ICONS.trash}<span>${esc(t("ops.clearLogs"))}</span></button>
      </div>

      <div class="toolbar">
        <div class="toolbar-filters">
          <select id="logSourceFilter">
            <option value="">${esc(t("ops.sourceAll"))}</option>
            <option value="api">API</option>
            <option value="guest">Guest</option>
            <option value="admin">Admin</option>
          </select>
          <select id="logStatusFilter">
            <option value="">${esc(t("ops.statusAll"))}</option>
            <option value="2xx">${esc(t("ops.statusOk"))}</option>
            <option value="error">${esc(t("ops.statusErr"))}</option>
          </select>
          <div class="search-box">
            <span class="search-box-icon">${ICONS.search}</span>
            <input id="logVoiceFilter" class="search-input" type="search" placeholder="${esc(t("ops.voiceFilter"))}">
          </div>
        </div>
        <span id="logTotalTag" class="tag tag-mono">0</span>
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>${esc(t("ops.colTime"))}</th>
              <th>${esc(t("ops.colSource"))}</th>
              <th>${esc(t("ops.colEndpoint"))}</th>
              <th>${esc(t("ops.colVoice"))}</th>
              <th>${esc(t("ops.colChars"))}</th>
              <th>${esc(t("ops.colDur"))}</th>
              <th>${esc(t("ops.colStatus"))}</th>
            </tr>
          </thead>
          <tbody id="opsLogsBody"></tbody>
        </table>
      </div>
    </div>
  `;

  rootEl.querySelector("#opsRefreshBtn").addEventListener("click", refreshOps);
  rootEl.querySelector("#opsTrimBtn").addEventListener("click", handleTrimMemory);
  rootEl.querySelector("#opsSettingsForm").addEventListener("submit", handleSaveSettings);
  rootEl.querySelector("#opsClearLogsBtn").addEventListener("click", handleClearLogs);
  for (const id of ["logSourceFilter", "logStatusFilter", "logVoiceFilter"]) {
    rootEl.querySelector(`#${id}`).addEventListener("change", loadLogs);
  }
}

export async function refreshOps() {
  if (!rootEl) return;
  try {
    const ov = await apiJson("/gateway/admin/overview");
    renderOverview(ov);
    await loadLogs();
  } catch (err) {
    showToast(err.message, "err");
  }
}

function renderOverview(ov) {
  const sys = ov.system || {};
  const mem = sys.memory || {};
  const cpu = sys.cpu_optimization || {};
  const met = sys.metrics || {};
  const use = ov.usage || {};
  const set = ov.settings || {};

  const rss = mem.rss_mb != null ? `${mem.rss_mb} MB` : "—";
  const peak = mem.peak_rss_mb != null ? `Peak ${mem.peak_rss_mb} MB` : mem.profile || "";

  rootEl.querySelector("#opsMetrics").innerHTML = `
    <div class="metric-box">
      <div class="metric-head"><span>${esc(t("ops.memLabel"))}</span>${ICONS.zap}</div>
      <div class="metric-value">${esc(rss)}</div>
      <div class="metric-sub">${esc(peak)} · ${esc(mem.profile || "balanced")}</div>
    </div>
    <div class="metric-box">
      <div class="metric-head"><span>${esc(t("ops.cpuLabel"))}</span>${ICONS.cpu}</div>
      <div class="metric-value">${esc(cpu.physical_cores || "?")}C</div>
      <div class="metric-sub">T2S:${esc(cpu.t2s_precision || "-")} · CFM:${esc(cpu.cfm_precision || "-")}</div>
    </div>
    <div class="metric-box">
      <div class="metric-head"><span>${esc(t("ops.rtfLabel"))}</span>${ICONS.activity}</div>
      <div class="metric-value">${esc(met.average_rtf ?? 0)}</div>
      <div class="metric-sub">${esc(formatDurationMs(met.total_audio_duration_ms || 0))} audio</div>
    </div>
    <div class="metric-box">
      <div class="metric-head"><span>${esc(t("ops.todayLabel"))}</span>${ICONS.waveform}</div>
      <div class="metric-value">${formatNumber(use.today_requests)}</div>
      <div class="metric-sub">${formatNumber(use.today_chars)} chars · ${formatNumber(use.today_errors)} err</div>
    </div>
    <div class="metric-box">
      <div class="metric-head"><span>${esc(t("ops.keysLabel"))}</span>${ICONS.key}</div>
      <div class="metric-value">${formatNumber(use.active_keys)} / ${formatNumber(mem.resident_voices_count || 0)}</div>
      <div class="metric-sub">Loaded voices: ${formatNumber(sys.loaded_voices_count || 0)}</div>
    </div>
  `;

  rootEl.querySelector("#setAllowGuest").checked = Boolean(set.allow_guest_playground);
  rootEl.querySelector("#setGuestRpm").value = set.guest_rpm_limit ?? 12;
  rootEl.querySelector("#setGuestChars").value = set.guest_max_chars ?? 200;
  rootEl.querySelector("#setLogMax").value = set.log_max_rows ?? 1000;
}

async function handleTrimMemory() {
  const btn = rootEl.querySelector("#opsTrimBtn");
  const evictChars = rootEl.querySelector("#opsEvictChars").checked;
  btn.disabled = true;
  try {
    const res = await apiJson("/gateway/admin/system/trim", {
      method: "POST",
      body: JSON.stringify({
        evict_characters: evictChars,
        evict_shared: true,
        clear_reference_cache: false,
        clear_completed_tasks: true,
      }),
    });
    const freed = res.freed_mb != null ? ` (-${res.freed_mb} MB)` : "";
    showToast(`Memory trimmed -> ${res.rss_after_mb ?? "?"} MB${freed}`, "ok");
    await refreshOps();
  } catch (err) {
    showToast(err.message, "err");
  } finally {
    btn.disabled = false;
  }
}

async function handleSaveSettings(e) {
  e.preventDefault();
  const btn = rootEl.querySelector("#opsSaveSetBtn");
  btn.disabled = true;
  try {
    await apiJson("/gateway/admin/settings", {
      method: "PATCH",
      body: JSON.stringify({
        allow_guest_playground: rootEl.querySelector("#setAllowGuest").checked,
        guest_rpm_limit: parseInt(rootEl.querySelector("#setGuestRpm").value, 10) || 12,
        guest_max_chars: parseInt(rootEl.querySelector("#setGuestChars").value, 10) || 200,
        log_max_rows: parseInt(rootEl.querySelector("#setLogMax").value, 10) || 1000,
      }),
    });
    await refreshAuthAndModels();
    showToast("Settings saved", "ok");
  } catch (err) {
    showToast(err.message, "err");
  } finally {
    btn.disabled = false;
  }
}

async function loadLogs() {
  const params = new URLSearchParams({ limit: "80" });
  const src = rootEl.querySelector("#logSourceFilter").value;
  const st = rootEl.querySelector("#logStatusFilter").value;
  const v = rootEl.querySelector("#logVoiceFilter").value.trim();
  if (src) params.set("source", src);
  if (st) params.set("status_group", st);
  if (v) params.set("voice_id", v);

  try {
    const res = await apiJson(`/gateway/admin/logs?${params.toString()}`);
    rootEl.querySelector("#logTotalTag").textContent = String(res.total || 0);
    const rows = res.logs || [];
    const tbody = rootEl.querySelector("#opsLogsBody");
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-state">${esc(t("common.empty"))}</td></tr>`;
      return;
    }
    tbody.innerHTML = rows
      .map((r) => {
        const ok = r.status_code >= 200 && r.status_code < 300;
        const stCls = ok ? "tag-ok" : r.status_code === 429 ? "tag-warn" : "tag-err";
        const actor = r.key_name ? `${r.key_name}` : r.client_ip || "-";
        const fmtStr = r.response_format ? `${r.response_format}${r.sample_rate ? `/${Math.round(r.sample_rate / 1000)}k` : ""}` : "-";
        return `
          <tr>
            <td class="mono" style="color:var(--text-muted);">${esc(formatTime(r.created_at))}</td>
            <td><span class="tag">${esc(r.source)}</span> <span class="mono">${esc(actor)}</span></td>
            <td class="mono">${esc(r.endpoint)}</td>
            <td class="mono">${esc(r.voice_id || "-")} · ${esc(fmtStr)}</td>
            <td class="mono">${formatNumber(r.char_count)}</td>
            <td class="mono">${esc(formatDurationMs(r.audio_ms))} / ${formatNumber(r.latency_ms)}ms</td>
            <td><span class="tag tag-mono ${stCls}" title="${esc(r.error_message || "")}">${esc(r.status_code)}</span></td>
          </tr>`;
      })
      .join("");
  } catch (err) {
    showToast(err.message, "err");
  }
}

async function handleClearLogs() {
  try {
    await apiJson("/gateway/admin/logs", { method: "DELETE" });
    showToast("Logs cleared");
    await refreshOps();
  } catch (err) {
    showToast(err.message, "err");
  }
}
