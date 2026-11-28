/* Available Models Catalog, Local Discovery, Reference Manager & Model Converter View */

import { apiJson, esc, isV4V5Model } from "/webui/api.js";
import { closeModal, getState, openDynamicModal, refreshAuthAndModels, showToast, switchTab } from "/webui/app.js";
import { ICONS } from "/webui/icons.js";
import { t } from "/webui/i18n.js";

let rootEl = null;
let previewAudio = null;

function archShortCode(modelType) {
  const m = String(modelType || "v2").toLowerCase();
  if (m.startsWith("v5")) return "V5";
  if (m === "v4") return "V4";
  if (m === "v2proplus" || m === "v2pro") return "2P";
  return "V2";
}

export function mountModels(container) {
  rootEl = container;
  container.innerHTML = `
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title-row">
            <span class="card-title-icon">${ICONS.boxes}</span>
            <h2 class="card-title">${esc(t("models.title"))}</h2>
          </div>
          <p class="card-subtitle">${esc(t("models.subtitle"))}</p>
        </div>
        <div class="btn-row">
          <button class="btn btn-sm btn-outline" type="button" id="mdRefreshBtn">${ICONS.refresh}<span>${esc(t("common.refresh"))}</span></button>
          <button class="btn btn-sm btn-primary" type="button" id="mdConvertBtn" hidden>${ICONS.plus}<span>${esc(t("models.convertBtn").replace(/^\+\s*/, ""))}</span></button>
        </div>
      </div>

      <div class="toolbar">
        <div class="toolbar-filters">
          <div class="search-box">
            <span class="search-box-icon">${ICONS.search}</span>
            <input id="mdSearch" class="search-input" type="search" placeholder="${esc(t("models.search"))}">
          </div>
          <select id="mdStatusFilter">
            <option value="all">${esc(t("models.filterAll"))}</option>
            <option value="loaded">${esc(t("models.filterReady"))}</option>
            <option value="local">${esc(t("models.filterLocal"))}</option>
            <option value="predefined">${esc(t("models.filterPredef"))}</option>
          </select>
          <select id="mdArchFilter">
            <option value="all">${esc(t("models.archAll"))}</option>
            <option value="v5">V5 (v5turbo / v5dev)</option>
            <option value="v4">V4</option>
            <option value="v2pro">V2Pro / V2ProPlus</option>
            <option value="v2">V2</option>
          </select>
        </div>
        <span id="mdCountTag" class="tag tag-mono">0</span>
      </div>

      <div id="mdGrid" class="model-grid"></div>
    </div>
  `;

  rootEl.querySelector("#mdRefreshBtn").addEventListener("click", refreshModels);
  rootEl.querySelector("#mdConvertBtn").addEventListener("click", openConvertModal);
  for (const id of ["mdSearch", "mdStatusFilter", "mdArchFilter"]) {
    rootEl.querySelector(`#${id}`).addEventListener("input", renderModelGrid);
    rootEl.querySelector(`#${id}`).addEventListener("change", renderModelGrid);
  }
}

export async function refreshModels() {
  await refreshAuthAndModels();
  if (!rootEl) return;
  const { auth } = getState();
  rootEl.querySelector("#mdConvertBtn").hidden = !auth.is_admin;
  renderModelGrid();
}

function renderModelGrid() {
  if (!rootEl) return;
  const { models, auth } = getState();
  const q = rootEl.querySelector("#mdSearch").value.trim().toLowerCase();
  const statusF = rootEl.querySelector("#mdStatusFilter").value;
  const archF = rootEl.querySelector("#mdArchFilter").value;

  const filtered = models.filter((m) => {
    if (q) {
      const hay = [m.voice_id, m.language || "", m.model_type || "", ...(m.aliases || [])].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    if (statusF === "loaded" && !m.loaded) return false;
    if (statusF === "local" && !m.local_available) return false;
    if (statusF === "predefined" && !m.predefined) return false;

    const mt = String(m.model_type || "v2").toLowerCase();
    if (archF === "v5" && !mt.startsWith("v5")) return false;
    if (archF === "v4" && mt !== "v4") return false;
    if (archF === "v2pro" && mt !== "v2pro" && mt !== "v2proplus") return false;
    if (archF === "v2" && mt !== "v2") return false;
    return true;
  });

  rootEl.querySelector("#mdCountTag").textContent = `${filtered.length} / ${models.length}`;
  const grid = rootEl.querySelector("#mdGrid");
  if (!filtered.length) {
    grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1;">${esc(t("common.empty"))}</div>`;
    return;
  }

  grid.innerHTML = filtered
    .map((m) => {
      const v4v5 = isV4V5Model(m.model_type);
      const statusBadge = m.ready
        ? `<span class="tag tag-ok">${esc(t("models.statusReady"))}</span>`
        : m.loaded
          ? `<span class="tag tag-warn">${esc(t("models.statusNeedRef"))}</span>`
          : m.local_available
            ? `<span class="tag">${esc(t("models.statusLocal"))}</span>`
            : `<span class="tag">${esc(t("models.statusPredef"))}</span>`;

      const srLabel = `${Math.round((m.sample_rate || 32000) / 1000)} kHz`;
      const refs = m.references || [];
      const refHtml = refs.length
        ? `<div class="ref-chips">${refs
            .slice(0, 6)
            .map(
              (r) =>
                `<button class="ref-chip" type="button" data-play-ref="${esc(r.audio_url)}" title="${esc(t("studio.previewRef"))}">${ICONS.playSm}<span>${esc(r.display_name || r.reference_id)}</span></button>`
            )
            .join("")}</div>`
        : "";

      const adminActions = auth.is_admin
        ? m.loaded
          ? `<button class="btn btn-xs btn-outline" type="button" data-refs-voice="${esc(m.voice_id)}">${ICONS.audioLines}<span>${esc(t("models.refsBtn"))}</span></button>
             <button class="btn btn-xs btn-danger" type="button" data-unload-voice="${esc(m.voice_id)}">${esc(t("common.unload"))}</button>`
          : `<button class="btn btn-xs btn-primary" type="button" data-load-voice="${esc(m.voice_id)}">${esc(t("common.load"))}</button>`
        : "";

      return `
        <article class="model-card">
          <div class="model-card-head">
            <div class="model-id-group">
              <div class="model-avatar ${v4v5 ? "v4v5" : ""}">${esc(archShortCode(m.model_type))}</div>
              <div style="min-width:0;">
                <div class="model-name">${esc(m.voice_id)}</div>
                ${m.aliases && m.aliases.length ? `<div class="model-aliases">${esc(m.aliases.slice(0, 4).join(" · "))}</div>` : ""}
              </div>
            </div>
            ${statusBadge}
          </div>

          <div class="tag-row">
            <span class="tag tag-mono ${v4v5 ? "tag-accent" : ""}">${esc(m.model_type || "v2")}</span>
            <span class="tag tag-mono">${esc(srLabel)}</span>
            ${m.language ? `<span class="tag">${esc(m.language)}</span>` : ""}
            ${m.disk_size_mb ? `<span class="tag tag-mono">${esc(m.disk_size_mb)} MB</span>` : ""}
            ${m.resident ? `<span class="tag tag-ok">${esc(t("models.resident"))}</span>` : ""}
          </div>

          ${refHtml}

          <div class="model-card-foot">
            <button class="btn btn-xs btn-outline" type="button" data-use-voice="${esc(m.voice_id)}" ${m.ready ? "" : "disabled"}>
              <span>${esc(t("models.useVoice"))}</span>${ICONS.arrowRight}
            </button>
            <div class="btn-row">${adminActions}</div>
          </div>
        </article>`;
    })
    .join("");

  bindCardActions(grid);
}

function bindCardActions(grid) {
  grid.onclick = async (e) => {
    const playBtn = e.target.closest("[data-play-ref]");
    if (playBtn) {
      if (previewAudio) {
        previewAudio.pause();
        previewAudio = null;
      }
      previewAudio = new Audio(playBtn.dataset.playRef);
      previewAudio.play().catch((err) => showToast(err.message, "err"));
      return;
    }

    const useBtn = e.target.closest("[data-use-voice]");
    if (useBtn) {
      switchTab("studio", { voiceId: useBtn.dataset.useVoice });
      return;
    }

    const loadBtn = e.target.closest("[data-load-voice]");
    if (loadBtn) {
      const vk = loadBtn.dataset.loadVoice;
      const m = getState().models.find((x) => x.voice_id === vk);
      if (!m) return;
      if (m.predefined && !m.local_available) {
        loadBtn.disabled = true;
        loadBtn.textContent = t("common.loading");
        try {
          await apiJson("/gateway/admin/models/load", {
            method: "POST",
            body: JSON.stringify({ voice_id: vk, predefined: true }),
          });
          showToast(`${vk} loaded`, "ok");
          await refreshModels();
        } catch (err) {
          showToast(err.message, "err");
          loadBtn.disabled = false;
          loadBtn.textContent = t("common.load");
        }
      } else {
        openLocalLoadModal(m);
      }
      return;
    }

    const unloadBtn = e.target.closest("[data-unload-voice]");
    if (unloadBtn) {
      const vk = unloadBtn.dataset.unloadVoice;
      unloadBtn.disabled = true;
      try {
        await apiJson(`/gateway/admin/models/${encodeURIComponent(vk)}`, { method: "DELETE" });
        showToast(`${vk} unloaded`);
        await refreshModels();
      } catch (err) {
        showToast(err.message, "err");
        unloadBtn.disabled = false;
      }
      return;
    }

    const refsBtn = e.target.closest("[data-refs-voice]");
    if (refsBtn) {
      const m = getState().models.find((x) => x.voice_id === refsBtn.dataset.refsVoice);
      if (m) openReferenceModal(m);
    }
  };
}

function openLocalLoadModal(model) {
  const body = openDynamicModal(
    t("models.loadModalTitle"),
    `
      <form id="loadLocalForm">
        <div class="field">
          <label>${esc(t("models.voiceIdLabel"))}</label>
          <input id="llVoiceId" type="text" value="${esc(model.voice_id)}" required>
        </div>
        <div class="field">
          <label>${esc(t("models.langLabel"))}</label>
          <select id="llLang">
            <option value="zh">Chinese (zh)</option>
            <option value="jp">Japanese (jp)</option>
            <option value="en">English (en)</option>
            <option value="kr">Korean (kr)</option>
            <option value="hybrid">Hybrid-Chinese-English (hybrid)</option>
          </select>
        </div>
        <div id="llErr" class="inline-error" hidden></div>
        <div class="modal-footer">
          <button class="btn btn-ghost" type="button" data-close-modal="dynamicModal">${esc(t("common.cancel"))}</button>
          <button class="btn btn-primary" type="submit" id="llSubmit">${esc(t("common.load"))}</button>
        </div>
      </form>
    `
  );
  if (model.language) {
    const map = { Chinese: "zh", Japanese: "jp", English: "en", Korean: "kr", "Hybrid-Chinese-English": "hybrid" };
    body.querySelector("#llLang").value = map[model.language] || "zh";
  }
  body.querySelector("#loadLocalForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = body.querySelector("#llSubmit");
    const errEl = body.querySelector("#llErr");
    errEl.hidden = true;
    btn.disabled = true;
    btn.textContent = t("common.loading");
    try {
      await apiJson("/gateway/admin/models/load", {
        method: "POST",
        body: JSON.stringify({
          voice_id: body.querySelector("#llVoiceId").value.trim(),
          dir_name: model.dir_name || undefined,
          onnx_model_dir: model.model_dir || undefined,
          language: body.querySelector("#llLang").value,
        }),
      });
      closeModal("dynamicModal");
      showToast("Model loaded", "ok");
      await refreshModels();
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
      btn.disabled = false;
      btn.textContent = t("common.load");
    }
  });
}

function openReferenceModal(model) {
  const refs = model.references || [];
  const existingRows = refs.length
    ? refs
        .map(
          (r) => `
          <tr>
            <td class="mono">${esc(r.reference_id)}${r.is_default ? ' <span class="tag tag-ok">default</span>' : ""}</td>
            <td>${esc(r.language || "")}</td>
            <td>
              <div class="btn-row">
                <button class="btn btn-icon btn-outline" type="button" data-ref-play="${esc(r.audio_url)}" title="${esc(t("studio.play"))}">${ICONS.playSm}</button>
                <button class="btn btn-icon btn-danger" type="button" data-ref-del="${esc(r.reference_id)}" title="${esc(t("common.delete"))}">${ICONS.trash}</button>
              </div>
            </td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="3" class="empty-state">${esc(t("common.empty"))}</td></tr>`;

  const body = openDynamicModal(
    `${t("models.refModalTitle")} · ${model.voice_id}`,
    `
      <div class="table-wrap" style="margin-bottom:14px;">
        <table class="data-table">
          <thead><tr><th>${esc(t("models.existingRefs"))}</th><th>${esc(t("models.langLabel"))}</th><th></th></tr></thead>
          <tbody>${existingRows}</tbody>
        </table>
      </div>
      <div class="divider"></div>
      <form id="refUploadForm">
        <div class="form-grid">
          <div class="field">
            <label>${esc(t("models.refId"))}</label>
            <input id="ruId" type="text" value="default" required>
          </div>
          <div class="field">
            <label>${esc(t("models.langLabel"))}</label>
            <select id="ruLang">
              <option value="">Auto</option>
              <option value="zh">Chinese (zh)</option>
              <option value="jp">Japanese (jp)</option>
              <option value="en">English (en)</option>
              <option value="kr">Korean (kr)</option>
              <option value="hybrid">Hybrid (hybrid)</option>
            </select>
          </div>
        </div>
        <div class="field">
          <label>${esc(t("models.refText"))}</label>
          <input id="ruText" type="text" required placeholder="...">
        </div>
        <div class="field">
          <label>${esc(t("models.refFile"))}</label>
          <input id="ruFile" type="file" accept="audio/*" required>
        </div>
        <div id="ruErr" class="inline-error" hidden></div>
        <div class="modal-footer">
          <button class="btn btn-ghost" type="button" data-close-modal="dynamicModal">${esc(t("common.cancel"))}</button>
          <button class="btn btn-primary" type="submit" id="ruSubmit">${esc(t("models.uploadRef"))}</button>
        </div>
      </form>
    `
  );

  body.addEventListener("click", async (e) => {
    const play = e.target.closest("[data-ref-play]");
    if (play) {
      if (previewAudio) previewAudio.pause();
      previewAudio = new Audio(play.dataset.refPlay);
      previewAudio.play().catch((err) => showToast(err.message, "err"));
      return;
    }
    const del = e.target.closest("[data-ref-del]");
    if (del) {
      try {
        await apiJson(
          `/gateway/admin/models/${encodeURIComponent(model.voice_id)}/references/${encodeURIComponent(del.dataset.refDel)}`,
          { method: "DELETE" }
        );
        await refreshModels();
        const refreshed = getState().models.find((x) => x.voice_id === model.voice_id);
        if (refreshed) openReferenceModal(refreshed);
        else closeModal("dynamicModal");
      } catch (err) {
        showToast(err.message, "err");
      }
    }
  });

  body.querySelector("#refUploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = body.querySelector("#ruFile").files[0];
    if (!file) return;
    const btn = body.querySelector("#ruSubmit");
    const errEl = body.querySelector("#ruErr");
    errEl.hidden = true;
    btn.disabled = true;
    btn.textContent = t("common.loading");

    const fd = new FormData();
    fd.append("file", file);
    fd.append("audio_text", body.querySelector("#ruText").value.trim());
    fd.append("reference_id", body.querySelector("#ruId").value.trim() || "default");
    const lang = body.querySelector("#ruLang").value;
    if (lang) fd.append("language", lang);
    fd.append("set_as_default", "true");

    try {
      await apiJson(`/gateway/admin/models/${encodeURIComponent(model.voice_id)}/references/upload`, {
        method: "POST",
        body: fd,
      });
      closeModal("dynamicModal");
      showToast("Reference preset saved", "ok");
      await refreshModels();
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
      btn.disabled = false;
      btn.textContent = t("models.uploadRef");
    }
  });
}

function openConvertModal() {
  let sourceMode = "hf";
  const body = openDynamicModal(
    t("models.convertModalTitle"),
    `
      <div class="seg-tabs" id="cvModeTabs">
        <button class="seg-tab active" type="button" data-src="hf">${esc(t("models.sourceHf"))}</button>
        <button class="seg-tab" type="button" data-src="local">${esc(t("models.sourceLocal"))}</button>
      </div>
      <form id="cvForm">
        <div id="cvHfBox">
          <div class="field">
            <label>${esc(t("models.hfRepo"))}</label>
            <div class="btn-row">
              <input id="cvHfRepo" type="text" style="flex:1;" placeholder="https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus">
              <button class="btn btn-sm btn-outline" type="button" id="cvInspectHf">${esc(t("models.inspectHf"))}</button>
            </div>
          </div>
          <pre id="cvHfPreview" class="code-block" style="margin-bottom:12px;border-radius:8px;background:var(--code-bg);" hidden></pre>
          <div class="form-grid">
            <div class="field">
              <label>${esc(t("models.ckptFilter"))}</label>
              <input id="cvCkptFilter" type="text" placeholder="e.g. e14">
            </div>
            <div class="field">
              <label>${esc(t("models.pthFilter"))}</label>
              <input id="cvPthFilter" type="text" placeholder="e.g. e8">
            </div>
          </div>
        </div>

        <div id="cvLocalBox" hidden>
          <div class="field">
            <label>${esc(t("models.ckptPath"))}</label>
            <input id="cvCkptPath" type="text" placeholder="./weights/model.ckpt">
          </div>
          <div class="field">
            <label>${esc(t("models.pthPath"))}</label>
            <input id="cvPthPath" type="text" placeholder="./weights/model.pth">
          </div>
        </div>

        <div class="form-grid">
          <div class="field">
            <label>${esc(t("models.outputDir"))}</label>
            <input id="cvOutDir" type="text" required placeholder="./CharacterModels/my_voice">
          </div>
          <div class="field">
            <label>${esc(t("models.modelType"))}</label>
            <select id="cvModelType">
              <option value="auto">auto</option>
              <option value="v5turbo">v5turbo (48kHz)</option>
              <option value="v5dev">v5dev (48kHz)</option>
              <option value="v4">v4 (48kHz)</option>
              <option value="v2ProPlus">v2ProPlus (32kHz)</option>
              <option value="v2Pro">v2Pro (32kHz)</option>
              <option value="v2">v2 (32kHz)</option>
            </select>
          </div>
        </div>

        <div class="form-grid">
          <div class="field">
            <label>${esc(t("models.baseModel"))}</label>
            <input id="cvBasePath" type="text" placeholder="Optional for V4/V5 LoRA">
          </div>
          <div class="field">
            <label>${esc(t("models.vocoderPath"))}</label>
            <input id="cvVocoderPath" type="text" placeholder="Optional vocoder.pth">
          </div>
        </div>

        <div class="switch-row" style="margin:12px 0;">
          <label class="switch-label"><input id="cvHotLoad" class="switch-input" type="checkbox" checked><span>${esc(t("models.hotLoad"))}</span></label>
        </div>
        <div id="cvHotLoadRow" class="form-grid">
          <div class="field">
            <label>${esc(t("models.voiceIdLabel"))}</label>
            <input id="cvVoiceId" type="text" placeholder="my_voice">
          </div>
          <div class="field">
            <label>${esc(t("models.langLabel"))}</label>
            <select id="cvLang">
              <option value="zh">Chinese (zh)</option>
              <option value="jp">Japanese (jp)</option>
              <option value="en">English (en)</option>
              <option value="kr">Korean (kr)</option>
              <option value="hybrid">Hybrid (hybrid)</option>
            </select>
          </div>
        </div>

        <div id="cvErr" class="inline-error" hidden></div>
        <div class="modal-footer">
          <button class="btn btn-ghost" type="button" data-close-modal="dynamicModal">${esc(t("common.cancel"))}</button>
          <button class="btn btn-primary" type="submit" id="cvSubmit">${esc(t("models.startConvert"))}</button>
        </div>
      </form>
    `,
    { wide: true }
  );

  body.querySelector("#cvModeTabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-src]");
    if (!btn) return;
    sourceMode = btn.dataset.src;
    for (const b of body.querySelectorAll("#cvModeTabs .seg-tab")) {
      b.classList.toggle("active", b.dataset.src === sourceMode);
    }
    body.querySelector("#cvHfBox").hidden = sourceMode !== "hf";
    body.querySelector("#cvLocalBox").hidden = sourceMode !== "local";
  });

  body.querySelector("#cvHotLoad").addEventListener("change", (e) => {
    body.querySelector("#cvHotLoadRow").hidden = !e.target.checked;
  });

  body.querySelector("#cvInspectHf").addEventListener("click", async () => {
    const repo = body.querySelector("#cvHfRepo").value.trim();
    if (!repo) return;
    const pre = body.querySelector("#cvHfPreview");
    pre.hidden = false;
    pre.textContent = t("common.loading");
    try {
      const info = await apiJson(`/gateway/admin/convert/hf?repo=${encodeURIComponent(repo)}`);
      const lines = [
        `Repo: ${info.repo_id}`,
        `CKPT (${(info.ckpt_files || []).length}): ${(info.ckpt_files || []).slice(0, 8).join(", ")}`,
        `PTH (${(info.pth_files || []).length}): ${(info.pth_files || []).slice(0, 8).join(", ")}`,
      ];
      pre.textContent = lines.join("\n");
    } catch (err) {
      pre.textContent = err.message;
    }
  });

  body.querySelector("#cvForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = body.querySelector("#cvSubmit");
    const errEl = body.querySelector("#cvErr");
    errEl.hidden = true;
    btn.disabled = true;
    btn.textContent = t("common.loading");

    const payload = {
      output_dir: body.querySelector("#cvOutDir").value.trim(),
      model_type: body.querySelector("#cvModelType").value,
      verify: true,
    };
    if (sourceMode === "hf") {
      payload.hf_repo = body.querySelector("#cvHfRepo").value.trim();
      const cf = body.querySelector("#cvCkptFilter").value.trim();
      const pf = body.querySelector("#cvPthFilter").value.trim();
      if (cf) payload.ckpt_filter = cf;
      if (pf) payload.pth_filter = pf;
    } else {
      payload.ckpt_path = body.querySelector("#cvCkptPath").value.trim();
      payload.pth_path = body.querySelector("#cvPthPath").value.trim();
    }
    const base = body.querySelector("#cvBasePath").value.trim();
    const voc = body.querySelector("#cvVocoderPath").value.trim();
    if (base) payload.base_model_path = base;
    if (voc) payload.vocoder_pth_path = voc;
    if (body.querySelector("#cvHotLoad").checked) {
      const vid = body.querySelector("#cvVoiceId").value.trim();
      if (vid) {
        payload.load_as_voice = vid;
        payload.language = body.querySelector("#cvLang").value;
      }
    }

    try {
      const res = await apiJson("/gateway/admin/convert", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      closeModal("dynamicModal");
      showToast(`Converted (${res.model_type}, ${res.sample_rate} Hz)`, "ok");
      await refreshModels();
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
      btn.disabled = false;
      btn.textContent = t("models.startConvert");
    }
  });
}
