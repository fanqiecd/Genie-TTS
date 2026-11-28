/* Self-Hosted API Key Management View (Masked by default, reveal & copy anytime) */

import { apiJson, copyText, esc, formatNumber, formatTime } from "/webui/api.js";
import { closeModal, openDynamicModal, refreshAuthAndModels, showToast } from "/webui/app.js";
import { ICONS } from "/webui/icons.js";
import { t } from "/webui/i18n.js";

let rootEl = null;
const revealedIds = new Set();
let cachedKeys = [];

export function mountKeys(container) {
  rootEl = container;
  container.innerHTML = `
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title-row">
            <span class="card-title-icon">${ICONS.key}</span>
            <h2 class="card-title">${esc(t("keys.title"))}</h2>
          </div>
          <p class="card-subtitle">${esc(t("keys.subtitle"))}</p>
        </div>
        <button class="btn btn-sm btn-outline" type="button" id="kyRefreshBtn">${ICONS.refresh}<span>${esc(t("common.refresh"))}</span></button>
      </div>

      <div id="kyAuthNote" class="inline-ok"></div>

      <form id="kyCreateForm" class="create-bar">
        <input id="kyNameInput" type="text" maxlength="80" required style="flex:1;min-width:210px;" placeholder="${esc(t("keys.namePlaceholder"))}">
        <input id="kyRpmInput" type="number" min="0" max="6000" value="0" style="width:165px;" placeholder="${esc(t("keys.rpmPlaceholder"))}" title="${esc(t("keys.rpmPlaceholder"))}">
        <button class="btn btn-primary" type="submit" id="kyCreateBtn">${ICONS.plus}<span>${esc(t("keys.create"))}</span></button>
      </form>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>${esc(t("keys.colName"))}</th>
              <th>${esc(t("keys.colKey"))}</th>
              <th>${esc(t("keys.colRpm"))}</th>
              <th>${esc(t("keys.colUsage"))}</th>
              <th>${esc(t("keys.colLastUsed"))}</th>
              <th>${esc(t("keys.colStatus"))}</th>
              <th>${esc(t("keys.colActions"))}</th>
            </tr>
          </thead>
          <tbody id="kyTableBody"></tbody>
        </table>
      </div>
    </div>

    <div class="card card-compact" id="kyEnvCard" hidden>
      <div class="card-header" style="margin-bottom:12px;">
        <h3 class="card-title">${esc(t("keys.envTitle"))}</h3>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>${esc(t("keys.colName"))}</th><th>${esc(t("keys.colKey"))}</th><th>${esc(t("keys.colStatus"))}</th></tr>
          </thead>
          <tbody id="kyEnvBody"></tbody>
        </table>
      </div>
    </div>
  `;

  rootEl.querySelector("#kyRefreshBtn").addEventListener("click", refreshKeys);
  rootEl.querySelector("#kyCreateForm").addEventListener("submit", handleCreateKey);
  rootEl.querySelector("#kyTableBody").addEventListener("click", handleTableClick);
  rootEl.querySelector("#kyTableBody").addEventListener("change", handleTableChange);
}

export async function refreshKeys() {
  if (!rootEl) return;
  try {
    const res = await apiJson("/gateway/admin/keys");
    cachedKeys = res.keys || [];
    const envKeys = res.env_keys || [];

    const note = rootEl.querySelector("#kyAuthNote");
    if (res.auth_enabled) {
      note.className = "inline-ok";
      note.textContent = t("keys.authActive");
    } else {
      note.className = "inline-error";
      note.style.marginBottom = "12px";
      note.textContent = t("keys.authOpen");
    }

    renderKeyRows();

    const envCard = rootEl.querySelector("#kyEnvCard");
    if (envKeys.length) {
      envCard.hidden = false;
      rootEl.querySelector("#kyEnvBody").innerHTML = envKeys
        .map(
          (ek) => `
          <tr>
            <td>${esc(ek.name)}</td>
            <td><span class="key-code">${esc(ek.key_prefix)}</span></td>
            <td><span class="tag tag-ok">ENV</span></td>
          </tr>`
        )
        .join("");
    } else {
      envCard.hidden = true;
    }
  } catch (err) {
    showToast(err.message, "err");
  }
}

function renderKeyRows() {
  const tbody = rootEl?.querySelector("#kyTableBody");
  if (!tbody) return;
  if (!cachedKeys.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-state">${esc(t("common.empty"))}</td></tr>`;
    return;
  }
  tbody.innerHTML = cachedKeys
    .map((k) => {
      const shown = revealedIds.has(k.id);
      const displayVal = shown ? k.key_value : k.key_prefix;
      const rpmLabel = k.rpm_limit > 0 ? `${k.rpm_limit}/m` : t("common.unlimited");
      return `
        <tr>
          <td><strong>${esc(k.name)}</strong></td>
          <td>
            <div class="key-cell">
              <span class="key-code">${esc(displayVal)}</span>
              <button class="btn btn-icon btn-ghost" type="button" data-toggle-reveal="${esc(k.id)}" title="${esc(shown ? t("keys.hide") : t("keys.show"))}">
                ${shown ? ICONS.eyeOff : ICONS.eye}
              </button>
              <button class="btn btn-icon btn-outline" type="button" data-copy-key="${esc(k.id)}" title="${esc(t("common.copy"))}">
                ${ICONS.copy}
              </button>
            </div>
          </td>
          <td class="mono">${esc(rpmLabel)}</td>
          <td class="mono">${formatNumber(k.request_count)} / ${formatNumber(k.char_count)}</td>
          <td class="mono" style="color:var(--text-muted);">${esc(formatTime(k.last_used_at))}</td>
          <td>
            <label class="switch-label">
              <input class="switch-input" type="checkbox" data-switch-key="${esc(k.id)}" ${k.enabled ? "checked" : ""}>
              <span>${esc(k.enabled ? t("common.enabled") : t("common.disabled"))}</span>
            </label>
          </td>
          <td>
            <div class="btn-row">
              <button class="btn btn-icon btn-outline" type="button" data-edit-key="${esc(k.id)}" title="${esc(t("common.edit"))}">${ICONS.edit}</button>
              <button class="btn btn-icon btn-danger" type="button" data-del-key="${esc(k.id)}" title="${esc(t("common.delete"))}">${ICONS.trash}</button>
            </div>
          </td>
        </tr>`;
    })
    .join("");
}

async function handleCreateKey(e) {
  e.preventDefault();
  const nameInput = rootEl.querySelector("#kyNameInput");
  const rpmInput = rootEl.querySelector("#kyRpmInput");
  const btn = rootEl.querySelector("#kyCreateBtn");
  btn.disabled = true;
  try {
    const res = await apiJson("/gateway/admin/keys", {
      method: "POST",
      body: JSON.stringify({
        name: nameInput.value.trim(),
        rpm_limit: parseInt(rpmInput.value, 10) || 0,
      }),
    });
    nameInput.value = "";
    rpmInput.value = "0";
    if (res.key?.id) revealedIds.add(res.key.id);
    if (res.key?.key_value) {
      await copyText(res.key.key_value).catch(() => {});
      showToast(t("common.copied"), "ok");
    }
    await refreshAuthAndModels();
    await refreshKeys();
  } catch (err) {
    showToast(err.message, "err");
  } finally {
    btn.disabled = false;
  }
}

async function handleTableChange(e) {
  const sw = e.target.closest("[data-switch-key]");
  if (!sw) return;
  const item = cachedKeys.find((k) => k.id === sw.dataset.switchKey);
  if (!item) return;
  sw.disabled = true;
  try {
    await apiJson(`/gateway/admin/keys/${encodeURIComponent(item.id)}`, {
      method: "PATCH",
      body: JSON.stringify({ enabled: sw.checked }),
    });
    await refreshKeys();
  } catch (err) {
    sw.checked = !sw.checked;
    showToast(err.message, "err");
  } finally {
    sw.disabled = false;
  }
}

async function handleTableClick(e) {
  const revealBtn = e.target.closest("[data-toggle-reveal]");
  if (revealBtn) {
    const id = revealBtn.dataset.toggleReveal;
    if (revealedIds.has(id)) revealedIds.delete(id);
    else revealedIds.add(id);
    renderKeyRows();
    return;
  }

  const copyBtn = e.target.closest("[data-copy-key]");
  if (copyBtn) {
    const item = cachedKeys.find((k) => k.id === copyBtn.dataset.copyKey);
    if (item?.key_value) {
      await copyText(item.key_value);
      copyBtn.innerHTML = ICONS.check;
      showToast(t("common.copied"), "ok");
      setTimeout(() => {
        copyBtn.innerHTML = ICONS.copy;
      }, 1300);
    }
    return;
  }

  const editBtn = e.target.closest("[data-edit-key]");
  if (editBtn) {
    const item = cachedKeys.find((k) => k.id === editBtn.dataset.editKey);
    if (item) openEditKeyModal(item);
    return;
  }

  const delBtn = e.target.closest("[data-del-key]");
  if (delBtn) {
    const item = cachedKeys.find((k) => k.id === delBtn.dataset.delKey);
    if (!item) return;
    if (!window.confirm(t("keys.confirmDelete", { name: item.name }))) return;
    try {
      await apiJson(`/gateway/admin/keys/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      revealedIds.delete(item.id);
      await refreshAuthAndModels();
      await refreshKeys();
    } catch (err) {
      showToast(err.message, "err");
    }
  }
}

function openEditKeyModal(item) {
  const body = openDynamicModal(
    `${t("common.edit")} · ${item.name}`,
    `
      <form id="editKeyForm">
        <div class="field">
          <label>${esc(t("keys.colName"))}</label>
          <input id="ekName" type="text" maxlength="80" value="${esc(item.name)}" required>
        </div>
        <div class="field">
          <label>${esc(t("keys.colRpm"))} (0 = ${esc(t("common.unlimited"))})</label>
          <input id="ekRpm" type="number" min="0" max="6000" value="${item.rpm_limit || 0}">
        </div>
        <div id="ekErr" class="inline-error" hidden></div>
        <div class="modal-footer">
          <button class="btn btn-ghost" type="button" data-close-modal="dynamicModal">${esc(t("common.cancel"))}</button>
          <button class="btn btn-primary" type="submit">${esc(t("common.save"))}</button>
        </div>
      </form>
    `
  );
  body.querySelector("#editKeyForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = body.querySelector("#ekErr");
    errEl.hidden = true;
    try {
      await apiJson(`/gateway/admin/keys/${encodeURIComponent(item.id)}`, {
        method: "PATCH",
        body: JSON.stringify({
          name: body.querySelector("#ekName").value.trim(),
          rpm_limit: parseInt(body.querySelector("#ekRpm").value, 10) || 0,
        }),
      });
      closeModal("dynamicModal");
      await refreshKeys();
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
    }
  });
}
