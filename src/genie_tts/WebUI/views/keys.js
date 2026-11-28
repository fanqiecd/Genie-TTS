/* Self-Hosted API Key Management View (Masked by default, reveal & copy anytime) */

import { apiJson, copyText, esc, formatNumber, formatTime } from "/webui/api.js";
import { closeModal, openDynamicModal, refreshAuthAndModels, showToast } from "/webui/app.js";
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
          <h2 class="card-title">${esc(t("keys.title"))}</h2>
          <p class="card-subtitle">${esc(t("keys.subtitle"))}</p>
        </div>
        <button class="btn btn-sm btn-outline" type="button" id="kyRefreshBtn">${esc(t("common.refresh"))}</button>
      </div>

      <div id="kyAuthNote" class="inline-ok" style="margin-bottom:14px;"></div>

      <form id="kyCreateForm" class="toolbar" style="margin-bottom:14px;">
        <div class="toolbar-filters">
          <input id="kyNameInput" type="text" maxlength="80" required placeholder="${esc(t("keys.namePlaceholder"))}">
          <input id="kyRpmInput" type="number" min="0" max="6000" value="0" style="max-width:170px;" placeholder="${esc(t("keys.rpmPlaceholder"))}" title="${esc(t("keys.rpmPlaceholder"))}">
        </div>
        <button class="btn btn-primary btn-sm" type="submit" id="kyCreateBtn">${esc(t("keys.create"))}</button>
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

    <div class="card" id="kyEnvCard" hidden>
      <div class="card-header">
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
            <td class="mono">${esc(ek.key_prefix)}</td>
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
              <span>${esc(displayVal)}</span>
              <button class="btn btn-xs btn-ghost" type="button" data-toggle-reveal="${esc(k.id)}">${esc(shown ? t("keys.hide") : t("keys.show"))}</button>
              <button class="btn btn-xs btn-outline" type="button" data-copy-key="${esc(k.id)}">${esc(t("common.copy"))}</button>
            </div>
          </td>
          <td class="mono">${esc(rpmLabel)}</td>
          <td class="mono">${formatNumber(k.request_count)} / ${formatNumber(k.char_count)}</td>
          <td class="mono">${esc(formatTime(k.last_used_at))}</td>
          <td>
            <span class="tag ${k.enabled ? "tag-ok" : "tag-warn"}">${esc(k.enabled ? t("common.enabled") : t("common.disabled"))}</span>
          </td>
          <td>
            <div class="btn-row">
              <button class="btn btn-xs btn-outline" type="button" data-edit-key="${esc(k.id)}">${esc(t("common.edit"))}</button>
              <button class="btn btn-xs btn-outline" type="button" data-toggle-key="${esc(k.id)}">${esc(k.enabled ? t("common.disabled") : t("common.enabled"))}</button>
              <button class="btn btn-xs btn-danger" type="button" data-del-key="${esc(k.id)}">${esc(t("common.delete"))}</button>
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
      showToast(t("common.copied"), "ok");
    }
    return;
  }

  const toggleBtn = e.target.closest("[data-toggle-key]");
  if (toggleBtn) {
    const item = cachedKeys.find((k) => k.id === toggleBtn.dataset.toggleKey);
    if (!item) return;
    try {
      await apiJson(`/gateway/admin/keys/${encodeURIComponent(item.id)}`, {
        method: "PATCH",
        body: JSON.stringify({ enabled: !item.enabled }),
      });
      await refreshKeys();
    } catch (err) {
      showToast(err.message, "err");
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
