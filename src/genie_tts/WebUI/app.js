/* Genie-TTS Web Gateway SPA Coordinator */

import { apiJson } from "/webui/api.js";
import { applyStaticI18n, getLang, setLang, t } from "/webui/i18n.js";
import { mountStudio, refreshStudio } from "/webui/views/studio.js";
import { mountModels, refreshModels } from "/webui/views/models.js";
import { mountKeys, refreshKeys } from "/webui/views/keys.js";
import { mountOps, refreshOps } from "/webui/views/ops.js";

const state = {
  tab: "studio",
  pendingAdminTab: null,
  auth: {
    version: "",
    admin_protected: false,
    is_admin: true,
    auth_enabled: false,
    allow_guest_playground: true,
    guest_rpm_limit: 12,
    guest_max_chars: 200,
  },
  models: [],
  selectedVoiceForStudio: null,
};

export function getState() {
  return state;
}

export function showToast(msg, kind = "") {
  const root = document.getElementById("toastRoot");
  if (!root) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`.trim();
  el.textContent = msg;
  root.appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

export function openDynamicModal(title, bodyHtml, { wide = false } = {}) {
  const modal = document.getElementById("dynamicModal");
  const dlg = document.getElementById("dynamicModalDialog");
  document.getElementById("dynamicModalTitle").textContent = title;
  const body = document.getElementById("dynamicModalBody");
  body.innerHTML = bodyHtml;
  dlg.style.maxWidth = wide ? "640px" : "540px";
  modal.hidden = false;
  return body;
}

export function closeModal(id = "dynamicModal") {
  const el = document.getElementById(id);
  if (el) el.hidden = true;
}

export function openAdminLoginModal(targetTab = null) {
  state.pendingAdminTab = targetTab;
  const modal = document.getElementById("adminModal");
  const errEl = document.getElementById("adminLoginError");
  const input = document.getElementById("adminPasswordInput");
  errEl.hidden = true;
  errEl.textContent = "";
  input.value = "";
  modal.hidden = false;
  setTimeout(() => input.focus(), 30);
}

export async function refreshAuthAndModels() {
  try {
    const [auth, modelsRes] = await Promise.all([
      apiJson("/gateway/auth/state"),
      apiJson("/gateway/public/models"),
    ]);
    state.auth = auth;
    state.models = modelsRes.models || [];
    updateChrome();
    return true;
  } catch (err) {
    const dot = document.getElementById("liveStatusDot");
    const label = document.getElementById("liveStatusLabel");
    if (dot) dot.className = "status-dot err";
    if (label) label.textContent = t("status.offline");
    return false;
  }
}

function updateChrome() {
  const { auth } = state;
  const dot = document.getElementById("liveStatusDot");
  const label = document.getElementById("liveStatusLabel");
  if (dot) dot.className = "status-dot ok";
  const loadedCnt = state.models.filter((m) => m.loaded).length;
  if (label) label.textContent = `${t("status.online")} · ${loadedCnt}`;

  // Lock icons on admin tabs
  for (const tabBtn of document.querySelectorAll('.nav-tab[data-admin-only="1"]')) {
    const lock = tabBtn.querySelector(".lock-icon");
    if (lock) lock.hidden = !auth.admin_protected || auth.is_admin;
  }

  // Topbar admin button
  const authBtn = document.getElementById("adminAuthBtn");
  if (authBtn) {
    if (!auth.admin_protected) {
      authBtn.hidden = false;
      authBtn.textContent = t("auth.localMode");
      authBtn.disabled = true;
    } else if (auth.is_admin) {
      authBtn.hidden = false;
      authBtn.disabled = false;
      authBtn.textContent = t("auth.lock");
    } else {
      authBtn.hidden = false;
      authBtn.disabled = false;
      authBtn.textContent = t("auth.unlock");
    }
  }

  // Gentle unprotected local hint banner
  const banner = document.getElementById("unprotectedBanner");
  if (banner) {
    const dismissed = sessionStorage.getItem("genie_dismiss_unprotected") === "1";
    banner.hidden = auth.admin_protected || dismissed;
  }
}

export async function switchTab(tabName, opts = {}) {
  const validTabs = ["studio", "models", "keys", "ops"];
  if (!validTabs.includes(tabName)) tabName = "studio";

  if ((tabName === "keys" || tabName === "ops") && state.auth.admin_protected && !state.auth.is_admin) {
    openAdminLoginModal(tabName);
    return;
  }

  state.tab = tabName;
  if (opts.voiceId) state.selectedVoiceForStudio = opts.voiceId;
  if (window.location.hash !== `#${tabName}`) {
    history.replaceState(null, "", `#${tabName}`);
  }

  for (const btn of document.querySelectorAll(".nav-tab")) {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  }
  for (const sec of document.querySelectorAll(".view-pane")) {
    sec.hidden = sec.id !== `view-${tabName}`;
  }

  if (tabName === "studio") {
    refreshStudio(opts.voiceId || null);
  } else if (tabName === "models") {
    await refreshModels();
  } else if (tabName === "keys") {
    await refreshKeys();
  } else if (tabName === "ops") {
    await refreshOps();
  }
}

function initTheme() {
  const saved = localStorage.getItem("genie_theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const theme = saved || (prefersDark ? "dark" : "light");
  document.documentElement.dataset.theme = theme;
  const btn = document.getElementById("themeToggleBtn");
  if (btn) btn.textContent = theme === "dark" ? "☀" : "☾";
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("genie_theme", next);
  const btn = document.getElementById("themeToggleBtn");
  if (btn) btn.textContent = next === "dark" ? "☀" : "☾";
}

function rerenderAllViews() {
  applyStaticI18n(document);
  const langBtn = document.getElementById("langToggleBtn");
  if (langBtn) langBtn.textContent = getLang() === "zh" ? "EN" : "中";
  updateChrome();
  mountStudio(document.getElementById("view-studio"));
  mountModels(document.getElementById("view-models"));
  mountKeys(document.getElementById("view-keys"));
  mountOps(document.getElementById("view-ops"));
  switchTab(state.tab);
}

async function boot() {
  initTheme();
  setLang(getLang());
  applyStaticI18n(document);
  const langBtn = document.getElementById("langToggleBtn");
  if (langBtn) langBtn.textContent = getLang() === "zh" ? "EN" : "中";

  // Mount initial view skeletons
  mountStudio(document.getElementById("view-studio"));
  mountModels(document.getElementById("view-models"));
  mountKeys(document.getElementById("view-keys"));
  mountOps(document.getElementById("view-ops"));

  // Topbar bindings
  document.getElementById("mainNav").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-tab]");
    if (btn) switchTab(btn.dataset.tab);
  });
  document.querySelector(".brand").addEventListener("click", (e) => {
    e.preventDefault();
    switchTab("studio");
  });
  document.getElementById("themeToggleBtn").addEventListener("click", toggleTheme);
  document.getElementById("langToggleBtn").addEventListener("click", () => {
    setLang(getLang() === "zh" ? "en" : "zh");
    rerenderAllViews();
  });
  document.getElementById("dismissBannerBtn").addEventListener("click", () => {
    sessionStorage.setItem("genie_dismiss_unprotected", "1");
    document.getElementById("unprotectedBanner").hidden = true;
  });
  document.getElementById("adminAuthBtn").addEventListener("click", async () => {
    if (!state.auth.admin_protected) return;
    if (state.auth.is_admin) {
      await apiJson("/gateway/auth/logout", { method: "POST" });
      await refreshAuthAndModels();
      showToast(t("auth.locked"));
      if (state.tab === "keys" || state.tab === "ops") {
        await switchTab("studio");
      } else {
        await switchTab(state.tab);
      }
    } else {
      openAdminLoginModal(null);
    }
  });

  // Modal close handlers
  document.addEventListener("click", (e) => {
    const closeBtn = e.target.closest("[data-close-modal]");
    if (closeBtn) {
      closeModal(closeBtn.dataset.closeModal);
      return;
    }
    if (e.target.classList.contains("modal-backdrop")) {
      e.target.hidden = true;
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeModal("adminModal");
      closeModal("dynamicModal");
    }
  });

  // Admin login submit
  document.getElementById("adminLoginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("adminPasswordInput");
    const errEl = document.getElementById("adminLoginError");
    const submitBtn = document.getElementById("adminLoginSubmit");
    errEl.hidden = true;
    submitBtn.disabled = true;
    try {
      await apiJson("/gateway/auth/login", {
        method: "POST",
        body: JSON.stringify({ password: input.value }),
      });
      closeModal("adminModal");
      await refreshAuthAndModels();
      showToast(t("auth.unlocked"), "ok");
      const nextTab = state.pendingAdminTab || state.tab;
      state.pendingAdminTab = null;
      await switchTab(nextTab);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
    } finally {
      submitBtn.disabled = false;
    }
  });

  await refreshAuthAndModels();
  const initialHash = (window.location.hash || "#studio").replace("#", "");
  await switchTab(initialHash || "studio");
}

boot();
