const state = {
  authUser: { id: "local_user", username: "本地用户" },
  activeView: "home",
  expandedViews: { study: false },
};

const els = Object.fromEntries(
  [
    "appShell",
    "appSidebar",
    "mobileSidebarToggle",
    "sidebarScrim",
    "activeViewTitle",
    "sidebarHomeTab",
    "sidebarStudyTab",
    "sidebarLibraryTab",
    "homeView",
    "studyView",
    "libraryView",
    "currentStudySessionTitle",
    "currentStudySubject",
    "studySessionSelect",
    "newStudySessionBtn",
    "studyChatList",
    "studyForm",
    "studyMessageInput",
    "studySendButton",
    "newStudySessionModal",
    "newStudySessionForm",
    "newStudySubjectInput",
    "newStudyTopicInput",
    "newStudySeedInput",
    "newStudyCancelBtn",
    "newStudyConfirmBtn",
  ].map((id) => [id, document.getElementById(id)]),
);

const API_BASE = resolveApiBase();
const VIEW_TITLES = { home: "主界面", study: "自习室", library: "资料库" };

function resolveApiBase() {
  if (window.yunqueDesktop?.apiBase) return window.yunqueDesktop.apiBase;
  const host = window.location.hostname;
  if (["127.0.0.1", "localhost", "0.0.0.0", "::1", ""].includes(host)) return "";
  return "";
}

function apiUrl(path) {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE}${normalized}`;
}

async function requestJson(path, options = {}) {
  const { timeoutMs = 30000, signal: externalSignal, ...fetchOptions } = options;
  const controller = new AbortController();
  const relayAbort = () => controller.abort(externalSignal?.reason);
  if (externalSignal?.aborted) relayAbort();
  else externalSignal?.addEventListener("abort", relayAbort, { once: true });
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  let response;
  try {
    response = await fetch(apiUrl(path), {
      credentials: "include",
      headers: { "Content-Type": "application/json", ...(fetchOptions.headers || {}) },
      ...fetchOptions,
      signal: controller.signal,
    });
  } finally {
    window.clearTimeout(timeout);
    externalSignal?.removeEventListener("abort", relayAbort);
  }
  let payload = {};
  try {
    payload = await response.json();
  } catch {
    payload = {};
  }
  if (!response.ok) {
    const error = new Error(payload.error || `请求失败（${response.status}）`);
    error.status = response.status;
    throw error;
  }
  return payload;
}

let viewLoadTimer = 0;

function setView(view) {
  if (!Object.hasOwn(VIEW_TITLES, view)) return;
  const prevView = state.activeView;
  state.activeView = view;
  els.appShell.dataset.view = view;
  document.getElementById("homeView")?.classList.toggle("is-active", view === "home");
  const backBtn = document.getElementById("homeBackButton");
  if (backBtn) backBtn.hidden = view === "home";
  const map = {
    home: [els.sidebarHomeTab, els.homeView],
    study: [els.sidebarStudyTab, els.studyView],
    library: [els.sidebarLibraryTab, els.libraryView],
  };
  Object.entries(map).forEach(([key, [tab, panel]]) => {
    if (tab) tab.classList.toggle("is-active", key === view);
    if (panel) panel.classList.toggle("is-active", key === view);
  });
  if (els.activeViewTitle) els.activeViewTitle.textContent = VIEW_TITLES[view];
  els.appShell.classList.remove("is-mobile-menu-open");
  syncExpandedCardState(view);
  els.appShell.classList.toggle("is-library-graph", view === "library" && libraryActiveMode === "graph");
  window.dispatchEvent(new CustomEvent("yunque:view", { detail: view }));

  clearTimeout(viewLoadTimer);
  const stageMoved = prevView !== view && (
    prevView === "home" || view === "home" ||
    prevView === "study" || view === "study" ||
    prevView === "library" || view === "library"
  );
  const runViewLoad = () => {
    if (state.activeView !== view) return;
    if (view === "study") loadStudySessions();
    if (view === "library") loadStudyFiles(currentStudySessionId || "");
  };
  if (stageMoved) {
    viewLoadTimer = setTimeout(runViewLoad, 410);
  } else {
    runViewLoad();
  }
}

function syncExpandedCardState(view = state.activeView) {
  const expanded = view === "study" && Boolean(state.expandedViews?.study);
  els.appShell.classList.toggle("is-card-expanded", expanded);
  const btn = document.getElementById("studyExpandToggle");
  if (!btn) return;
  const active = Boolean(state.expandedViews?.study);
  btn.classList.toggle("is-expanded", active);
  btn.setAttribute("aria-pressed", String(active));
  btn.title = active ? "收起还原" : "展开全屏";
  const span = btn.querySelector("span");
  if (span) span.textContent = active ? "收起" : "展开";
}


function renderStreamingBubble(bubbleEl, rawText) {
  if (!bubbleEl) return;
  bubbleEl.innerHTML = renderMarkdown(rawText, { streaming: true });
  const caret = document.createElement("span");
  caret.className = "lark-stream-caret";
  caret.setAttribute("aria-hidden", "true");
  // Place caret inline at the end of the last text block rather than on a new line below
  let target = bubbleEl;
  while (target.lastElementChild && !["BR", "HR", "IMG", "PRE", "TABLE"].includes(target.lastElementChild.tagName)) {
    const child = target.lastElementChild;
    if (child.tagName === "UL" || child.tagName === "OL" || child.tagName === "BLOCKQUOTE") {
      target = child;
    } else {
      target = child;
      break;
    }
  }
  target.appendChild(caret);
}

function createSmoothBubbleStreamer({ getBubble, scrollEl, signal } = {}) {
  let targetText = "";
  let shownLen = 0;
  let timerId = 0;
  let finished = false;
  let resolveDone = null;

  const stop = () => {
    if (timerId) {
      window.clearInterval(timerId);
      timerId = 0;
    }
    if (resolveDone) {
      const fn = resolveDone;
      resolveDone = null;
      fn();
    }
  };

  if (signal) {
    if (signal.aborted) stop();
    else signal.addEventListener("abort", stop, { once: true });
  }

  const tick = () => {
    if (signal?.aborted) {
      stop();
      return;
    }
    const remaining = targetText.length - shownLen;
    if (remaining <= 0) {
      if (finished) stop();
      else if (timerId) {
        window.clearInterval(timerId);
        timerId = 0;
      }
      return;
    }
    const step = finished
      ? Math.max(6, Math.min(28, Math.ceil(remaining / 14)))
      : Math.max(2, Math.min(14, Math.ceil(remaining / 10)));
    shownLen = Math.min(targetText.length, shownLen + step);
    const bubble = getBubble();
    if (bubble) {
      renderStreamingBubble(bubble, targetText.slice(0, shownLen));
      if (scrollEl) scrollEl.scrollTop = scrollEl.scrollHeight;
    }
    if (shownLen >= targetText.length && finished) {
      stop();
    }
  };

  const ensureRunning = () => {
    if (!timerId && !signal?.aborted) {
      tick();
      if (shownLen < targetText.length) {
        timerId = window.setInterval(tick, 26);
      }
    }
  };

  return {
    push(delta) {
      if (!delta || signal?.aborted) return;
      targetText += delta;
      ensureRunning();
    },
    finish(finalText = "") {
      if (finalText && finalText.length >= targetText.length) {
        targetText = finalText;
      }
      finished = true;
      if (signal?.aborted || shownLen >= targetText.length) {
        stop();
        return Promise.resolve();
      }
      return new Promise((resolve) => {
        resolveDone = resolve;
        ensureRunning();
      });
    },
    stop,
  };
}

async function consumeSseStream(url, payload, { signal, onMeta, onDelta, onDone, onError } = {}) {
  const response = await fetch(apiUrl(url), {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(payload),
  });
  if (!response.ok || !response.body) {
    let msg = `请求失败 (${response.status})`;
    try {
      const errJson = await response.json();
      if (errJson?.error) msg = errJson.error;
    } catch {}
    const err = new Error(msg);
    err.status = response.status;
    throw err;
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let donePayload = null;

  const processPart = (part) => {
    const line = part
      .split("\n")
      .find((l) => l.startsWith("data:"));
    if (!line) return;
    const raw = line.slice(5).trim();
    if (!raw) return;
    let evt;
    try {
      evt = JSON.parse(raw);
    } catch {
      return;
    }
    if (evt.type === "meta" && onMeta) onMeta(evt);
    else if (evt.type === "delta" && onDelta) onDelta(evt.delta || "");
    else if (evt.type === "done") {
      donePayload = evt;
      if (onDone) onDone(evt);
    } else if (evt.type === "error") {
      if (onError) onError(new Error(evt.error || "流式生成出错"));
      else throw new Error(evt.error || "流式生成出错");
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      buffer += decoder.decode();
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    buffer = buffer.replace(/\r\n/g, "\n");
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) processPart(part);
  }
  if (buffer.trim()) {
    for (const part of buffer.replace(/\r\n/g, "\n").split("\n\n")) {
      if (part.trim()) processPart(part);
    }
  }
  return donePayload;
}

const SUPPORTED_DOC_EXTENSIONS = new Set([
  ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".csv", ".tsv", ".txt", ".md", ".markdown",
  ".json", ".jsonl", ".xml", ".yaml", ".yml", ".py", ".js", ".ts", ".tsx", ".jsx",
  ".html", ".htm", ".css", ".scss", ".java", ".c", ".cpp", ".h", ".hpp", ".go", ".rs", ".sql", ".sh", ".log"
]);

function isSupportedClientFile(file) {
  const type = String(file?.type || "").toLowerCase();
  if (type.startsWith("image/") || type.startsWith("audio/") || type.startsWith("text/") || type === "application/pdf" || type === "application/json") {
    return true;
  }
  const name = String(file?.name || "").toLowerCase();
  const dotIdx = name.lastIndexOf(".");
  return dotIdx >= 0 && SUPPORTED_DOC_EXTENSIONS.has(name.slice(dotIdx));
}

function inferClientMime(file) {
  if (file?.type) return file.type;
  const name = String(file?.name || "").toLowerCase();
  if (name.endsWith(".pdf")) return "application/pdf";
  if (name.endsWith(".docx")) return "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
  if (name.endsWith(".ppt")) return "application/vnd.ms-powerpoint";
  if (name.endsWith(".pptx")) return "application/vnd.openxmlformats-officedocument.presentationml.presentation";
  if (name.endsWith(".doc")) return "application/msword";
  if (name.endsWith(".xls")) return "application/vnd.ms-excel";
  if (name.endsWith(".xlsx")) return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
  if (name.endsWith(".csv")) return "text/csv";
  if (name.endsWith(".json")) return "application/json";
  return "text/plain";
}


function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("读取录音失败"));
    reader.readAsDataURL(blob);
  });
}

function escapeHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function renderInlineMarkdown(rawText) {
  const inlineCodes = [];
  let text = escapeHtml(rawText || "");
  text = text.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = inlineCodes.length;
    inlineCodes.push(`<code>${code}</code>`);
    return `\u0000IC${idx}\u0000`;
  });
  text = text.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
    const cleanUrl = url.replace(/&amp;/g, "&").trim();
    if (/^(https?:\/\/|\/|#)/i.test(cleanUrl)) {
      return `<a href="${escapeHtml(cleanUrl)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    }
    return `${label} (${url})`;
  });
  text = text.replace(/\*\*([\s\S]+?)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/__([\s\S]+?)__/g, "<strong>$1</strong>");
  text = text.replace(/~~([\s\S]+?)~~/g, "<del>$1</del>");
  text = text.replace(/(^|[^\w\\])\*([^*\n]+?)\*(?!\w)/g, "$1<em>$2</em>");
  text = text.replace(/\u0000IC(\d+)\u0000/g, (_, idx) => inlineCodes[Number(idx)] || "");
  return text;
}

const htmlWidgetCodeStore = new Map();
let htmlWidgetSeq = 0;

function isRenderableHtmlBlock(lang, code) {
  const normalizedLang = String(lang || "").trim().toLowerCase();
  if (normalizedLang === "html-widget" || normalizedLang === "artifact-html") return true;
  if (normalizedLang === "html") {
    return /<\s*(?:!doctype|html|head|body|div|section|main|canvas|svg|script|style|form|table|button|input)\b/i.test(code);
  }
  return false;
}

function buildSandboxedWidgetDoc(rawHtml, widgetId) {
  const code = String(rawHtml || "").trim();
  const heightReporter = `<script>
(function(){
  var id = ${JSON.stringify(widgetId)};
  function postHeight(){
    try {
      var h = Math.max(
        document.documentElement ? document.documentElement.scrollHeight : 0,
        document.body ? document.body.scrollHeight : 0
      );
      window.parent.postMessage({ type: "lark-widget-height", id: id, height: h }, "*");
    } catch (e) {}
  }
  if (typeof ResizeObserver !== "undefined") {
    var ro = new ResizeObserver(postHeight);
    window.addEventListener("DOMContentLoaded", function(){
      if (document.body) ro.observe(document.body);
      postHeight();
    });
  }
  window.addEventListener("load", postHeight);
  setTimeout(postHeight, 120);
  setTimeout(postHeight, 450);
})();
<\/script>`;

  if (/<\s*(?:!doctype|html)\b/i.test(code)) {
    if (/<\/body>/i.test(code)) {
      return code.replace(/<\/body>/i, `${heightReporter}</body>`);
    }
    return `${code}\n${heightReporter}`;
  }

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  *, *::before, *::after { box-sizing: border-box; }
  html, body { margin: 0; padding: 12px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1e293b; background: #ffffff; }
</style>
</head>
<body>
${code}
${heightReporter}
</body>
</html>`;
}

function openWidgetFullscreenModal(widgetId) {
  const rawCode = htmlWidgetCodeStore.get(widgetId);
  if (!rawCode) return;
  const existing = document.getElementById("mdWidgetFullscreenBackdrop");
  if (existing) existing.remove();

  const backdrop = document.createElement("div");
  backdrop.id = "mdWidgetFullscreenBackdrop";
  backdrop.className = "md-widget-fullscreen-backdrop";
  backdrop.innerHTML = `
    <div class="md-widget-fullscreen-dialog" role="dialog" aria-modal="true" aria-label="交互组件全屏预览">
      <div class="md-widget-bar">
        <span class="md-widget-title">交互式组件 · 放大预览</span>
        <div class="md-widget-actions">
          <button type="button" class="md-widget-btn" data-action="close">关闭</button>
        </div>
      </div>
      <iframe class="md-widget-fullscreen-frame" sandbox="allow-scripts" referrerpolicy="no-referrer"></iframe>
    </div>
  `;
  const frame = backdrop.querySelector(".md-widget-fullscreen-frame");
  frame.srcdoc = buildSandboxedWidgetDoc(rawCode, `${widgetId}-full`);

  const closeModal = () => backdrop.remove();
  backdrop.querySelector('[data-action="close"]').addEventListener("click", closeModal);
  backdrop.addEventListener("click", (ev) => {
    if (ev.target === backdrop) closeModal();
  });
  document.body.appendChild(backdrop);
}

function hydrateHtmlWidgets(container) {
  if (!container) return;
  container.querySelectorAll(".md-html-widget[data-widget-id]").forEach((card) => {
    if (card.dataset.hydrated === "1") return;
    card.dataset.hydrated = "1";
    const widgetId = card.dataset.widgetId;
    const rawCode = htmlWidgetCodeStore.get(widgetId) || "";
    const iframe = card.querySelector(".md-widget-frame");
    const previewWrap = card.querySelector(".md-widget-preview");
    const codeWrap = card.querySelector(".md-widget-code");
    const tabBtns = card.querySelectorAll(".md-widget-tab");
    const copyBtn = card.querySelector('[data-action="copy"]');
    const expandBtn = card.querySelector('[data-action="fullscreen"]');

      const contentWrap = card.closest(".message-content");
      if (contentWrap) contentWrap.classList.add("has-html-widget");
      iframe.srcdoc = buildSandboxedWidgetDoc(rawCode, widgetId);

    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.mode;
        tabBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        if (previewWrap) previewWrap.hidden = mode !== "preview";
        if (codeWrap) codeWrap.hidden = mode !== "code";
      });
    });

    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(rawCode);
          copyBtn.textContent = "已复制";
          setTimeout(() => { copyBtn.textContent = "复制"; }, 1500);
        } catch {
          copyBtn.textContent = "复制失败";
          setTimeout(() => { copyBtn.textContent = "复制"; }, 1500);
        }
      });
    }

    if (expandBtn) {
      expandBtn.addEventListener("click", () => openWidgetFullscreenModal(widgetId));
    }
  });
}

window.addEventListener("message", (event) => {
  const data = event.data;
  if (!data || data.type !== "lark-widget-height" || !data.id) return;
  const frame = document.querySelector(`.md-html-widget[data-widget-id="${CSS.escape(data.id)}"] .md-widget-frame`);
  if (!frame) return;
  const nextHeight = Math.max(220, Math.min(620, Number(data.height || 0) + 12));
  frame.style.height = `${nextHeight}px`;
});

function renderMarkdown(raw, { streaming = false } = {}) {
  if (!raw) return "";
  const normalized = String(raw).replace(/\r\n?/g, "\n");
  const codeBlocks = [];
  const withPlaceholders = normalized.replace(/```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    const cleanCode = code.replace(/\n$/, "");
    if (!streaming && isRenderableHtmlBlock(lang, cleanCode)) {
      const widgetId = `lark-widget-${++htmlWidgetSeq}`;
      htmlWidgetCodeStore.set(widgetId, cleanCode);
      codeBlocks.push(
        `<div class="md-html-widget" data-widget-id="${widgetId}">
          <div class="md-widget-bar">
            <span class="md-widget-title">交互式组件</span>
            <div class="md-widget-actions">
              <button type="button" class="md-widget-btn md-widget-tab is-active" data-mode="preview">预览</button>
              <button type="button" class="md-widget-btn md-widget-tab" data-mode="code">源码</button>
              <button type="button" class="md-widget-btn" data-action="copy">复制</button>
              <button type="button" class="md-widget-btn" data-action="fullscreen">放大</button>
            </div>
          </div>
          <div class="md-widget-preview">
            <iframe class="md-widget-frame" sandbox="allow-scripts" referrerpolicy="no-referrer" title="交互式组件预览"></iframe>
          </div>
          <div class="md-widget-code" hidden>
            <pre><code>${escapeHtml(cleanCode)}</code></pre>
          </div>
        </div>`
      );
    } else {
      const langAttr = lang ? ` data-lang="${escapeHtml(lang)}"` : "";
      codeBlocks.push(`<pre${langAttr}><code>${escapeHtml(cleanCode)}</code></pre>`);
    }
    return `\n\u0000CB${idx}\u0000\n`;
  });

  const lines = withPlaceholders.split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    const cbMatch = trimmed.match(/^\u0000CB(\d+)\u0000$/);
    if (cbMatch) {
      out.push(codeBlocks[Number(cbMatch[1])] || "");
      i++;
      continue;
    }

    if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      out.push("<hr>");
      i++;
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,6})\s+(.*)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      out.push(`<h${level}>${renderInlineMarkdown(headingMatch[2])}</h${level}>`);
      i++;
      continue;
    }

    if (trimmed.startsWith(">")) {
      const quoteLines = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      out.push(`<blockquote>${quoteLines.map((l) => renderInlineMarkdown(l)).join("<br>")}</blockquote>`);
      continue;
    }

    // 表格：当前行含 | 且下一行为分隔行 | --- | --- |
    if (
      trimmed.includes("|") &&
      i + 1 < lines.length &&
      /^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/.test(lines[i + 1])
    ) {
      const splitRow = (row) =>
        row
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((cell) => cell.trim());
      const headers = splitRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
        bodyRows.push(splitRow(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${renderInlineMarkdown(h)}</th>`).join("")}</tr></thead>`;
      const tbody = bodyRows.length
        ? `<tbody>${bodyRows
            .map((row) => `<tr>${headers.map((_, idx) => `<td>${renderInlineMarkdown(row[idx] || "")}</td>`).join("")}</tr>`)
            .join("")}</tbody>`
        : "";
      out.push(`<div class="md-table-wrap"><table>${thead}${tbody}</table></div>`);
      continue;
    }

    // 无序列表 / 有序列表
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(`<li>${renderInlineMarkdown(lines[i].replace(/^\s*[-*+]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInlineMarkdown(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    // 普通段落
    const paraLines = [];
    while (i < lines.length) {
      const cur = lines[i];
      const curTrim = cur.trim();
      if (
        !curTrim ||
        /^\u0000CB\d+\u0000$/.test(curTrim) ||
        /^(?:-{3,}|\*{3,}|_{3,})$/.test(curTrim) ||
        /^#{1,6}\s+/.test(curTrim) ||
        curTrim.startsWith(">") ||
        /^\s*[-*+]\s+/.test(cur) ||
        /^\s*\d+\.\s+/.test(cur)
      ) {
        break;
      }
      paraLines.push(renderInlineMarkdown(cur));
      i++;
    }
    if (paraLines.length) {
      out.push(`<p>${paraLines.join("<br>")}</p>`);
    }
  }

  return out.join("");
}

function showToastMessage(msg) {
  const el = document.getElementById("companionToast");
  if (el) {
    el.textContent = msg;
    el.hidden = false;
    setTimeout(() => { el.hidden = true; }, 3500);
  }
}

// --- 独立学习自习室 (Study View) ---
let currentStudySessionId = null;
let studySessionsList = [];
let studyWheelLocked = false;

function renderStudySessionWheel() {
  const wheelEl = document.getElementById("studySessionWheel");
  if (!wheelEl) return;
  wheelEl.innerHTML = "";
  if (!studySessionsList.length) return;

  let activeIdx = studySessionsList.findIndex((s) => s.id === currentStudySessionId);
  if (activeIdx < 0) activeIdx = 0;

  studySessionsList.forEach((sess, idx) => {
    const offset = idx - activeIdx;
    const absOffset = Math.abs(offset);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `study-wheel-item${offset === 0 ? " is-active" : ""}`;
    btn.setAttribute("role", "option");
    btn.setAttribute("aria-selected", offset === 0 ? "true" : "false");
    btn.dataset.sessionId = sess.id;

    // 轮盘弧线与纵深缩放变换（使用纯2D层级变换，避免3D rotateX导致Z<0半区无法响应鼠标点击）
    const translateY = offset * 76;
    const translateX = absOffset * -10;
    const scale = Math.max(0.72, 1 - absOffset * 0.1);
    const opacity = absOffset > 3 ? 0 : Math.max(0.22, 1 - absOffset * 0.25);

    btn.style.transform = `translateY(calc(-50% + ${translateY}px)) translateX(${translateX}px) scale(${scale})`;
    btn.style.opacity = String(opacity);
    btn.style.zIndex = String(10 - absOffset);
    btn.style.pointerEvents = absOffset > 3 ? "none" : "auto";

    btn.innerHTML = `
      <span class="wheel-item-subject">${escapeHtml(sess.subject || "自习")}</span>
      <span class="wheel-item-title">${escapeHtml(sess.title || "专注自习室")}</span>
    `;
    btn.title = "点击切换自习室，右键可删除";

    btn.addEventListener("click", () => {
      if (sess.id !== currentStudySessionId) {
        selectStudySession(sess.id, sess);
      }
    });

    btn.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      e.stopPropagation();
      showStudySessionContextMenu(e.clientX, e.clientY, sess);
    });

    wheelEl.appendChild(btn);
  });
}

let studyContextMenuEl = null;

function hideStudySessionContextMenu() {
  if (studyContextMenuEl) {
    studyContextMenuEl.remove();
    studyContextMenuEl = null;
  }
}

function showStudySessionContextMenu(x, y, sess) {
  hideStudySessionContextMenu();
  const menu = document.createElement("div");
  menu.className = "study-context-menu";
  menu.setAttribute("role", "menu");
  menu.innerHTML = `
    <button type="button" class="study-context-menu-item is-danger" role="menuitem">
      删除该自习室
    </button>
  `;
  document.body.appendChild(menu);
  studyContextMenuEl = menu;

  const rect = menu.getBoundingClientRect();
  const left = Math.min(x, window.innerWidth - rect.width - 10);
  const top = Math.min(y, window.innerHeight - rect.height - 10);
  menu.style.left = `${Math.max(8, left)}px`;
  menu.style.top = `${Math.max(8, top)}px`;

  menu.querySelector("button").addEventListener("click", async () => {
    hideStudySessionContextMenu();
    await deleteStudySessionById(sess);
  });

  const onClose = (ev) => {
    if (ev.type === "keydown" && ev.key !== "Escape") return;
    if (ev.type === "mousedown" && menu.contains(ev.target)) return;
    hideStudySessionContextMenu();
    document.removeEventListener("mousedown", onClose, true);
    document.removeEventListener("keydown", onClose, true);
    window.removeEventListener("scroll", onClose, true);
  };
  document.addEventListener("mousedown", onClose, true);
  document.addEventListener("keydown", onClose, true);
  window.addEventListener("scroll", onClose, true);
}

async function deleteStudySessionById(sess) {
  if (!sess?.id) return;
  const label = sess.title || "专注自习室";
  if (!window.confirm(`确定要删除自习室「${label}」吗？该自习室内的聊天记录也会一并清除。`)) {
    return;
  }
  try {
    const res = await requestJson("/api/study/sessions/delete", {
      method: "POST",
      body: JSON.stringify({ session_id: sess.id }),
    });
    if (!res.ok) {
      alert("删除自习室失败，请稍后重试。");
      return;
    }
    if (currentStudySessionId === sess.id) {
      currentStudySessionId = null;
    }
    showToastMessage(`已删除自习室「${label}」`);
    await loadStudySessions();
  } catch (err) {
    alert(`删除自习室失败：${err.message}`);
  }
}

async function loadStudySessions(targetSessionId = null) {
  try {
    const res = await requestJson("/api/study/sessions");
    if (!res.ok) return;
    const sessions = res.sessions || [];
    if (els.studySessionSelect) els.studySessionSelect.innerHTML = "";

    if (!sessions.length) {
      const created = await requestJson("/api/study/sessions", {
        method: "POST",
        body: JSON.stringify({ title: "自主自习探索", subject: "综合学科" }),
      });
      if (created.ok && created.session) {
        sessions.push(created.session);
      }
    }

    studySessionsList = sessions;

    sessions.forEach(sess => {
      const opt = document.createElement("option");
      opt.value = sess.id;
      opt.textContent = `【${sess.subject || '自习'}】${sess.title}`;
      if (els.studySessionSelect) els.studySessionSelect.appendChild(opt);
    });

    const activeId = targetSessionId || (sessions.some(s => s.id === currentStudySessionId) ? currentStudySessionId : (sessions[0] ? sessions[0].id : null));
    if (activeId) {
      if (els.studySessionSelect) els.studySessionSelect.value = activeId;
      selectStudySession(activeId, sessions.find(s => s.id === activeId));
    } else {
      renderStudySessionWheel();
    }
  } catch (err) {
    console.error("loadStudySessions error:", err);
  }
}

async function selectStudySession(sessionId, sessionObj = null) {
  currentStudySessionId = sessionId;
  const found = sessionObj || studySessionsList.find(s => s.id === sessionId);
  if (found) {
    if (els.currentStudySessionTitle) els.currentStudySessionTitle.textContent = found.title || "自习室";
    if (els.currentStudySubject) els.currentStudySubject.textContent = found.subject || "学科辅导";
  }
  if (els.studySessionSelect) els.studySessionSelect.value = sessionId;
  renderStudySessionWheel();
  await Promise.all([loadStudyMessages(sessionId), loadStudyFiles(sessionId)]);
}

let studyLibraryFiles = [];
let studyFilterLinkedOnly = false;
let libraryTypeFilter = "all";

function formatFileTypeLabel(fileType, fileName = "") {
  const ft = String(fileType || "").toLowerCase();
  if (ft) return ft.toUpperCase();
  const ext = (String(fileName).split(".").pop() || "").toLowerCase();
  return ext ? ext.toUpperCase() : "FILE";
}

function renderTopicChipsHtml(topics = [], maxItems = 5) {
  const list = (Array.isArray(topics) ? topics : []).filter(Boolean).slice(0, maxItems);
  if (!list.length) return "";
  return `<div class="rag-topic-row">${list.map((t) => `<span class="rag-topic-chip"># ${escapeHtml(t)}</span>`).join("")}</div>`;
}

function renderLibraryView(files = studyLibraryFiles) {
  const gridEl = document.getElementById("libraryCardsGrid");
  if (!gridEl) return;
  const list = (Array.isArray(files) ? files : []).filter((file) => {
    if (libraryTypeFilter === "all") return true;
    const ft = String(file.file_type || "").toLowerCase();
    return ft === libraryTypeFilter;
  });
  gridEl.innerHTML = "";
  if (!list.length) {
    gridEl.innerHTML = '<div class="library-empty-hint">学习资料库暂无匹配资料，点击右上角「+ 上传资料」即可按类型切片并生成预览。</div>';
    return;
  }
  list.forEach((file) => {
    const card = document.createElement("article");
    card.className = "lib-preview-card";
    const ft = String(file.file_type || "").toLowerCase();
    const previewSnippet = (file.summary || "").trim() || "点击查看文档切片与主题词…";
    const topics = Array.isArray(file.topics) ? file.topics.slice(0, 3) : [];
    const thumbHtml = file.has_thumb
      ? `<img class="lib-thumb-img" src="${apiUrl(`/api/study/library/thumb?file_id=${encodeURIComponent(file.id)}`)}" loading="lazy" alt="" />`
      : `<div class="lib-thumb-sheet"><div class="lib-thumb-lines">${escapeHtml(previewSnippet)}</div></div>`;
    card.innerHTML = `
      <div class="lib-card-thumb ${ft === "code" ? "is-code" : ""} ${file.has_thumb ? "has-real-thumb" : ""}">
        ${thumbHtml}
      </div>
      <div class="lib-card-scrim"></div>
      <button type="button" class="lib-card-del" title="从资料库删除" aria-label="删除 ${escapeHtml(file.file_name)}">×</button>
      <div class="lib-card-bottom">
        <div class="lib-card-title" title="${escapeHtml(file.file_name)}">${escapeHtml(file.file_name)}</div>
        ${topics.length ? `<div class="lib-card-topics">${topics.map((t) => `<span># ${escapeHtml(t)}</span>`).join("")}</div>` : ""}
      </div>
    `;
    card.querySelector(".lib-card-del").addEventListener("click", (ev) => {
      ev.stopPropagation();
      deleteStudyLibraryFile(file.id, file.file_name);
    });
    card.addEventListener("click", () => openLibraryReader(file));
    gridEl.appendChild(card);
  });
}

function renderStudyFilesList(files = studyLibraryFiles) {
  studyLibraryFiles = Array.isArray(files) ? files : [];
  renderLibraryView(studyLibraryFiles);
  const linkedFiles = studyLibraryFiles.filter((f) => f.linked);
  const countEl = document.getElementById("studyFilesCount");
  if (countEl) countEl.textContent = `${linkedFiles.length}/${studyLibraryFiles.length}`;
  const summaryEl = document.getElementById("studyFilesSummary");
  if (summaryEl) {
    summaryEl.textContent = linkedFiles.length
      ? `本自习室已关联 ${linkedFiles.length} 份资料（仅检索已关联资料，共 ${studyLibraryFiles.length} 份入库）`
      : `当前自习室未关联资料（勾选下方资料即可开启严格溯源问答与继续学习推荐）`;
  }

  const listEl = document.getElementById("studyFilesList");
  if (!listEl) return;
  listEl.innerHTML = "";
  const visible = studyFilterLinkedOnly ? linkedFiles : studyLibraryFiles;
  if (!visible.length) {
    listEl.innerHTML = studyFilterLinkedOnly
      ? '<span class="study-files-empty">本自习室还没有关联任何资料，取消“仅看已关联”可从资料库勾选，或前往「资料库」模块上传。</span>'
      : '<span class="study-files-empty">学习资料库暂无资料，请前往顶部「资料库」模块上传后再来勾选关联。</span>';
    return;
  }

  visible.forEach((file) => {
    const card = document.createElement("article");
    card.className = `lib-preview-card study-lib-preview-card${file.linked ? " is-linked" : ""}`;
    const ft = String(file.file_type || "").toLowerCase();
    const kb = Math.max(1, Math.ceil(Number(file.file_size || 0) / 1024));
    const chunkInfo = file.chunk_count ? `${file.chunk_count} 切片` : (file.file_category === "image" ? "图片" : "媒体");
    const previewSnippet = (file.summary || "").trim() || "点击勾选关联，或查看切片…";
    const topics = Array.isArray(file.topics) ? file.topics.slice(0, 3) : [];
    const thumbHtml = file.has_thumb
      ? `<img class="lib-thumb-img" src="${apiUrl(`/api/study/library/thumb?file_id=${encodeURIComponent(file.id)}`)}" loading="lazy" alt="" />`
      : `<div class="lib-thumb-sheet"><div class="lib-thumb-lines">${escapeHtml(previewSnippet)}</div></div>`;
    card.innerHTML = `
      <div class="lib-card-thumb ${ft === "code" ? "is-code" : ""} ${file.has_thumb ? "has-real-thumb" : ""}">
        ${thumbHtml}
      </div>
      <div class="lib-card-scrim"></div>
      <label class="study-lib-float-check" title="勾选后，本自习室将读取该资料">
        <input type="checkbox" ${file.linked ? "checked" : ""} />
        <span>${file.linked ? "已关联" : "关联"}</span>
      </label>
      <button type="button" class="study-lib-float-chunks" title="查看切片与主题词">切片</button>
      <div class="lib-card-bottom">
        <div class="lib-card-title" title="${escapeHtml(file.file_name)}">${escapeHtml(file.file_name)}</div>
        <div class="study-lib-card-meta">${kb} KB · ${chunkInfo}</div>
        ${topics.length ? `<div class="lib-card-topics">${topics.map((t) => `<span># ${escapeHtml(t)}</span>`).join("")}</div>` : ""}
      </div>
    `;
    const checkbox = card.querySelector('input[type="checkbox"]');
    card.querySelector(".study-lib-float-check").addEventListener("click", (ev) => ev.stopPropagation());
    checkbox.addEventListener("change", () => toggleStudyFileLink(file.id, checkbox.checked));
    card.querySelector(".study-lib-float-chunks").addEventListener("click", (ev) => {
      ev.stopPropagation();
      openFileChunksModal(file);
    });
    card.addEventListener("click", () => {
      checkbox.checked = !checkbox.checked;
      toggleStudyFileLink(file.id, checkbox.checked);
    });
    listEl.appendChild(card);
  });
}

async function loadStudyFiles(sessionId = currentStudySessionId) {
  try {
    const q = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
    const res = await requestJson(`/api/study/library${q}`);
    if (res.ok) renderStudyFilesList(res.files || []);
  } catch (err) {
    console.error("loadStudyFiles error:", err);
  }
}

async function toggleStudyFileLink(fileId, linked) {
  if (!currentStudySessionId || !fileId) return;
  try {
    const res = await requestJson("/api/study/session/links", {
      method: "POST",
      body: JSON.stringify({ session_id: currentStudySessionId, file_id: fileId, linked }),
    });
    if (res.ok) {
      renderStudyFilesList(res.files || []);
      showToastMessage(linked ? "已关联到当前自习室" : "已取消当前自习室关联");
    }
  } catch (err) {
    alert("更新资料关联失败: " + err.message);
    await loadStudyFiles(currentStudySessionId);
  }
}

async function uploadFilesToStudyLibrary(fileList) {
  const files = [...fileList].filter(isSupportedClientFile);
  if (!files.length) return;
  const validFiles = [];
  for (const file of files) {
    if (file.size > 10 * 1024 * 1024) {
      window.alert(`${file.name} 超过 10 MB，已跳过`);
      continue;
    }
    validFiles.push(file);
  }
  if (!validFiles.length) return;
  const sessionId = currentStudySessionId || "";
  let uploadedCount = 0;
  let latestFiles = null;
  const failedFiles = [];
  // The server finishes parsing and indexing all attachments before responding.
  for (const file of validFiles) {
    try {
      const attachment = {
        name: file.name,
        type: inferClientMime(file),
        size: file.size,
        data: await blobToDataUrl(file),
      };
      const res = await requestJson("/api/study/library", {
        method: "POST",
        body: JSON.stringify({ session_id: sessionId, attachments: [attachment] }),
      });
      if (!res.ok) throw new Error(res.error || "上传未完成");
      uploadedCount += 1;
      latestFiles = res.files || latestFiles;
    } catch (err) {
      const message = err.name === "AbortError" ? "请求超时，请刷新确认是否已入库" : err.message;
      failedFiles.push(`${file.name}：${message}`);
    }
  }
  if (latestFiles && (currentStudySessionId || "") === sessionId) renderStudyFilesList(latestFiles);
  if (failedFiles.length) {
    window.alert(`已入库 ${uploadedCount} 份，以下资料未确认入库：\n${failedFiles.join("\n")}`);
  } else if (uploadedCount > 0) {
    showToastMessage(`已入库并切片 ${uploadedCount} 份资料${sessionId ? "（已自动关联上传时的自习室）" : ""}`);
  }
}

function initLibraryDragAndDrop() {
  const surface = document.querySelector("#libraryView .library-panel") || document.getElementById("libraryView");
  if (!surface || surface.dataset.boundDrop) return;
  surface.dataset.boundDrop = "1";

  let overlay = surface.querySelector(".library-drop-overlay");
  if (!overlay) {
    overlay = document.createElement("div");
    overlay.className = "library-drop-overlay";
    overlay.innerHTML = "<strong>松开即可识别文件并确认上传</strong><span>支持批量拖入 PDF、Word、PPT、Markdown、代码与文本资料</span>";
    surface.appendChild(overlay);
  }

  let dragDepth = 0;
  const hasFiles = (ev) => Array.from(ev.dataTransfer?.types || []).includes("Files");

  surface.addEventListener("dragenter", (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    dragDepth += 1;
    surface.classList.add("is-drag-over");
  });

  surface.addEventListener("dragover", (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    if (ev.dataTransfer) ev.dataTransfer.dropEffect = "copy";
    surface.classList.add("is-drag-over");
  });

  surface.addEventListener("dragleave", (ev) => {
    if (!hasFiles(ev)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) surface.classList.remove("is-drag-over");
  });

  surface.addEventListener("drop", async (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    ev.stopPropagation();
    dragDepth = 0;
    surface.classList.remove("is-drag-over");

    const dropped = [...(ev.dataTransfer?.files || [])];
    if (!dropped.length) return;
    const supported = dropped.filter(isSupportedClientFile);
    if (!supported.length) {
      showToastMessage("未识别到可上传的资料文件（支持 PDF / Word / PPT / Markdown / 代码 / 图片等）");
      return;
    }
    const previewNames = supported.slice(0, 6).map((f) => `• ${f.name}`).join("\n");
    const moreLine = supported.length > 6 ? `\n… 等共 ${supported.length} 个文件` : "";
    const skippedNote = dropped.length > supported.length ? `\n（已忽略 ${dropped.length - supported.length} 个不支持的文件）` : "";
    const ok = window.confirm(`识别到 ${supported.length} 个可上传文件：\n${previewNames}${moreLine}${skippedNote}\n\n是否批量上传到学习资料库？`);
    if (ok) {
      await uploadFilesToStudyLibrary(supported);
    }
  });
}

async function deleteStudyLibraryFile(fileId, fileName = "") {
  if (!fileId) return;
  if (!window.confirm(`确定从学习资料库永久删除「${fileName || "该资料"}」吗？所有自习室都将解除关联。`)) return;
  try {
    const res = await requestJson("/api/study/library/delete", {
      method: "POST",
      body: JSON.stringify({ session_id: currentStudySessionId || "", file_id: fileId }),
    });
    if (res.ok) {
      renderStudyFilesList(res.files || []);
      showToastMessage("已从学习资料库删除");
    }
  } catch (err) {
    alert("删除资料失败: " + err.message);
  }
}

const studyChunkModal = document.getElementById("studyChunkModal");
const studyChunkModalClose = document.getElementById("studyChunkModalClose");
if (studyChunkModalClose && studyChunkModal) {
  studyChunkModalClose.addEventListener("click", () => studyChunkModal.close());
  studyChunkModal.addEventListener("click", (ev) => {
    if (ev.target === studyChunkModal) studyChunkModal.close();
  });
}

function openChunkPreviewModal(chunk) {
  if (!studyChunkModal || !chunk) return;
  const titleEl = document.getElementById("studyChunkModalTitle");
  const subEl = document.getElementById("studyChunkModalSub");
  const bodyEl = document.getElementById("studyChunkModalBody");
  const docName = chunk.doc_name || chunk.file_name || "学习资料";
  const loc = chunk.location || `片段 ${(chunk.chunk_index || 0) + 1}`;
  if (titleEl) titleEl.textContent = `${docName} · ${loc}`;
  if (subEl) subEl.textContent = chunk.section_title || "";

  const matchedFile = (studyLibraryFiles || []).find(
    (f) => (chunk.file_id && f.id === chunk.file_id) || f.file_name === docName,
  );
  const fileId = chunk.file_id || matchedFile?.id || "";
  const ft = String(matchedFile?.file_type || "").toLowerCase()
    || (/\.(pptx?|PPTX?)$/.test(docName) ? "pptx"
      : /\.pdf$/i.test(docName) ? "pdf"
      : /\.docx?$/i.test(docName) ? "docx"
      : /\.xlsx?$/i.test(docName) ? "xlsx" : "");
  const canShowOriginal = Boolean(fileId) && (matchedFile ? Boolean(matchedFile.has_original) : true)
    && ["pptx", "pdf", "docx", "xlsx", "image"].includes(ft);

  const renderMode = (mode) => {
    if (!bodyEl) return;
    if (mode === "doc" && canShowOriginal) {
      const rawUrl = apiUrl(`/api/study/library/raw?file_id=${encodeURIComponent(fileId)}`);
      const pageNum = Number(chunk.page_num || 0);
      let viewerHtml = "";
      if (ft === "pdf") {
        const pdfSrc = pageNum > 0 ? `${rawUrl}#page=${pageNum}&view=FitH` : rawUrl;
        viewerHtml = `<iframe class="lib-raw-iframe" src="${pdfSrc}" title="${escapeHtml(docName)}"></iframe>`;
      } else if (ft === "image") {
        viewerHtml = `<img class="lib-raw-img" src="${rawUrl}" alt="${escapeHtml(docName)}" />`;
      } else {
        const previewUrl = apiUrl(`/api/study/library/preview/${encodeURIComponent(fileId)}/Preview.html`);
        viewerHtml = `<iframe class="lib-raw-iframe" id="studyChunkPreviewIframe" src="${previewUrl}" title="${escapeHtml(docName)}"></iframe>`;
      }
      bodyEl.innerHTML = `
        <div class="study-chunk-modal-actions" style="justify-content:space-between;margin-top:0;margin-bottom:10px;">
          <button type="button" class="header-action" id="studyChunkSwitchTextBtn">查看文字切片</button>
          <button type="button" class="button button-primary" id="studyChunkAskBtn">学习 / 追问此切片</button>
        </div>
        <div class="lib-raw-viewer">${viewerHtml}</div>
      `;
      const previewIframe = bodyEl.querySelector("#studyChunkPreviewIframe");
      if (previewIframe && ft === "pptx") {
        previewIframe.addEventListener("load", () => {
          try {
            const doc = previewIframe.contentDocument;
            if (!doc) return;
            const slides = [...doc.querySelectorAll("div.slide")];
            if (!slides.length) return;
            const locMatch = String(loc).match(/(\d+)/);
            const fallbackIdx = Math.max(0, Math.min(slides.length - 1, (pageNum || (locMatch ? Number(locMatch[1]) : 1)) - 1));
            // 优先用切片内容关键词匹配真实对应的幻灯片页，若未命中则回退到页码
            const rawContent = String(chunk.content || chunk.snippet || "").replace(/\s+/g, "");
            const probe = rawContent.slice(0, 18);
            const probeMid = rawContent.length > 40 ? rawContent.slice(20, 38) : "";
            let matchIdx = -1;
            if (probe.length >= 6) {
              matchIdx = slides.findIndex((s) => {
                const st = (s.textContent || "").replace(/\s+/g, "");
                return st.includes(probe) || (probeMid && st.includes(probeMid));
              });
            }
            const targetIdx = matchIdx >= 0 ? matchIdx : fallbackIdx;
            slides.forEach((s, idx) => {
              s.style.display = idx === targetIdx ? "" : "none";
            });
            doc.querySelectorAll("div.loading-slide").forEach((el) => { el.style.display = "none"; });
          } catch {}
        });
      }
      bodyEl.querySelector("#studyChunkSwitchTextBtn")?.addEventListener("click", () => renderMode("text"));
    } else {
      bodyEl.innerHTML = `
        ${canShowOriginal ? '<div class="study-chunk-modal-actions" style="justify-content:flex-start;margin-top:0;margin-bottom:10px;"><button type="button" class="header-action" id="studyChunkSwitchDocBtn">返回 PPT / 原文档</button></div>' : ""}
        ${renderTopicChipsHtml(chunk.topics, 8)}
        <pre class="study-chunk-fulltext">${escapeHtml(chunk.content || chunk.snippet || "")}</pre>
        <div class="study-chunk-modal-actions">
          <button type="button" class="button button-primary" id="studyChunkAskBtn">学习 / 追问此切片</button>
        </div>
      `;
      bodyEl.querySelector("#studyChunkSwitchDocBtn")?.addEventListener("click", () => renderMode("doc"));
    }
    bodyEl.querySelector("#studyChunkAskBtn")?.addEventListener("click", () => {
      studyChunkModal.close();
      askAboutStudyChunk(chunk);
    });
  };

  renderMode(canShowOriginal ? "doc" : "text");
  studyChunkModal.showModal();
}

async function openFileChunksModal(file) {
  if (!studyChunkModal || !file) return;
  const titleEl = document.getElementById("studyChunkModalTitle");
  const subEl = document.getElementById("studyChunkModalSub");
  const bodyEl = document.getElementById("studyChunkModalBody");
  const ft = String(file.file_type || "").toLowerCase();
  const isInlinePreviewable = Boolean(file.has_original) && (ft === "pdf" || ft === "image");
  const rawUrl = apiUrl(`/api/study/library/raw?file_id=${encodeURIComponent(file.id)}`);

  if (titleEl) titleEl.textContent = `${file.file_name}`;
  if (subEl) subEl.textContent = `${formatFileTypeLabel(file.file_type, file.file_name)} · 共 ${file.chunk_count || 0} 个切片`;
  if (bodyEl) bodyEl.innerHTML = '<div style="padding:20px;color:var(--muted);text-align:center;">正在加载预览与切片...</div>';
  studyChunkModal.showModal();

  let chunks = [];
  try {
    const res = await requestJson(`/api/study/library/chunks?file_id=${encodeURIComponent(file.id)}`);
    if (res?.ok) chunks = res.chunks || [];
  } catch (err) {
    if (!isInlinePreviewable && bodyEl) {
      bodyEl.innerHTML = `<div style="padding:20px;color:#e05252;">加载失败：${escapeHtml(err.message)}</div>`;
      return;
    }
  }
  if (!bodyEl) return;

  const renderModalMode = (mode) => {
    bodyEl.innerHTML = "";
    if (file.has_original) {
      const toolbar = document.createElement("div");
      toolbar.className = "lib-modal-toolbar";
      toolbar.innerHTML = `
        <div class="lib-modal-tabs">
          ${isInlinePreviewable ? `<button type="button" class="lib-modal-tab ${mode === "raw" ? "is-active" : ""}" data-mode="raw">原文件预览</button>` : ""}
          <button type="button" class="lib-modal-tab ${mode === "chunks" ? "is-active" : ""}" data-mode="chunks">切片与主题词 (${chunks.length})</button>
        </div>
        <a class="lib-modal-open-link" href="${rawUrl}" target="_blank" rel="noopener">新窗口打开原文件 ↗</a>
      `;
      toolbar.querySelectorAll("[data-mode]").forEach((btn) => {
        btn.addEventListener("click", () => renderModalMode(btn.dataset.mode));
      });
      bodyEl.appendChild(toolbar);
    }

    if (mode === "raw" && isInlinePreviewable) {
      const wrap = document.createElement("div");
      wrap.className = "lib-raw-preview-wrap";
      if (ft === "pdf") {
        wrap.innerHTML = `<iframe class="lib-raw-iframe" src="${rawUrl}" title="${escapeHtml(file.file_name)}"></iframe>`;
      } else {
        wrap.innerHTML = `<img class="lib-raw-img" src="${rawUrl}" alt="${escapeHtml(file.file_name)}" />`;
      }
      bodyEl.appendChild(wrap);
      return;
    }

    if (!chunks.length) {
      const empty = document.createElement("div");
      empty.style.cssText = "padding:20px;color:var(--muted);text-align:center;";
      empty.textContent = "该资料暂无文本切片。";
      bodyEl.appendChild(empty);
      return;
    }
    chunks.forEach((ch) => {
      const card = document.createElement("div");
      card.className = "study-chunk-list-card";
      card.innerHTML = `
        <div class="study-chunk-list-head">
          <strong>${escapeHtml(ch.location || `片段 ${ch.chunk_index + 1}`)}${ch.section_title ? ` · ${escapeHtml(ch.section_title)}` : ""}</strong>
          ${file.linked ? '<button type="button" class="study-lib-btn btn-ask-this">学习此切片</button>' : ""}
        </div>
        ${renderTopicChipsHtml(ch.topics, 6)}
        <div class="study-chunk-list-text">${escapeHtml((ch.content || "").slice(0, 320))}${(ch.content || "").length > 320 ? "..." : ""}</div>
      `;
      const askBtn = card.querySelector(".btn-ask-this");
      if (askBtn) {
        askBtn.addEventListener("click", () => {
          studyChunkModal.close();
          askAboutStudyChunk({ ...ch, chunk_id: ch.id, doc_name: file.file_name });
        });
      }
      bodyEl.appendChild(card);
    });
  };

  renderModalMode(isInlinePreviewable ? "raw" : "chunks");
}

const studyFilesToggleBtn = document.getElementById("studyFilesToggle");
const studyFilesDrawer = document.getElementById("studyFilesDrawer");
const studyFilesCloseBtn = document.getElementById("studyFilesCloseBtn");
if (studyFilesToggleBtn && studyFilesDrawer) {
  const closeStudyFilesPopup = () => {
    studyFilesDrawer.hidden = true;
    studyFilesToggleBtn.setAttribute("aria-expanded", "false");
  };
  studyFilesToggleBtn.addEventListener("click", () => {
    const nextHidden = !studyFilesDrawer.hidden;
    studyFilesDrawer.hidden = nextHidden;
    studyFilesToggleBtn.setAttribute("aria-expanded", String(!nextHidden));
  });
  studyFilesCloseBtn?.addEventListener("click", closeStudyFilesPopup);
  studyFilesDrawer.addEventListener("click", (ev) => {
    if (ev.target === studyFilesDrawer) closeStudyFilesPopup();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !studyFilesDrawer.hidden) closeStudyFilesPopup();
  });
}
const studyFilesFilterLinkedBtn = document.getElementById("studyFilesFilterLinkedBtn");
if (studyFilesFilterLinkedBtn) {
  studyFilesFilterLinkedBtn.addEventListener("click", () => {
    studyFilterLinkedOnly = !studyFilterLinkedOnly;
    studyFilesFilterLinkedBtn.setAttribute("aria-pressed", String(studyFilterLinkedOnly));
    studyFilesFilterLinkedBtn.classList.toggle("is-active", studyFilterLinkedOnly);
    renderStudyFilesList();
  });
}
const studyLibraryUploadBtn = document.getElementById("studyLibraryUploadBtn");
const studyLibraryUploadInput = document.getElementById("studyLibraryUploadInput");
if (studyLibraryUploadBtn && studyLibraryUploadInput) {
  studyLibraryUploadBtn.addEventListener("click", () => studyLibraryUploadInput.click());
  studyLibraryUploadInput.addEventListener("change", async () => {
    await uploadFilesToStudyLibrary(studyLibraryUploadInput.files || []);
    studyLibraryUploadInput.value = "";
  });
}
const studyGoLibraryBtn = document.getElementById("studyGoLibraryBtn");
if (studyGoLibraryBtn) {
  studyGoLibraryBtn.addEventListener("click", () => setView("library"));
}
const libraryFilterBar = document.getElementById("libraryFilterBar");
if (libraryFilterBar) {
  libraryFilterBar.addEventListener("click", (ev) => {
    const pill = ev.target.closest("[data-lib-filter]");
    if (!pill) return;
    libraryTypeFilter = pill.dataset.libFilter || "all";
    libraryFilterBar.querySelectorAll("[data-lib-filter]").forEach((btn) => {
      btn.classList.toggle("is-active", btn === pill);
    });
    renderLibraryView();
  });
}

function hydrateStudyCitationsAndPanels(messageItem, ragMeta, { animate = false } = {}) {
  if (!messageItem || !ragMeta || !ragMeta.grounded) return;
  const contentWrap = messageItem.querySelector(".message-content");
  const bubble = messageItem.querySelector(".md-bubble");
  if (!contentWrap || !bubble) return;

  const sources = Array.isArray(ragMeta.sources) ? ragMeta.sources : [];
  const citeMap = {};
  sources.forEach((s) => {
    if (s.cite_id) citeMap[s.cite_id] = s;
  });

  const walker = document.createTreeWalker(bubble, NodeFilter.SHOW_TEXT);
  const textNodes = [];
  let node;
  while ((node = walker.nextNode())) {
    if (!node.parentElement) continue;
    if (node.parentElement.closest("code, pre, script, style, .cite-pill")) continue;
    if (/\[S\d+\]/.test(node.nodeValue || "")) textNodes.push(node);
  }
  textNodes.forEach((tn) => {
    const parts = (tn.nodeValue || "").split(/(\[S\d+\])/g);
    const frag = document.createDocumentFragment();
    parts.forEach((part) => {
      const m = part.match(/^\[(S\d+)\]$/);
      if (m && citeMap[m[1]]) {
        const src = citeMap[m[1]];
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cite-pill";
        btn.textContent = `[${m[1]}]`;
        btn.title = `点击查看来源：${src.doc_name} · ${src.location}`;
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          openChunkPreviewModal(src);
        });
        frag.appendChild(btn);
      } else {
        frag.appendChild(document.createTextNode(part));
      }
    });
    tn.parentNode.replaceChild(frag, tn);
  });

  if (ragMeta.abstained) {
    bubble.classList.add("is-abstained");
  }

  contentWrap.querySelectorAll(".study-rag-panel").forEach((el) => el.remove());

  const panel = document.createElement("div");
  panel.className = `study-rag-panel${animate ? " is-stream-revealed" : ""}`;

  const statusStrip = document.createElement("div");
  statusStrip.className = `rag-status-strip${ragMeta.abstained ? " is-abstained" : ""}`;
  const maxScore = Number(ragMeta.max_score || 0);
  const thVal = Number(ragMeta.threshold || 0.22);
  const scoreStr = maxScore.toFixed(3);
  const thStr = thVal.toFixed(2);
  const abstainedByThreshold = Boolean(ragMeta.abstained) && maxScore < thVal;
  const badgeText = !ragMeta.abstained
    ? "已溯源作答"
    : (abstainedByThreshold ? "诚实拒答 · 检索相关度不足" : "诚实拒答 · 语义校验无直接依据");
  const detailText = !ragMeta.abstained
    ? `最高相关度 <code>${scoreStr}</code>（阈值 <code>${thStr}</code>）`
    : (abstainedByThreshold
        ? `最高相关度 <code>${scoreStr}</code> &lt; 阈值 <code>${thStr}</code>`
        : `最高相关度 <code>${scoreStr}</code>（阈值 <code>${thStr}</code>，已由模型语义校验拦截）`);
  statusStrip.innerHTML = `
    <span class="rag-status-badge">${badgeText}</span>
    <span>${detailText}</span>
    ${ragMeta.citation_warning ? `<span class="rag-warning">${escapeHtml(ragMeta.citation_warning)}</span>` : ""}
  `;
  panel.appendChild(statusStrip);

  if (sources.length > 0) {
    const srcDet = document.createElement("details");
    srcDet.className = "rag-section";
    srcDet.open = true;
    srcDet.innerHTML = `<summary>${
      ragMeta.abstained
        ? (abstainedByThreshold
            ? `最相关的候选切片（共 ${sources.length} 处 · 相关度低于阈值，仅供参考）`
            : `最相关的候选切片（共 ${sources.length} 处 · 语义校验未包含直接答案，仅供参考）`)
        : `引用来源（共 ${sources.length} 处 · 点击查看切片原文）`
    }</summary>`;
    const list = document.createElement("div");
    list.className = "rag-card-list";
    sources.forEach((src, idx) => {
      const card = document.createElement("div");
      card.className = "rag-card";
      card.style.setProperty("--rag-idx", String(idx));
      card.innerHTML = `
        <div class="rag-card-top">
          <span class="rag-card-title">[${escapeHtml(src.cite_id || "S")}] ${escapeHtml(src.doc_name)} · ${escapeHtml(src.location)}</span>
          <span class="rag-card-score">相关度 ${Number(src.score || 0).toFixed(3)}</span>
        </div>
        ${src.section_title ? `<div class="rag-card-sub">${escapeHtml(String(src.section_title).split(/\s{2,}|[\u3000]+/)[0].slice(0, 26))}</div>` : ""}
        ${renderTopicChipsHtml(src.topics, 3)}
      `;
      card.addEventListener("click", () => openChunkPreviewModal(src));
      list.appendChild(card);
    });
    srcDet.appendChild(list);
    panel.appendChild(srcDet);
  }

  const recs = Array.isArray(ragMeta.recommendations) ? ragMeta.recommendations : [];
  if (recs.length > 0 && !ragMeta.abstained) {
    const recDet = document.createElement("details");
    recDet.className = "rag-section";
    recDet.open = true;
    recDet.innerHTML = `<summary>继续学习 · 按主题词选择下一个学习切片</summary>`;
    const list = document.createElement("div");
    list.className = "rag-card-list";
    recs.forEach((rec, idx) => {
      const card = document.createElement("div");
      card.className = "rag-card rag-rec-card";
      card.style.setProperty("--rag-idx", String(sources.length + idx));
      card.innerHTML = `
        <div class="rag-card-top">
          <span class="rag-card-title">${escapeHtml(rec.doc_name)} · ${escapeHtml(rec.location)}</span>
          <span class="rag-reason-badge">${escapeHtml(rec.reason || "推荐学习")}</span>
        </div>
        ${rec.section_title ? `<div class="rag-card-sub">${escapeHtml(String(rec.section_title).split(/\s{2,}|[\u3000]+/)[0].slice(0, 26))}</div>` : ""}
        ${renderTopicChipsHtml(rec.topics, 3)}
        <div class="rag-card-actions">
          <button type="button" class="rag-mini-btn is-primary btn-learn-next">学习此主题</button>
          <button type="button" class="rag-mini-btn btn-view-slice">查看切片</button>
        </div>
      `;
      card.querySelector(".btn-learn-next").addEventListener("click", (ev) => {
        ev.stopPropagation();
        askAboutStudyChunk(rec);
      });
      card.querySelector(".btn-view-slice").addEventListener("click", (ev) => {
        ev.stopPropagation();
        openChunkPreviewModal(rec);
      });
      card.addEventListener("click", () => openChunkPreviewModal(rec));
      list.appendChild(card);
    });
    recDet.appendChild(list);
    panel.appendChild(recDet);
  }

  contentWrap.appendChild(panel);
}

function askAboutStudyChunk(chunk) {
  if (!currentStudySessionId || !chunk) return;
  const docName = chunk.doc_name || chunk.file_name || "学习资料";
  const loc = chunk.location || "";
  const title = chunk.section_title || "";
  const topicsStr = Array.isArray(chunk.topics) && chunk.topics.length ? `（主题词：${chunk.topics.slice(0, 4).join("、")}）` : "";
  const prompt = `请结合《${docName}》${loc}${title ? `「${title}」` : ""}${topicsStr}，详细讲解这一部分的核心知识点。`;
  sendStudyQuestion(prompt, { pinnedChunkId: chunk.chunk_id || chunk.id || "" });
}

let lastRenderedStudySig = "";

async function loadStudyMessages(sessionId) {
  if (!els.studyChatList) return;
  if (!els.studyChatList.children.length) {
    els.studyChatList.innerHTML = '<div style="text-align:center;color:var(--muted);padding:24px;">进入自习室中...</div>';
  }
  try {
    const res = await requestJson(`/api/study/messages?session_id=${encodeURIComponent(sessionId)}`);
    if (!res.ok) return;
    renderStudyMessages(res.messages || [], sessionId);
  } catch (err) {
    els.studyChatList.innerHTML = `<div style="text-align:center;color:#e05252;padding:24px;">加载失败: ${err.message}</div>`;
  }
}

function renderStudyMessages(messages, sessionId = currentStudySessionId) {
  if (!els.studyChatList) return;
  const sig = `${sessionId}:${(messages || []).length}:${(messages || []).map((m) => `${m.role}:${(m.content || "").length}:${m.meta?.abstained ? 1 : 0}:${(m.meta?.recommendations || []).length}`).join("|")}`;
  if (sig === lastRenderedStudySig && els.studyChatList.children.length > 0) {
    return;
  }
  lastRenderedStudySig = sig;
  els.studyChatList.innerHTML = "";
  if (!messages || !messages.length) {
    els.studyChatList.innerHTML = '<div style="text-align:center;color:var(--muted);padding:40px;">自习室已开启！你可以先在右上角「资料库」上传并勾选本自习室要关联的学习资料，然后向云雀提问。</div>';
    return;
  }
  messages.forEach(msg => {
    const isUser = msg.role === "user";
    const item = document.createElement("article");
    item.className = `message ${isUser ? "is-user" : "is-agent"}`;
    item.innerHTML = `
      <div class="message-content">
        <div class="bubble md-bubble">${renderMarkdown(msg.content)}</div>
      </div>
    `;
    els.studyChatList.appendChild(item);
    hydrateHtmlWidgets(item);
    if (!isUser && msg.meta && msg.meta.grounded) {
      hydrateStudyCitationsAndPanels(item, msg.meta);
    }
  });
  els.studyChatList.scrollTop = els.studyChatList.scrollHeight;
}

let studyPendingFiles = [];

function renderStudyPendingFiles() {
  const box = document.getElementById("studyPendingAttachments");
  if (!box) return;
  box.textContent = "";
  box.hidden = !studyPendingFiles.length;
  studyPendingFiles.forEach((item) => {
    const chip = document.createElement("span");
    chip.className = "pending-file";
    const name = document.createElement("span");
    name.textContent = item.name;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `移除 ${item.name}`);
    remove.onclick = () => {
      studyPendingFiles = studyPendingFiles.filter((entry) => entry !== item);
      renderStudyPendingFiles();
    };
    chip.append(name, remove);
    box.append(chip);
  });
}

async function addStudyFiles(fileList) {
  const files = [...fileList].filter(isSupportedClientFile);
  const available = 9 - studyPendingFiles.length;
  if (files.length > available) window.alert("每次最多选择 9 个文件。");
  const additions = [];
  for (const file of files.slice(0, available)) {
    if (file.size > 10 * 1024 * 1024) {
      window.alert(`${file.name} 超过 10 MB`);
      continue;
    }
    additions.push({ name: file.name, type: inferClientMime(file), size: file.size, data: await blobToDataUrl(file) });
  }
  studyPendingFiles.push(...additions);
  renderStudyPendingFiles();
}

const studyAttachmentBtn = document.getElementById("studyAttachmentButton");
const studyAttachmentInput = document.getElementById("studyAttachmentInput");
if (studyAttachmentBtn && studyAttachmentInput) {
  studyAttachmentBtn.addEventListener("click", () => studyAttachmentInput.click());
  studyAttachmentInput.addEventListener("change", async () => {
    await addStudyFiles(studyAttachmentInput.files || []);
    studyAttachmentInput.value = "";
  });
}

async function sendStudyQuestion(rawText, options = {}) {
  const attachmentsToSend = Array.isArray(options.attachments) ? options.attachments : [];
  const pinnedChunkId = String(options.pinnedChunkId || "").trim();
  if ((!rawText && !attachmentsToSend.length) || !currentStudySessionId) return;

  const displayText = rawText || "请帮我解析上传的文件或图片内容，并结合当前学习主题辅导我。";
  const displayWithBadges = attachmentsToSend.length
    ? `${displayText}\n\n${attachmentsToSend.map((f) => `[附件: ${f.name}]`).join(" ")}`
    : displayText;

  lastRenderedStudySig = "";
  const userItem = document.createElement("article");
  userItem.className = "message is-user";
  userItem.innerHTML = `<div class="message-content"><div class="bubble md-bubble">${renderMarkdown(displayWithBadges)}</div></div>`;
  els.studyChatList.appendChild(userItem);

  const typingItem = document.createElement("article");
  typingItem.className = "message is-agent";
  typingItem.innerHTML = `<div class="message-content"><div class="bubble" style="color:var(--muted);">云雀正在检索关联资料并整理溯源解答……</div></div>`;
  els.studyChatList.appendChild(typingItem);
  els.studyChatList.scrollTop = els.studyChatList.scrollHeight;

  let streamText = "";
  const replyBubble = typingItem.querySelector(".bubble");
  const ensureStudyBubble = () => {
    replyBubble.style.color = "";
    replyBubble.classList.add("md-bubble", "is-streaming");
    return replyBubble;
  };
  const studyStreamer = createSmoothBubbleStreamer({
    getBubble: ensureStudyBubble,
    scrollEl: els.studyChatList,
  });

  try {
    const studyReqBody = {
      session_id: currentStudySessionId,
      content: rawText,
      attachments: attachmentsToSend,
      pinned_chunk_id: pinnedChunkId,
    };
    let donePayload = null;
    try {
      donePayload = await consumeSseStream("/api/study/chat/stream", studyReqBody, {
        onMeta: (meta) => {
          if (Array.isArray(meta.library_files)) renderStudyFilesList(meta.library_files);
        },
        onDelta: (delta) => {
          if (!delta) return;
          streamText += delta;
          studyStreamer.push(delta);
        },
      });
    } catch (streamErr) {
      if (streamErr?.status !== 404) throw streamErr;
      donePayload = await requestJson("/api/study/chat", {
        method: "POST",
        body: JSON.stringify(studyReqBody),
      });
    }
    const finalReply = donePayload?.reply || streamText;
    if (finalReply) {
      await studyStreamer.finish(finalReply);
      replyBubble.style.color = "";
      replyBubble.classList.remove("is-streaming");
      replyBubble.classList.add("md-bubble", "is-stream-done");
      replyBubble.innerHTML = renderMarkdown(finalReply);
      hydrateHtmlWidgets(replyBubble);
      if (donePayload?.rag_meta && donePayload.rag_meta.grounded) {
        hydrateStudyCitationsAndPanels(typingItem, donePayload.rag_meta, { animate: true });
      }
      if (Array.isArray(donePayload?.library_files)) renderStudyFilesList(donePayload.library_files);
    } else {
      studyStreamer.stop();
      replyBubble.textContent = "解答遇到一点问题，请重试~";
    }
  } catch (err) {
    studyStreamer.stop();
    replyBubble.textContent = `回答失败: ${err.message}`;
  }
  els.studyChatList.scrollTop = els.studyChatList.scrollHeight;
}

async function handleStudySubmit(e) {
  e.preventDefault();
  const rawText = (els.studyMessageInput?.value || "").trim();
  const attachmentsToSend = [...studyPendingFiles];
  if ((!rawText && !attachmentsToSend.length) || !currentStudySessionId) return;

  els.studyMessageInput.value = "";
  studyPendingFiles = [];
  renderStudyPendingFiles();
  await sendStudyQuestion(rawText, { attachments: attachmentsToSend });
}

async function handleCreateStudySession(e) {
  e.preventDefault();
  const subject = (els.newStudySubjectInput?.value || "").trim();
  if (!subject) {
    alert("请输入自习学科科目！");
    els.newStudySubjectInput?.focus();
    return;
  }
  const topic = (els.newStudyTopicInput?.value || "").trim() || `${subject}重点自习`;
  const seed = (els.newStudySeedInput?.value || "").trim();

  try {
    const res = await requestJson("/api/study/sessions", {
      method: "POST",
      body: JSON.stringify({ subject, title: topic, prompt_seed: seed }),
    });
    if (res.ok && res.session) {
      if (els.newStudySessionModal) els.newStudySessionModal.hidden = true;
      if (els.newStudySessionForm) els.newStudySessionForm.reset();
      showToastMessage(`已开启自习室【${topic}】`);
      await loadStudySessions(res.session.id);
    }
  } catch (err) {
    alert("创建自习室失败: " + err.message);
  }
}

window.openStudySession = function(sessionId) {
  setView("study");
  loadStudySessions(sessionId);
};

/* ============== 资料库内置分栏阅读器 + 关联规则无向知识图谱 ============== */
let libraryActiveMode = "cards";
let libraryReaderActiveFile = null;
let libraryReaderActiveTab = "read";
let libraryReaderChunksCache = new Map();
let libraryGraphData = null;
let libraryGraphSelectedNode = null;

function setLibraryMode(mode) {
  libraryActiveMode = mode === "graph" ? "graph" : "cards";
  const grid = document.getElementById("libraryCardsGrid");
  const graphShell = document.getElementById("libraryGraphShell");
  const filterBar = document.getElementById("libraryFilterBar");
  document.querySelectorAll("#libraryModeSwitch .lib-mode-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.libMode === libraryActiveMode);
  });
  els.appShell?.classList.toggle("is-library-graph", state.activeView === "library" && libraryActiveMode === "graph");
  if (grid) grid.hidden = libraryActiveMode !== "cards";
  if (filterBar) filterBar.hidden = libraryActiveMode !== "cards";
  if (graphShell) graphShell.hidden = libraryActiveMode !== "graph";
  if (libraryActiveMode === "graph") {
    loadLibraryKnowledgeGraph();
  }
}

function closeLibraryReader() {
  const header = document.getElementById("libraryHeader");
  const grid = document.getElementById("libraryCardsGrid");
  const graphShell = document.getElementById("libraryGraphShell");
  const readerShell = document.getElementById("libraryReaderShell");
  const panel = document.getElementById("libraryPanel");
  libraryReaderActiveFile = null;
  if (panel) panel.classList.remove("is-reader-open");
  if (readerShell) readerShell.hidden = true;
  if (header) header.hidden = false;
  if (grid) grid.hidden = libraryActiveMode !== "cards";
  if (graphShell) graphShell.hidden = libraryActiveMode !== "graph";
}

async function openLibraryReader(file) {
  if (!file) return;
  const header = document.getElementById("libraryHeader");
  const grid = document.getElementById("libraryCardsGrid");
  const graphShell = document.getElementById("libraryGraphShell");
  const readerShell = document.getElementById("libraryReaderShell");
  const panel = document.getElementById("libraryPanel");
  if (!readerShell) return;

  libraryReaderActiveFile = file;
  libraryReaderActiveTab = "read";
  if (panel) panel.classList.add("is-reader-open");
  if (header) header.hidden = true;
  if (grid) grid.hidden = true;
  if (graphShell) graphShell.hidden = true;
  readerShell.hidden = false;

  renderLibraryReaderSidebar();
  await renderLibraryReaderMain();
}

function renderLibraryReaderSidebar() {
  const listEl = document.getElementById("libraryReaderFileList");
  if (!listEl) return;
  listEl.innerHTML = "";
  (studyLibraryFiles || []).forEach((f) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `lib-reader-file-item${libraryReaderActiveFile?.id === f.id ? " is-active" : ""}`;
    btn.innerHTML = `
      <span class="lib-reader-file-name">${escapeHtml(f.file_name)}</span>
      <span class="lib-reader-file-type">${escapeHtml(formatFileTypeLabel(f.file_type, f.file_name))}</span>
    `;
    btn.addEventListener("click", async () => {
      libraryReaderActiveFile = f;
      renderLibraryReaderSidebar();
      await renderLibraryReaderMain();
    });
    listEl.appendChild(btn);
  });
}

async function renderFileContentInto(file, bodyEl, tab = "read") {
  if (!file || !bodyEl) return;
  const ft = String(file.file_type || "").toLowerCase();
  const rawUrl = apiUrl(`/api/study/library/raw?file_id=${encodeURIComponent(file.id)}`);

  if (tab === "read" && file.has_original && ft === "pdf") {
    bodyEl.innerHTML = `<iframe class="lib-reader-iframe" src="${rawUrl}" title="${escapeHtml(file.file_name)}"></iframe>`;
    return;
  }
  if (tab === "read" && file.has_original && (ft === "pptx" || ft === "docx" || ft === "xlsx")) {
    const previewUrl = apiUrl(`/api/study/library/preview/${encodeURIComponent(file.id)}/Preview.html`);
    bodyEl.innerHTML = `<iframe class="lib-reader-iframe" src="${previewUrl}" title="${escapeHtml(file.file_name)}"></iframe>`;
    return;
  }
  if (tab === "read" && file.has_original && ft === "image") {
    bodyEl.innerHTML = `<div class="lib-reader-img-wrap"><img class="lib-reader-img" src="${rawUrl}" alt="${escapeHtml(file.file_name)}" /></div>`;
    return;
  }

  bodyEl.innerHTML = '<div class="lib-reader-loading">正在加载文档内容…</div>';
  let chunks = libraryReaderChunksCache.get(file.id);
  if (!chunks) {
    try {
      const res = await requestJson(`/api/study/library/chunks?file_id=${encodeURIComponent(file.id)}`);
      chunks = res?.ok ? (res.chunks || []) : [];
      libraryReaderChunksCache.set(file.id, chunks);
    } catch (err) {
      bodyEl.innerHTML = `<div class="lib-reader-loading" style="color:#c53030;">加载失败：${escapeHtml(err.message)}</div>`;
      return;
    }
  }

  if (!chunks.length) {
    bodyEl.innerHTML = '<div class="lib-reader-loading">该文档暂无可展示的文本内容。</div>';
    return;
  }

  bodyEl.innerHTML = "";
  const docWrap = document.createElement("div");
  docWrap.className = tab === "read" ? "lib-reader-doc-flow" : "lib-reader-chunks-flow";
  chunks.forEach((ch) => {
    const sec = document.createElement("article");
    sec.className = "lib-reader-page-card";
    const heading = String(ch.section_title || "").split(/\s{2,}|[\u3000]+/)[0].slice(0, 32);
    sec.innerHTML = `
      <header class="lib-reader-page-head">
        <strong>${escapeHtml(ch.location || `第 ${ch.chunk_index + 1} 节`)}${heading ? ` · ${escapeHtml(heading)}` : ""}</strong>
      </header>
      ${tab === "chunks" ? renderTopicChipsHtml(ch.topics, 5) : ""}
      <div class="lib-reader-page-content">${escapeHtml(ch.content || "")}</div>
    `;
    docWrap.appendChild(sec);
  });
  bodyEl.appendChild(docWrap);
}

async function renderLibraryReaderMain() {
  const file = libraryReaderActiveFile;
  const titleEl = document.getElementById("libraryReaderTitle");
  const subEl = document.getElementById("libraryReaderSub");
  const bodyEl = document.getElementById("libraryReaderBody");
  if (!file || !bodyEl) return;

  if (titleEl) titleEl.textContent = file.file_name || "文档阅读";
  if (subEl) subEl.textContent = `${formatFileTypeLabel(file.file_type, file.file_name)} · ${file.chunk_count || 0} 个切片`;
  document.querySelectorAll("#libraryReaderTabs .lib-reader-tab").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.readerTab === libraryReaderActiveTab);
  });
  await renderFileContentInto(file, bodyEl, libraryReaderActiveTab);
}

async function loadLibraryKnowledgeGraph() {
  const statsEl = document.getElementById("libraryGraphStats");
  const svgEl = document.getElementById("libraryGraphSvg");
  const cardEl = document.getElementById("libraryGraphNodeCard");
  if (!svgEl) return;
  if (cardEl) cardEl.hidden = true;
  if (statsEl) statsEl.textContent = "正在基于关联规则挖掘知识图谱…";

  try {
    const res = await requestJson("/api/study/library/graph");
    if (!res?.ok) throw new Error(res?.error || "图谱构建失败");
    libraryGraphData = res;
    const st = res.stats || {};
    if (!res.nodes?.length) {
      if (statsEl) statsEl.textContent = "资料库暂无足够切片，上传资料后即可自动挖掘关联规则知识图谱。";
      svgEl.innerHTML = "";
      return;
    }
    if (statsEl) {
      statsEl.textContent = `关联规则挖掘：${st.num_chunks || 0} 个切片 · ${st.num_rules || 0} 条规则 · ${st.num_nodes || 0} 个概念节点 · ${st.num_edges || 0} 条无向边（点击节点查看详情并提问）`;
    }
    renderKnowledgeGraphSvg(res.nodes, res.edges || []);
  } catch (err) {
    if (statsEl) statsEl.textContent = `图谱加载失败：${err.message}`;
  }
}

function renderKnowledgeGraphSvg(nodes, edges) {
  const svg = document.getElementById("libraryGraphSvg");
  if (!svg) return;
  const W = 960;
  const H = 600;
  const cx = W / 2;
  const cy = H / 2;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  // 紧凑小圆点 + 充裕间距的力导向布局
  const simNodes = nodes.map((n, i) => {
    const angle = (2 * Math.PI * i) / Math.max(1, nodes.length);
    const radius = Math.min(W, H) * 0.36;
    return {
      ...n,
      x: cx + Math.cos(angle) * radius,
      y: cy + Math.sin(angle) * radius,
      vx: 0,
      vy: 0,
      r: Math.max(6, Math.min(11, 5.5 + Math.sqrt(n.freq || 1) * 1.4)),
    };
  });
  const byId = new Map(simNodes.map((n) => [n.id, n]));

  for (let step = 0; step < 120; step++) {
    for (let i = 0; i < simNodes.length; i++) {
      for (let j = i + 1; j < simNodes.length; j++) {
        const a = simNodes[i];
        const b = simNodes[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        const rep = 7600 / (dist * dist);
        const fx = (dx / dist) * rep;
        const fy = (dy / dist) * rep;
        a.vx -= fx; a.vy -= fy;
        b.vx += fx; b.vy += fy;
      }
    }
    for (const e of edges) {
      const a = byId.get(e.source);
      const b = byId.get(e.target);
      if (!a || !b) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.hypot(dx, dy) || 1;
      const targetDist = 148;
      const pull = (dist - targetDist) * 0.024;
      const fx = (dx / dist) * pull;
      const fy = (dy / dist) * pull;
      a.vx += fx; a.vy += fy;
      b.vx -= fx; b.vy -= fy;
    }
    for (const n of simNodes) {
      n.vx = (n.vx + (cx - n.x) * 0.01) * 0.82;
      n.vy = (n.vy + (cy - n.y) * 0.01) * 0.82;
      n.x = Math.max(64, Math.min(W - 64, n.x + n.vx));
      n.y = Math.max(48, Math.min(H - 54, n.y + n.vy));
    }
  }

  const ns = "http://www.w3.org/2000/svg";
  svg.innerHTML = "";
  const viewport = document.createElementNS(ns, "g");
  viewport.setAttribute("class", "kg-viewport");
  const edgeGroup = document.createElementNS(ns, "g");
  const nodeGroup = document.createElementNS(ns, "g");
  viewport.appendChild(edgeGroup);
  viewport.appendChild(nodeGroup);
  svg.appendChild(viewport);

  // 缩放和平移状态
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  const applyTransform = () => {
    viewport.setAttribute("transform", `translate(${panX.toFixed(1)}, ${panY.toFixed(1)}) scale(${zoom.toFixed(3)})`);
  };
  applyTransform();

  // 缩放工具条（+ / - / 重置）
  const wrap = svg.parentElement;
  if (wrap) {
    wrap.querySelector(".kg-zoom-controls")?.remove();
    const ctrl = document.createElement("div");
    ctrl.className = "kg-zoom-controls";
    ctrl.innerHTML = `
      <button type="button" data-kg-zoom="in" title="放大">+</button>
      <button type="button" data-kg-zoom="out" title="缩小">−</button>
      <button type="button" data-kg-zoom="reset" title="重置视图">重置</button>
    `;
    ctrl.addEventListener("click", (ev) => {
      const action = ev.target?.dataset?.kgZoom;
      if (action === "in") zoom = Math.min(3.2, zoom * 1.2);
      else if (action === "out") zoom = Math.max(0.45, zoom / 1.2);
      else if (action === "reset") { zoom = 1; panX = 0; panY = 0; }
      applyTransform();
    });
    wrap.appendChild(ctrl);
  }

  // 鼠标滚轮缩放 + 拖拽画布平移
  svg.onwheel = (ev) => {
    ev.preventDefault();
    const factor = ev.deltaY < 0 ? 1.12 : 1 / 1.12;
    zoom = Math.max(0.45, Math.min(3.2, zoom * factor));
    applyTransform();
  };
  let dragging = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let pointerOriginX = 0;
  let pointerOriginY = 0;
  svg.onpointerdown = (ev) => {
    if (ev.target.closest?.(".kg-node") || ev.target.closest?.(".kg-zoom-controls")) return;
    dragging = true;
    pointerOriginX = ev.clientX;
    pointerOriginY = ev.clientY;
    dragStartX = ev.clientX - panX;
    dragStartY = ev.clientY - panY;
    svg.setPointerCapture?.(ev.pointerId);
  };
  svg.onpointermove = (ev) => {
    if (!dragging) return;
    panX = ev.clientX - dragStartX;
    panY = ev.clientY - dragStartY;
    applyTransform();
  };
  svg.onpointerup = (ev) => {
    if (dragging) {
      const moved = Math.hypot(ev.clientX - pointerOriginX, ev.clientY - pointerOriginY);
      if (moved < 5 && !ev.target.closest?.(".kg-node") && !ev.target.closest?.(".kg-zoom-controls")) {
        clearGraphSelection();
      }
    }
    dragging = false;
  };
  svg.onpointercancel = () => { dragging = false; };

  const edgeEls = [];
  edges.forEach((e) => {
    const a = byId.get(e.source);
    const b = byId.get(e.target);
    if (!a || !b) return;
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", a.x.toFixed(1));
    line.setAttribute("y1", a.y.toFixed(1));
    line.setAttribute("x2", b.x.toFixed(1));
    line.setAttribute("y2", b.y.toFixed(1));
    line.setAttribute("class", "kg-edge");
    line.setAttribute("stroke-width", String(Math.min(2.6, 0.9 + (e.lift || 1) * 0.35)));
    line.dataset.source = e.source;
    line.dataset.target = e.target;
    edgeGroup.appendChild(line);
    edgeEls.push(line);
  });

  const nodeEls = [];
  simNodes.forEach((n) => {
    const g = document.createElementNS(ns, "g");
    g.setAttribute("class", "kg-node");
    g.setAttribute("transform", `translate(${n.x.toFixed(1)}, ${n.y.toFixed(1)})`);
    g.dataset.nodeId = n.id;

    const circle = document.createElementNS(ns, "circle");
    circle.setAttribute("r", String(n.r));
    g.appendChild(circle);

    const text = document.createElementNS(ns, "text");
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("y", String(n.r + 13));
    text.textContent = n.label;
    g.appendChild(text);

    g.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const neighbors = new Set([n.id]);
      edgeEls.forEach((line) => {
        const hit = line.dataset.source === n.id || line.dataset.target === n.id;
        line.classList.toggle("is-highlighted", hit);
        line.classList.toggle("is-dimmed", !hit);
        if (hit) {
          neighbors.add(line.dataset.source);
          neighbors.add(line.dataset.target);
        }
      });
      nodeEls.forEach((el) => {
        el.classList.toggle("is-selected", el === g);
        el.classList.toggle("is-dimmed", !neighbors.has(el.dataset.nodeId));
      });
      openGraphNodeCard(n);
    });
    nodeGroup.appendChild(g);
    nodeEls.push(g);
  });
}

function clearGraphSelection() {
  libraryGraphSelectedNode = null;
  const cardEl = document.getElementById("libraryGraphNodeCard");
  if (cardEl) cardEl.hidden = true;
  document.querySelectorAll("#libraryGraphSvg .kg-node").forEach((el) => {
    el.classList.remove("is-selected", "is-dimmed");
  });
  document.querySelectorAll("#libraryGraphSvg .kg-edge").forEach((el) => {
    el.classList.remove("is-highlighted", "is-dimmed");
  });
}

function openGraphNodeCard(node) {
  libraryGraphSelectedNode = node;
  const cardEl = document.getElementById("libraryGraphNodeCard");
  const titleEl = document.getElementById("graphNodeTitle");
  const metaEl = document.getElementById("graphNodeMeta");
  const chunksEl = document.getElementById("graphNodeChunks");
  const ansEl = document.getElementById("graphNodeAnswer");
  const inputEl = document.getElementById("graphNodeAskInput");
  if (!cardEl) return;

  if (titleEl) titleEl.textContent = node.label;
  if (metaEl) metaEl.textContent = `出现 ${node.freq || 1} 个切片 · 关联 ${node.degree || 0} 个概念`;
  if (ansEl) { ansEl.hidden = true; ansEl.innerHTML = ""; }
  if (inputEl) inputEl.value = "";

  if (chunksEl) {
    chunksEl.innerHTML = "";
    const topChunks = node.top_chunks || [];
    if (!topChunks.length) {
      chunksEl.innerHTML = '<div class="graph-chunk-empty">暂无关联切片</div>';
    } else {
      topChunks.forEach((ch) => {
        const div = document.createElement("div");
        div.className = "graph-chunk-item";
        const shortTitle = String(ch.section_title || "").split(/\s{2,}|[\u3000]+/)[0].slice(0, 26);
        div.innerHTML = `
          <div class="graph-chunk-head">
            <strong>${escapeHtml(ch.doc_name)} · ${escapeHtml(ch.location)}</strong>
          </div>
          ${shortTitle ? `<div class="graph-chunk-sub">${escapeHtml(shortTitle)}</div>` : ""}
        `;
        chunksEl.appendChild(div);
      });
    }
  }
  cardEl.hidden = false;
}

function initLibraryReaderAndGraph() {
  const modeSwitch = document.getElementById("libraryModeSwitch");
  if (modeSwitch && !modeSwitch.dataset.boundMode) {
    modeSwitch.dataset.boundMode = "1";
    modeSwitch.querySelectorAll(".lib-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => setLibraryMode(btn.dataset.libMode));
    });
  }
  const closeBtn = document.getElementById("libraryReaderCloseBtn");
  if (closeBtn && !closeBtn.dataset.boundClose) {
    closeBtn.dataset.boundClose = "1";
    closeBtn.addEventListener("click", closeLibraryReader);
  }
  const readerTabs = document.getElementById("libraryReaderTabs");
  if (readerTabs && !readerTabs.dataset.boundTabs) {
    readerTabs.dataset.boundTabs = "1";
    readerTabs.querySelectorAll(".lib-reader-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        libraryReaderActiveTab = btn.dataset.readerTab;
        renderLibraryReaderMain();
      });
    });
  }
  const nodeClose = document.getElementById("graphNodeCloseBtn");
  if (nodeClose && !nodeClose.dataset.boundClose) {
    nodeClose.dataset.boundClose = "1";
    nodeClose.addEventListener("click", clearGraphSelection);
  }
  const askForm = document.getElementById("graphNodeAskForm");
  if (askForm && !askForm.dataset.boundAsk) {
    askForm.dataset.boundAsk = "1";
    askForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const node = libraryGraphSelectedNode;
      const inputEl = document.getElementById("graphNodeAskInput");
      const ansEl = document.getElementById("graphNodeAnswer");
      const submitBtn = document.getElementById("graphNodeAskSubmit");
      const q = (inputEl?.value || "").trim();
      if (!node || !q || !ansEl) return;
      inputEl.value = "";
      const chunkIds = (node.top_chunks || []).map((c) => c.chunk_id).filter(Boolean);
      ansEl.hidden = false;

      const userMsg = document.createElement("div");
      userMsg.className = "graph-qa-msg is-user";
      userMsg.innerHTML = `<div class="graph-qa-bubble">${escapeHtml(q)}</div>`;
      ansEl.appendChild(userMsg);

      const agentMsg = document.createElement("div");
      agentMsg.className = "graph-qa-msg is-agent";
      agentMsg.innerHTML = `<div class="graph-qa-bubble is-loading">云雀正在结合该节点关联切片回答…</div>`;
      ansEl.appendChild(agentMsg);

      const scrollBox = ansEl.parentElement;
      if (scrollBox) scrollBox.scrollTop = scrollBox.scrollHeight;

      if (submitBtn) submitBtn.disabled = true;
      try {
        const res = await requestJson("/api/study/library/graph/ask", {
          method: "POST",
          body: JSON.stringify({ node_label: node.label, question: q, chunk_ids: chunkIds }),
        });
        if (!res?.ok) throw new Error(res?.error || "回答失败");
        agentMsg.innerHTML = `<div class="graph-qa-bubble md-bubble">${renderMarkdown(res.answer || "")}</div>`;
      } catch (err) {
        agentMsg.innerHTML = `<div class="graph-qa-bubble is-error">提问失败：${escapeHtml(err.message)}</div>`;
      } finally {
        if (scrollBox) scrollBox.scrollTop = scrollBox.scrollHeight;
        if (submitBtn) submitBtn.disabled = false;
        inputEl?.focus();
      }
    });
  }
}


const LARK_TIME_GREETINGS = {
  morning: [
    "早上好，准备开始一天的学习了吗？",
    "早安呀，新的一天我们慢慢来，先定一个小目标吧。",
    "早上好！精神不错的话，要不要先去自习室热热身？",
  ],
  noon: [
    "中午好，记得好好吃午饭、休息一会儿再继续哦。",
    "午间时间到啦，劳逸结合效率才会更高。",
    "中午好呀，上午的进度怎么样？可以去自习室梳理一下。",
  ],
  afternoon: [
    "下午好，要一起推进今天的学习任务吗？",
    "午后容易犯困，喝口水，我陪你把重点过一遍吧。",
    "下午好呀，有想问的问题随时去自习室找我。",
  ],
  evening: [
    "晚上好，今天辛苦啦，要不要一起复盘一下今天的收获？",
    "晚上好呀，去资料库整理一下笔记和知识图谱吧。",
    "傍晚安静下来了，今晚打算复习哪一块呢？",
  ],
  night: [
    "晚上了，该休息啦，别熬夜太久哦。",
    "夜深了，今天就先到这里吧，明天我还在。",
    "已经很晚啦，早点睡个好觉，晚安。",
  ],
};

let larkGreetingSlot = "";
let larkGreetingIndex = 0;

function getLarkTimeSlot(hour = new Date().getHours()) {
  if (hour >= 5 && hour < 11) return "morning";
  if (hour >= 11 && hour < 14) return "noon";
  if (hour >= 14 && hour < 18) return "afternoon";
  if (hour >= 18 && hour < 22) return "evening";
  return "night";
}

function updateLarkGreeting(advance = false, { random = false } = {}) {
  const textEl = document.getElementById("larkGreetingText");
  if (!textEl) return;
  const slot = getLarkTimeSlot();
  const list = LARK_TIME_GREETINGS[slot] || LARK_TIME_GREETINGS.morning;
  const storageKey = `lark.greeting.idx.${slot}`;
  if (slot !== larkGreetingSlot) {
    larkGreetingSlot = slot;
    let stored = -1;
    try {
      const raw = localStorage.getItem(storageKey);
      if (raw !== null) stored = Number.parseInt(raw, 10);
    } catch {}
    larkGreetingIndex = Number.isFinite(stored) && stored >= 0 ? (stored + 1) % list.length : 0;
    try { localStorage.setItem(storageKey, String(larkGreetingIndex)); } catch {}
  } else if (random && list.length > 1) {
    let nextIdx = Math.floor(Math.random() * list.length);
    if (nextIdx === larkGreetingIndex) {
      nextIdx = (larkGreetingIndex + 1 + Math.floor(Math.random() * (list.length - 1))) % list.length;
    }
    larkGreetingIndex = nextIdx;
    try { localStorage.setItem(storageKey, String(larkGreetingIndex)); } catch {}
  } else if (advance) {
    larkGreetingIndex = (larkGreetingIndex + 1) % list.length;
    try { localStorage.setItem(storageKey, String(larkGreetingIndex)); } catch {}
  }
  textEl.textContent = list[larkGreetingIndex];
}

function initLarkGreeting() {
  updateLarkGreeting(false);
  const btn = document.getElementById("larkGreetingBubble");
  if (btn && !btn.dataset.boundGreeting) {
    btn.dataset.boundGreeting = "1";
    btn.addEventListener("click", () => updateLarkGreeting(true));
  }
  let hasVisitedNonHome = false;
  window.addEventListener("yunque:view", (ev) => {
    const targetView = typeof ev?.detail === "string" ? ev.detail : ev?.detail?.view;
    if (targetView === "home") {
      updateLarkGreeting(false, { random: hasVisitedNonHome });
    } else if (targetView) {
      hasVisitedNonHome = true;
    }
  });
}

function setupStudyEvents() {
  [els.sidebarHomeTab, els.sidebarStudyTab, els.sidebarLibraryTab]
    .filter(Boolean)
    .forEach((button) => button.addEventListener("click", () => setView(button.dataset.view)));
  els.mobileSidebarToggle?.addEventListener("click", () => els.appShell.classList.add("is-mobile-menu-open"));
  els.sidebarScrim?.addEventListener("click", () => els.appShell.classList.remove("is-mobile-menu-open"));

  const expandBtn = document.getElementById("studyExpandToggle");
  if (expandBtn) {
    expandBtn.addEventListener("click", () => {
      state.expandedViews.study = !state.expandedViews.study;
      syncExpandedCardState(state.activeView);
    });
  }

  if (els.studyForm) els.studyForm.onsubmit = handleStudySubmit;
  if (els.studyMessageInput) {
    els.studyMessageInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
        event.preventDefault();
        els.studyForm?.requestSubmit();
      }
    });
  }
  if (els.studySessionSelect) {
    els.studySessionSelect.onchange = (e) => selectStudySession(e.target.value);
  }
  const wheelStage = document.getElementById("studyWheelStage");
  if (wheelStage) {
    wheelStage.addEventListener("wheel", (e) => {
      if (!studySessionsList || studySessionsList.length <= 1) return;
      e.preventDefault();
      if (studyWheelLocked) return;
      const curIdx = studySessionsList.findIndex((s) => s.id === currentStudySessionId);
      const nextIdx = e.deltaY > 0
        ? Math.min(studySessionsList.length - 1, (curIdx < 0 ? 0 : curIdx) + 1)
        : Math.max(0, (curIdx < 0 ? 0 : curIdx) - 1);
      if (nextIdx !== curIdx && studySessionsList[nextIdx]) {
        studyWheelLocked = true;
        selectStudySession(studySessionsList[nextIdx].id, studySessionsList[nextIdx]);
        setTimeout(() => { studyWheelLocked = false; }, 160);
      }
    }, { passive: false });
  }
  if (els.newStudySessionBtn) {
    els.newStudySessionBtn.onclick = () => {
      if (els.newStudySessionModal) els.newStudySessionModal.hidden = false;
    };
  }
  if (els.newStudyCancelBtn) {
    els.newStudyCancelBtn.onclick = () => {
      if (els.newStudySessionModal) els.newStudySessionModal.hidden = true;
    };
  }
  if (els.newStudySessionForm) els.newStudySessionForm.onsubmit = handleCreateStudySession;
}

function initialize() {
  setupStudyEvents();
  initLibraryDragAndDrop();
  initLibraryReaderAndGraph();
  initLarkGreeting();
  setView("home");
}

initialize();
