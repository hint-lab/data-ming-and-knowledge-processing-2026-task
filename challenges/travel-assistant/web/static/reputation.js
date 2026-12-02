/* 地点口碑：只渲染服务端返回的分析与来源，不在前端重新算分。 */
(function () {
  "use strict";
  const SCORE_COLOR = (score) => (score >= 70 ? "#3f8f5a" : score >= 55 ? "#b08a2e" : "#b5544a");
  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  }
  async function request(path, method, body) {
    const options = { method: method || "GET", headers: { "Content-Type": "application/json" } };
    if (body !== undefined) options.body = JSON.stringify(body);
    const response = await fetch(path, options);
    let payload = null;
    try { payload = await response.json(); } catch (err) { payload = null; }
    if (!response.ok) {
      const detail = (payload && (payload.detail || payload.reason)) || `HTTP ${response.status}`;
      throw new Error(detail);
    }
    return payload;
  }
  function chip(word, weight, kind) {
    const opacity = 0.55 + Math.min(0.45, (weight || 0.3) * 0.45);
    return `<span class="rep-chip ${kind}" style="opacity:${opacity.toFixed(2)}">${esc(word)}</span>`;
  }
  function aspectBars(aspects) {
    if (!aspects || !aspects.length) return "";
    return `<div class="rep-bars">${aspects.map((item) => `
      <div class="rep-bar-row">
        <span class="rep-bar-name">${esc(item.label)}</span>
        <span class="rep-bar-track"><span class="rep-bar-fill" style="width:${Math.max(3, Math.min(100, item.score))}%;background:${SCORE_COLOR(item.score)}"></span></span>
        <span class="rep-bar-value">${item.score}</span>
        <span class="rep-bar-count">👍${item.positive} 👎${item.negative}</span>
      </div>`).join("")}</div>`;
  }
  function keywordBlock(keywords) {
    const pos = (keywords && keywords.positive) || [];
    const neg = (keywords && keywords.negative) || [];
    if (!pos.length && !neg.length) return "";
    return `<div class="rep-kw">
      ${pos.length ? `<div class="rep-kw-line"><b>好评关键词</b>${pos.map((k) => chip(k.word, k.weight, "pos")).join("")}</div>` : ""}
      ${neg.length ? `<div class="rep-kw-line"><b>差评关键词</b>${neg.map((k) => chip(k.word, k.weight, "neg")).join("")}</div>` : ""}
    </div>`;
  }
  function clusterList(clusters) {
    if (!clusters || !clusters.length) return "";
    return `<div class="rep-clusters"><b>评价主题（聚类）</b>
      ${clusters.map((cluster) => `<span class="rep-cluster ${cluster.polarity}" title="${esc(cluster.aspect_label)}">${esc(cluster.label)} <i>${cluster.size}</i></span>`).join("")}</div>`;
  }
  function sampleList(samples) {
    if (!samples || !samples.length) return "";
    const rows = samples.slice(0, 6).map((sample) => {
      const url = sample.url || "";
      const href = window.LinkUtil ? LinkUtil.href(url) : url;
      const name = sample.title || sample.snippet || url;
      return `<li class="${sample.polarity}">${href ? `<a href="${esc(href)}" target="_blank" rel="noopener">${esc(name)}</a>` : `<span>${esc(name)}</span>`}<em>${esc(sample.snippet || "")}</em><small>${esc(sample.aspect_label || "")} · ${sample.polarity === "negative" ? "差评" : "好评"}</small></li>`;
    }).join("");
    return `<details class="rep-sources"><summary><span class="rep-summary-text">依据（${samples.length} 条来源，可点开原文）</span></summary><ul>${rows}</ul></details>`;
  }
  function stars(value) {
    const filled = Math.max(0, Math.min(5, Number(value) || 0));
    let html = "";
    for (let index = 0; index < 5; index += 1) {
      const width = Math.max(0, Math.min(1, filled - index)) * 100;
      html += `<span class="rep-star"><i>★</i><b style="width:${width}%">★</b></span>`;
    }
    return html;
  }
  function starRow(name, value, tag) {
    const shown = (Number(value) || 0).toFixed(2).replace(/0$/, "").replace(/\.00$/, "");
    return `<div class="rep-starline"><span class="rep-star-label">${esc(name)}</span><span class="rep-stars" title="${shown} / 5">${stars(value)}</span><span class="rep-star-num">${shown}</span><span class="rep-star-tag">${esc(tag || "")}</span></div>`;
  }
  function credibilityBlock(cred) {
    if (!cred) return "";
    const factors = (cred.factors || []).map((item) => `<div class="rep-cred-row"><span class="rep-cred-name">${esc(item.label)}</span><span class="rep-bar-track"><span class="rep-bar-fill" style="width:${Math.max(2, Math.min(100, item.score))}%;background:${SCORE_COLOR(item.score)}"></span></span><span class="rep-bar-value">${item.score}</span><span class="rep-cred-note">${esc(item.note)}</span></div>`).join("");
    return `<details class="rep-cred"><summary><span class="rep-summary-text">可信度 ${cred.score} 分</span></summary><div class="rep-cred-grid">${factors}</div><div class="rep-foot">权重：证据量 30% · 时间跨度 15% · AI 腔/模板化 25% · 诱导好评 15% · 来源多样性 10% · 正负均衡 5%</div></details>`;
  }
  function renderReady(block, env) {
    const rep = env.reputation || {};
    const score = Number(rep.score || 0);
    const cred = rep.credibility || {};
    const aspects = rep.aspects || [];
    const clusters = rep.clusters || [];
    const when = (env.updated_at || "").replace("T", " ").slice(0, 16);
    block.innerHTML = `<div class="rep-head"><div class="rep-starlines">${starRow("综合评分", rep.stars != null ? rep.stars : score / 20, rep.label || "")}${starRow("可信度", cred.stars != null ? cred.stars : (cred.score || 0) / 20, cred.label || "")}</div><span class="rep-meta">${rep.opinions || 0} 条评价 · ${rep.sources || 0} 个来源</span><button class="rep-refresh" title="重新搜索并分析">↻</button></div>${aspectBars(aspects)}${keywordBlock(rep.keywords)}${clusterList(clusters)}${credibilityBlock(cred)}${sampleList(rep.samples)}<div class="rep-foot">口碑分析 · ${esc(rep.engine || "reputation-v1")}${when ? ` · ${esc(when)} 更新` : ""}${env.quota && env.quota.remaining >= 0 ? ` · 今天还可分析 ${env.quota.remaining} 次` : ""}</div>`;
  }
  function renderEmpty(block, env) {
    const reason = env.reason || "还没有做过口碑分析";
    block.innerHTML = `<div class="rep-empty"><span>${esc(reason)}</span><button class="rep-run">口碑分析</button></div><div class="rep-foot">会搜「值得去吗 / 避雷 / 差评 / 不值得 / 排队价格 / 服务收费」六组公开结果，再做方面分类、情感分析、关键词抽取与聚类。</div>`;
  }
  function renderError(block, message) {
    block.innerHTML = `<div class="rep-empty"><span>${esc(message)}</span><button class="rep-run">重试</button></div>`;
  }
  async function load(block, planId, cardId) {
    block.dataset.state = "loading";
    block.innerHTML = `<div class="rep-empty"><span>正在读取口碑结论…</span></div>`;
    try {
      const env = await request(`/api/plans/${encodeURIComponent(planId)}/cards/${encodeURIComponent(cardId)}/reputation`, "GET");
      if (!env || env.ready === false) renderEmpty(block, env || {});
      else renderReady(block, env);
    } catch (err) { renderError(block, err.message || "口碑读取失败了"); }
    wire(block, planId, cardId);
  }
  async function run(block, planId, cardId) {
    block.dataset.state = "loading";
    block.innerHTML = `<div class="rep-empty"><span>正在搜索六组评价并做分类、聚类和打分…</span></div>`;
    try {
      const env = await request(`/api/plans/${encodeURIComponent(planId)}/cards/${encodeURIComponent(cardId)}/reputation`, "POST", { refresh: true });
      if (!env || env.ready === false) renderEmpty(block, env || {});
      else renderReady(block, env);
    } catch (err) { renderError(block, err.message || "口碑分析失败了"); }
    wire(block, planId, cardId);
  }
  function wire(block, planId, cardId) {
    const runBtn = block.querySelector(".rep-run");
    if (runBtn) runBtn.onclick = () => run(block, planId, cardId);
    const refreshBtn = block.querySelector(".rep-refresh");
    if (refreshBtn) refreshBtn.onclick = () => { refreshBtn.disabled = true; run(block, planId, cardId); };
  }
  function mount(host, planId, cardId) {
    if (!host || !planId || !cardId) return;
    const block = document.createElement("div");
    block.className = "rep-block";
    host.appendChild(block);
    load(block, planId, cardId);
  }
  let hoverPanel = null;
  let hoverKey = "";
  let hoverPinned = false;
  let hoverHideTimer = null;

  function hoverOpen() {
    return Boolean(hoverPanel);
  }

  function closeHover() {
    clearTimeout(hoverHideTimer);
    if (hoverPanel) hoverPanel.remove();
    hoverPanel = null;
    hoverKey = "";
    hoverPinned = false;
  }

  function scheduleCloseHover() {
    clearTimeout(hoverHideTimer);
    hoverHideTimer = setTimeout(() => {
      if (!hoverPinned) closeHover();
    }, 180);
  }

  function positionHover(trigger) {
    if (!hoverPanel || !trigger.isConnected) return;
    if (window.matchMedia("(max-width: 980px)").matches) {
      Object.assign(hoverPanel.style, {
        left: "16px", right: "16px", top: "auto", bottom: "76px", width: "auto", maxHeight: "60dvh",
      });
      return;
    }
    const tooltip = trigger.closest(".animal-tooltip-portal");
    const anchor = (tooltip || trigger).getBoundingClientRect();
    const triggerRect = trigger.getBoundingClientRect();
    const width = Math.min(430, window.innerWidth - 16);
    const height = Math.min(560, window.innerHeight - 16);
    const preferredLeft = anchor.right + 12;
    const left = preferredLeft + width <= window.innerWidth - 8
      ? preferredLeft : anchor.left - width - 12;
    const boundedLeft = Math.max(8, Math.min(window.innerWidth - width - 8, left));
    const top = Math.max(8, Math.min(window.innerHeight - height - 8, triggerRect.top - 24));
    Object.assign(hoverPanel.style, {
      left: `${boundedLeft}px`, top: `${top}px`, width: `${width}px`, right: "auto", bottom: "auto", maxHeight: `${height}px`,
    });
  }

  function showHover(trigger, pinned) {
    const planId = trigger.dataset.planId;
    const cardId = trigger.dataset.cardId;
    if (!planId || !cardId || !trigger.isConnected) return;
    const key = `${planId}/${cardId}`;
    if (hoverPanel && key === hoverKey) {
      hoverPinned = hoverPinned || Boolean(pinned);
      clearTimeout(hoverHideTimer);
      return;
    }
    closeHover();
    hoverKey = key;
    hoverPinned = Boolean(pinned);
    hoverPanel = document.createElement("section");
    hoverPanel.className = "rep-hover-panel";
    hoverPanel.setAttribute("role", "dialog");
    hoverPanel.setAttribute("aria-label", trigger.getAttribute("aria-label") || "卡片口碑");
    hoverPanel.innerHTML = '<div class="rep-hover-head"><span class="rep-hover-title">口碑</span><button type="button" class="rep-hover-close" aria-label="关闭口碑">×</button></div><div class="rep-hover-body"></div>';
    document.body.appendChild(hoverPanel);
    hoverPanel.querySelector(".rep-hover-close").onclick = () => closeHover();
    hoverPanel.addEventListener("pointerenter", () => clearTimeout(hoverHideTimer));
    hoverPanel.addEventListener("pointerleave", () => scheduleCloseHover());
    hoverPanel.addEventListener("focusin", () => clearTimeout(hoverHideTimer));
    hoverPanel.addEventListener("focusout", () => scheduleCloseHover());
    hoverPanel.addEventListener("pointerdown", event => event.stopPropagation());
    positionHover(trigger);
    mount(hoverPanel.querySelector(".rep-hover-body"), planId, cardId);
  }

  function reputationTrigger(target) {
    return target && target.closest ? target.closest('[data-reputation-trigger="true"]') : null;
  }

  document.addEventListener("pointerover", event => {
    const trigger = reputationTrigger(event.target);
    if (trigger) showHover(trigger, false);
  });
  document.addEventListener("pointerout", event => {
    const trigger = reputationTrigger(event.target);
    if (trigger && !trigger.contains(event.relatedTarget)) scheduleCloseHover();
  });
  document.addEventListener("focusin", event => {
    const trigger = reputationTrigger(event.target);
    if (trigger) showHover(trigger, false);
  });
  document.addEventListener("focusout", event => {
    const trigger = reputationTrigger(event.target);
    if (trigger) scheduleCloseHover();
  });
  document.addEventListener("click", event => {
    const trigger = reputationTrigger(event.target);
    if (!trigger) return;
    event.preventDefault();
    event.stopPropagation();
    showHover(trigger, true);
  });
  document.addEventListener("pointerdown", event => {
    if (hoverPanel && !hoverPanel.contains(event.target) && !reputationTrigger(event.target)) closeHover();
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && hoverPanel) {
      closeHover();
      event.stopPropagation();
    }
  });

  window.Reputation = { mount, hoverOpen, closeHover };
})();
