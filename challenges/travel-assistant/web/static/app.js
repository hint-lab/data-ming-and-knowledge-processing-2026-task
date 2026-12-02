/* 旅游攻略助手 前端主逻辑 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const TYPE_ICON = { attraction: "🎡", meal: "🍜", hotel: "🏨" };
  const MODE_ICON = { walk: "🚶", bike: "🚲", transit: "🚌", drive: "🚗" };
  let toastTimer = null;

  function showToast(message, kind = "info") {
    const el = $("appToast");
    if (!el) return;
    el.textContent = String(message || "");
    el.dataset.kind = kind;
    el.classList.add("is-visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("is-visible"), 3200);
  }

  function setupQuickStart() {
    const panel = $("quickStart");
    if (!panel) return;
    try {
      if (localStorage.getItem("travelQuickStartDismissed") === "1") panel.hidden = true;
    } catch { /* storage may be disabled */ }
    $("quickStartDismiss").addEventListener("click", () => {
      panel.hidden = true;
      try { localStorage.setItem("travelQuickStartDismissed", "1"); } catch { /* ignore */ }
    });
    $("quickStartNewPlan").addEventListener("click", () => {
      showModal("modalNewPlan");
      $("newPlanName").focus();
    });
    panel.querySelectorAll("[data-prompt]").forEach(button => {
      button.addEventListener("click", () => {
        $("inputBox").value = button.dataset.prompt || "";
        setWorkspaceMode("chat");
        if (!S.planId) {
          showModal("modalNewPlan");
          showToast("先创建一个旅行计划，刚才填写的需求会保留在输入框中。", "info");
        } else {
          $("inputBox").focus();
          showToast("示例需求已放入输入框，你可以按需修改后发送。", "success");
        }
      });
    });
  }

  const mascotAvatarsByPlan = new Map();
  function setPlanMascotAvatar(planId) {
    if (!planId) return;
    let choices = {};
    try { choices = JSON.parse(localStorage.getItem("travelMascotAvatars") || "{}"); } catch {}
    let index = Number.isInteger(choices[planId]) && choices[planId] >= 0 && choices[planId] < 6
      ? choices[planId]
      : mascotAvatarsByPlan.get(planId);
    if (!Number.isInteger(index)) {
      index = Math.floor(Math.random() * 6);
      mascotAvatarsByPlan.set(planId, index);
      choices[planId] = index;
      try { localStorage.setItem("travelMascotAvatars", JSON.stringify(choices)); } catch {}
    }
    document.documentElement.style.setProperty("--assistant-mascot-avatar", `url("/static/mascot/sleep-${index + 1}.png?v=2")`);
  }

  const S = {
    plans: [],
    planId: null,
    convId: null,
    cards: {},      // card_id -> card
    children: {},   // card_id -> child cards
    routes: {},     // route_id -> route
    canvas: { nodes: [], edges: [] },
    streaming: false,
    undoStack: [],
    redoStack: [],
    saveTimer: null,
    savePromise: Promise.resolve(),
    viewMode: "canvas",   // canvas | map
    mapCfg: null,
    mapTimer: null,
    mapBusy: false,
  };

  let flow = null;
  let tmap = null;
  let newCardSearchTimer = null;
  let newCardSearchSequence = 0;
  let selectedNewCardPlace = null;
  let selectedNewCardQuery = "";
  let selectedNewCardPlanId = null;

  /* ---------------- API ---------------- */
  async function api(path, opts) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
      body: opts && opts.body ? JSON.stringify(opts.body) : undefined,
    });
    if (!res.ok) {
      let msg = res.status + "";
      try { msg = (await res.json()).detail || msg; } catch (e) { /* ignore */ }
      throw new Error(msg);
    }
    return res.json();
  }
  const GET = (p) => api(p);
  const POST = (p, body) => api(p, { method: "POST", body: body || {} });
  const PATCH = (p, body) => api(p, { method: "PATCH", body });
  const PUT = (p, body) => api(p, { method: "PUT", body });
  const DEL = (p) => api(p, { method: "DELETE" });

  async function showPreferences() {
    if (!S.planId) { alert("先选择一个计划"); return; }
    const planId = S.planId;
    const dialog = document.createElement("dialog");
    dialog.style.cssText = "max-width:620px;width:85%;max-height:80vh;overflow:auto;padding:24px;border-radius:12px";
    dialog.setAttribute("aria-label", "本计划偏好画像");
    dialog.innerHTML = `<h3>本计划偏好画像</h3><div class="profile-content"></div>
      <label>纠正偏好<br><input class="profile-input" style="width:95%" placeholder="例如：喜欢自然，不喜欢商业街；不讨厌购物可撤销负面判断"></label>
      <p class="profile-error" role="status"></p>
      <button class="profile-save">保存纠正</button> <button class="profile-clear">清除画像和行为记录</button> <button class="profile-close">关闭</button>`;
    document.body.appendChild(dialog);
    dialog.onclose = () => dialog.remove();
    dialog.querySelector(".profile-close").onclick = () => dialog.close();
    const error = dialog.querySelector(".profile-error");
    const render = (data) => {
      const labels = { add: "加入", remove: "移除（不计负分）", move: "调整（不计兴趣分）", preference: "明确偏好" };
      dialog.querySelector(".profile-content").innerHTML = `<p>${esc(data.scope)}</p><p>${esc(data.note)}</p>
        <ul>${Object.entries(data.dimensions).map(([tag, item]) => `<li><b>${esc(item.label || tag)}</b>：偏好 ${item.preference} · 证据 ${item.evidence} · 权重 ${item.weight}<br>${esc(item.reason)}</li>`).join("")}</ul>
        <p>已记录 ${data.event_count} 次事件；下面显示最近 8 次。排序在下次生成时生效。</p>
        <ul>${data.events.slice(-8).reverse().map(e => `<li>${esc(labels[e.kind] || e.kind)}：${esc(e.details.title || e.details.reason || "")}</li>`).join("")}</ul>
        <p>清除仅删除本计划画像和行为记录，原聊天记录保留。</p>`;
    };
    dialog.querySelector(".profile-save").onclick = async () => {
      try {
        render(await POST(`/api/plans/${planId}/preferences`, { content: dialog.querySelector(".profile-input").value }));
        error.textContent = "已更新，下次生成行程生效。";
      } catch (e) { error.textContent = e.message; }
    };
    dialog.querySelector(".profile-clear").onclick = async () => {
      if (!confirm("清除本计划画像和行为记录？原聊天和行程保留。")) return;
      try {
        await DEL(`/api/plans/${planId}/preferences`);
        render(await GET(`/api/plans/${planId}/preferences`));
        error.textContent = "已清除。";
      } catch (e) { error.textContent = e.message; }
    };
    dialog.showModal();
    try { render(await GET(`/api/plans/${planId}/preferences`)); }
    catch (e) { error.textContent = e.message; }
  }

  /* ---------------- 初始化 ---------------- */
  async function boot() {
    buildTabbar();
    setupQuickStart();
    window.InspirationPanel.mount({
      getPlanId: () => S.planId,
      onApplied: async () => {
        clearTimeout(S.saveTimer);
        S.saveTimer = null;
        S.undoStack = []; S.redoStack = [];
        await reloadPlanData(true);
      },
      beforePoiAdd: async () => {
        if (S.saveTimer) {
          clearTimeout(S.saveTimer);
          S.saveTimer = null;
          await saveCanvas(flow.nodes, S.canvas.edges, false);
        } else {
          await S.savePromise;
        }
      },
      onPoiAdded: async ({ added }) => {
        if (added) pushHistory();
        await reloadPlanData();
      },
    });
    if (window.PhotoPanel) window.PhotoPanel.mount();
    $("btnPreferences").onclick = showPreferences;
    flow = new FlowCanvas($("flowCanvas"), {
      onPositions: saveNodePositions,
      onStayChange: () => queueSave(flow.nodes, S.canvas.edges),
      dayWindows: () => (S.plans.find(p => p.plan_id === S.planId) || {}).day_windows || [],
      onTimeWindowOverruns: window.TravelMascot.setTimeWindowOverruns,
      onDeleteEdge: async (edgeId) => {
        clearTimeout(S.saveTimer);
        await saveCanvas(flow.nodes, S.canvas.edges.filter(e => e.edge_id !== edgeId));
      },
      onConnect: handleConnect,
      onChangeTransport: changeTransport,
      onDeleteNode: deleteNodeFromCanvas,
      onAddChild: openChildCreator,
      onEditChild: openChildEditor,
      onDeleteChild: deleteChild,
      onExpandedChange: saveChildrenExpanded,
    });

    $("mapPreviewHost").appendChild($("mapWrap"));
    $("mapWrap").classList.remove("hidden");
    tmap = new TravelMap("mapCanvas");
    tmap.bindLocate(locateCardInCanvas);
    $("btnModeToggle").addEventListener("click", () => setViewMode("map"));

    $("btnCanvasMode").onclick = () => setViewMode("canvas");
    $("btnExpandMap").onclick = () => { setTab("canvas"); setViewMode("map"); };
    $("tabInspiration").onclick = () => setWorkspaceMode("inspiration");
    $("tabPhoto").onclick = () => setWorkspaceMode("photo");
    $("tabChat").onclick = () => setWorkspaceMode("chat");
    $("convList").addEventListener("click", () => { $("conversationPanel").open = true; setTab("chat"); $("conversationPanel").scrollIntoView({block:"nearest"}); });
    $("btnNewConv").addEventListener("click", () => { $("conversationPanel").open = true; setTab("chat"); });
    $("btnSend").addEventListener("click", sendMessage);
    $("inputBox").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
    });
    $("btnNewPlan").addEventListener("click", () => showModal("modalNewPlan"));
    $("newPlanCancel").addEventListener("click", () => hideModal("modalNewPlan"));
    $("newPlanOk").addEventListener("click", createPlan);
    $("btnNewConv").addEventListener("click", createConversation);
    $("planName").addEventListener("click", renamePlan);
    $("planSelect").addEventListener("change", (e) => e.target.value && selectPlan(e.target.value));

    $("budgetSelect").addEventListener("change", (e) => patchPlan({ budget_level: e.target.value }));
    $("transitSelect").addEventListener("change", (e) => patchPlan({ transit_preference: e.target.value || null }));
    $("matesSelect").addEventListener("change", (e) => patchPlan({ travel_mates: e.target.value || null }));

    $("btnWindows").addEventListener("click", openWindowsModal);
    $("windowsCancel").addEventListener("click", () => hideModal("modalWindows"));
    $("windowsSave").addEventListener("click", saveWindows);
    $("btnAddDay").addEventListener("click", () => addWindowRow(S.plans.find(p => p.plan_id === S.planId)?.day_windows.length + 1 || 1));
    $("btnExport").addEventListener("click", exportPdf);

    $("btnInit").addEventListener("click", initCanvas);
    $("btnSuggest").addEventListener("click", askSuggest);
    $("btnAddCard").addEventListener("click", () => openNewCardModal(true));
    $("btnNewCardLib").addEventListener("click", () => openNewCardModal(false));
    $("newCardCancel").addEventListener("click", closeNewCardModal);
    $("newCardOk").addEventListener("click", createCardFromModal);
    $("newCardSearch").addEventListener("click", () => searchNewCardPlaces());
    $("newCardTitle").addEventListener("input", scheduleNewCardSearch);
    $("newCardType").addEventListener("change", changeNewCardType);
    $("newCardUrl").addEventListener("input", () => {
      if ($("newCardUrl").value.trim()) clearNewCardPlace();
    });
    $("childCancel").addEventListener("click", () => hideModal("modalChild"));
    $("childSave").addEventListener("click", saveChildFromModal);
    $("childTitle").addEventListener("keydown", event => {
      if (event.key === "Enter") saveChildFromModal();
    });
    $("newCardTitle").addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); searchNewCardPlaces(); }
    });
    $("btnZoomIn").addEventListener("click", () => flow.zoomBy(1.2));
    $("btnZoomOut").addEventListener("click", () => flow.zoomBy(1 / 1.2));
    $("btnZoomFit").addEventListener("click", () => flow.fitView());
    $("btnUndo").addEventListener("click", undo);
    $("btnRedo").addEventListener("click", redo);
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey) { e.preventDefault(); undo(); }
      if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z"))) { e.preventDefault(); redo(); }
      // Delete/Backspace 删除选中的画板节点（输入框内不触发）
      if ((e.key === "Delete" || e.key === "Backspace") && S.planId
          && flow && flow.selected
          && !(e.target instanceof Element && e.target.closest("input,textarea,select"))) {
        e.preventDefault();
        deleteNodeFromCanvas(flow.selected);
      }
    });

    document.querySelectorAll("#modalTransit .transit-options button").forEach((b) => {
      b.addEventListener("click", async () => {
        hideModal("modalTransit");
        await patchPlan({ transit_preference: b.dataset.mode });
        $("transitSelect").value = b.dataset.mode;
        if (S._pendingConnect) { const c = S._pendingConnect; S._pendingConnect = null; handleConnect(c[0], c[1], true); }
      });
    });
    $("transitLater").addEventListener("click", () => {
      hideModal("modalTransit");
      if (S._pendingConnect) { const c = S._pendingConnect; S._pendingConnect = null; handleConnect(c[0], c[1], true); }
    });

    try {
      const st = await GET("/api/status");
      $("mockBadge").textContent = st.mock_mode ? "MOCK" : st.api_configured ? "LIVE" : "案例预览";
      $("mockBadge").title = st.mock_mode
        ? "Mock 模式：内置示例数据。在 .env 设 MOCK_MODE=false 并填入 AMAP_KEY / BOCHA_API_KEY 后重启可切真实数据。"
        : st.api_configured ? "在线配置已填写；接口可用性以实际请求为准" : "可查看保存的真实案例。双击 configure.bat 填写模型和高德配置后重启，启用完整在线功能。";
      $("mockBadge").classList.toggle("live", !st.mock_mode);
      $("mockBadge").classList.toggle("badge", true);
    } catch (e) { /* ignore */ }

    await refreshPlans(true);

    // 深链：?view=map 直接进入地图模式
    if (new URLSearchParams(location.search).get("view") === "map") await setViewMode("map");
    await handleCapture();
  }

  async function handleCapture() {
    const params = new URLSearchParams(location.search);
    const url = params.get("capture");
    const listParam = params.get("captureList");
    if (!url && !listParam) return;
    const title = params.get("title") || "";
    const planParam = params.get("plan") || "";
    history.replaceState({}, "", location.pathname);
    if (!S.plans.length) {
      showToast("还没有旅行计划：先新建一个，再收录这条笔记", "error");
      return;
    }
    const planId = S.plans.some((plan) => plan.plan_id === planParam) ? planParam : S.planId;
    if (!planId) {
      showToast("请先选一个计划，再收录这条笔记", "error");
      return;
    }
    if (S.planId !== planId) await selectPlan(planId);
    setWorkspaceMode("photo");
    if (listParam) {
      let items = [];
      try {
        items = JSON.parse(listParam);
      } catch (err) {
        showToast("这一页的笔记没读出来：请重新点一次书签", "error");
        return;
      }
      if (window.PhotoPanel) await window.PhotoPanel.importCaptured(items);
      else showToast("出片打卡面板还没准备好，刷新页面后重试", "error");
      return;
    }
    try {
      const result = await POST(`/api/plans/${planId}/photo/spots/from-capture`, { url, title });
      if (window.PhotoPanel) await window.PhotoPanel.refresh();
      if (result.created) showToast(`已收录「${result.spot.title}」（来源：${result.spot.source_label}）`, "success");
      else showToast(`这条笔记已经在「${result.spot.title}」里了`, "info");
    } catch (err) {
      showToast(err.message || "收录失败", "error");
    }
  }

  /* ---------------- 计划 ---------------- */
  async function refreshPlans(autoSelect) {
    S.plans = await GET("/api/plans");
    renderPlanList();
    if (autoSelect && S.plans.length) await selectPlan(S.plans[0].plan_id);
    else if (!S.plans.length) { renderAll(); queueMapRefresh(); }
  }

  function renderPlanList() {
    const list = $("planList");
    list.innerHTML = "";
    const sel = $("planSelect");
    sel.innerHTML = '<option value="">选择计划…</option>';
    for (const p of S.plans) {
      const row = document.createElement("div");
      row.className = "plan-item" + (p.plan_id === S.planId ? " active" : "");
      row.innerHTML = `<span class="t" title="${esc(p.name)}">${esc(compactTitle(p.name, "未命名计划"))}</span><button class="del" title="删除计划">×</button>`;
      row.onclick = (e) => { if (!e.target.closest(".del")) selectPlan(p.plan_id); };
      row.querySelector(".del").onclick = async (e) => {
        e.stopPropagation();
        if (!confirm(`删除计划「${p.name}」及其全部对话/卡片/画板？`)) return;
        await DEL(`/api/plans/${p.plan_id}`);
        if (S.planId === p.plan_id) {
          S.planId = null; S.convId = null;
          window.TravelMascot.setTimeWindowOverruns([]);
        }
        refreshPlans(false);
      };
      list.appendChild(row);
      const opt = document.createElement("option");
      opt.value = p.plan_id; opt.textContent = p.name;
      sel.appendChild(opt);
    }
    if (S.planId) sel.value = S.planId;
  }

  async function selectPlan(planId) {
    if (S.planId && S.planId !== planId && flow) {
      clearTimeout(S.saveTimer);
      await saveCanvas(flow.nodes, S.canvas.edges, false);
    }
    if (S.planId !== planId) window.TravelMascot.setTimeWindowOverruns([]);
    S.planId = planId;
    setPlanMascotAvatar(planId);
    window.InspirationPanel.setPlan(planId);
    if (window.PhotoPanel) await window.PhotoPanel.setPlan(planId);
    S.convId = null;
    S.undoStack = []; S.redoStack = [];
    $("suggestPanel").classList.add("hidden");
    renderPlanList();
    const plan = await GET(`/api/plans/${planId}`);
    $("planName").textContent = plan.name + (plan.destination ? " · " + plan.destination : "");
    $("budgetSelect").value = plan.budget_level;
    $("transitSelect").value = plan.transit_preference || "";
    $("matesSelect").value = plan.travel_mates || "";

    await reloadPlanData();
    if (S.planId !== planId) return;
    const convs = await GET(`/api/plans/${planId}/conversations`);
    if (S.planId !== planId) return;
    renderConvList(convs);
    if (convs.length) await selectConversation(convs[0].conversation_id);
    else {
      $("messages").innerHTML = "";
      $("emptyHint").style.display = "";
    }

  }

  async function reloadPlanData(preserveView = false) {
    if (!S.planId) return;
    const planId = S.planId;
    const modification = await GET(`/api/plans/${planId}/modification`);
    if (S.planId !== planId) return;
    S.pendingModification = modification.pending;
    $("btnInit").textContent = modification.pending ? "一键修改" : "一键整理";
    const [cards, canvas, children] = await Promise.all([
      GET(`/api/plans/${planId}/cards`),
      GET(`/api/plans/${planId}/canvas`),
      GET(`/api/plans/${planId}/card-children`),
    ]);
    if (S.planId !== planId) return;
    S.cards = Object.fromEntries(cards.map(c => [c.card_id, c]));
    S.children = children || {};
    S.routes = {}; // 不跨计划复用路线缓存，防止旧路线残留。
    S.canvas = canvas;
    await reloadRoutes();
    if (S.planId !== planId) return;
    renderCardLib();
    flow.setData(S.canvas, S.cards, S.routes, S.children);
    if (flow.ensureClearance()) await saveCanvas(flow.nodes, S.canvas.edges, false);
    if (S.canvas.nodes.length && !preserveView) flow.fitView();
    queueMapRefresh();
    setSaveState("已保存");
  }

  async function reloadRoutes() {
    if (!S.planId) return;
    // 路线通过画板边引用；逐个拉详情（数量小）
    const ids = new Set(S.canvas.edges.map(e => e.route_id));
    const jobs = [...ids].map(id => S.routes[id] ? Promise.resolve(S.routes[id]) : GET(`/api/routes/${id}`).catch(() => null));
    const results = await Promise.all(jobs);
    results.forEach(r => { if (r) S.routes[r.route_id] = r; });
  }

  function renderAll() {
    window.InspirationPanel.setPlan(null);
    if (window.PhotoPanel) window.PhotoPanel.setPlan(null);
    renderPlanList();
    $("convList").innerHTML = "";
    $("cardLib").innerHTML = "";
    $("messages").innerHTML = "";
    $("planName").textContent = "（未选择计划）";
    S.cards = {}; S.children = {}; S.routes = {}; S.canvas = { nodes: [], edges: [] };
    flow.setData(S.canvas, S.cards, S.routes, S.children);
  }

  async function patchPlan(patch) {
    if (!S.planId) return;
    const planId = S.planId;
    const updated = await PATCH(`/api/plans/${planId}`, patch);
    const index = S.plans.findIndex(p => p.plan_id === planId);
    if (index >= 0) S.plans[index] = updated;
    if (S.planId === planId && patch.day_windows) flow.render();
    if (S.planId === planId && (patch.transit_preference !== undefined || patch.day_windows)) queueMapRefresh();
  }

  async function refreshCurrentPlan() {
    if (!S.planId) return;
    const planId = S.planId;
    const plan = await GET(`/api/plans/${planId}`);
    const index = S.plans.findIndex(p => p.plan_id === planId);
    if (index >= 0) S.plans[index] = plan;
    if (S.planId !== planId) return;
    $("budgetSelect").value = plan.budget_level;
    $("transitSelect").value = plan.transit_preference || "";
    $("matesSelect").value = plan.travel_mates || "";
  }

  async function createPlan() {
    const button = $("newPlanOk");
    const name = $("newPlanName").value.trim() || "未命名计划";
    const destination = $("newPlanDest").value.trim();
    button.disabled = true;
    button.textContent = "创建中…";
    try {
      const plan = await POST("/api/plans", { name, destination });
      hideModal("modalNewPlan");
      $("newPlanName").value = ""; $("newPlanDest").value = "";
      await refreshPlans(false);
      await selectPlan(plan.plan_id);
      showToast("旅行计划已创建，可以开始整理灵感了。", "success");
    } catch (error) {
      showToast(`创建计划失败：${error.message}`, "error");
    } finally {
      button.disabled = false;
      button.textContent = "创建";
    }
  }

  async function renamePlan() {
    if (!S.planId) return;
    const plan = S.plans.find(p => p.plan_id === S.planId);
    const name = prompt("新的计划名称：", plan ? plan.name : "");
    if (name && name.trim()) {
      await patchPlan({ name: name.trim() });
      $("planName").childNodes[0].textContent = name.trim();
      refreshPlans(false);
    }
  }

  /* ---------------- 对话 ---------------- */
  function renderConvList(convs) {
    const list = $("convList");
    list.innerHTML = "";
    for (const c of convs) {
      const row = document.createElement("div");
      row.className = "conv-item" + (c.conversation_id === S.convId ? " active" : "");
      row.innerHTML = `<span>💬</span><span class="t" title="${esc(c.title)}">${esc(compactTitle(c.title, "新对话"))}</span><button class="del" title="删除对话">✕</button>`;
      row.onclick = async (e) => { if (!e.target.closest(".del")) await selectConversation(c.conversation_id); };
      row.querySelector(".del").onclick = async (e) => {
        e.stopPropagation();
        if (!confirm("删除这个对话？")) return;
        await DEL(`/api/conversations/${c.conversation_id}`).catch(() => {});
        selectPlan(S.planId);
      };
      list.appendChild(row);
    }
  }

  async function createConversation() {
    if (!S.planId) { alert("先新建或选择一个计划"); return; }
    const conv = await POST(`/api/plans/${S.planId}/conversations`, { title: "新对话" });
    const convs = await GET(`/api/plans/${S.planId}/conversations`);
    renderConvList(convs);
    await selectConversation(conv.conversation_id);
  }

  async function selectConversation(convId) {
    S.convId = convId;
    const convs = await GET(`/api/plans/${S.planId}/conversations`);
    renderConvList(convs);
    const msgs = await GET(`/api/conversations/${convId}/messages`);
    const box = $("messages");
    box.innerHTML = "";
    if (msgs.length) $("emptyHint").style.display = "none";
    else $("emptyHint").style.display = "";
    for (const m of msgs) renderMessage(m);
    scrollChat(true);
  }

  function renderMessage(m) {
    const box = $("messages");
    if (m.role === "user") {
      box.insertAdjacentHTML("beforeend",
        `<div class="msg user"><div class="bubble">${esc(m.content)}</div></div>`);
      return;
    }
    const content = typeof m.content === "string" ? { text: m.content } : (m.content || {});
    const div = document.createElement("div");
    div.className = "msg assistant";
    div.innerHTML = `<div class="bubble">${fmtText(content.text || "")}</div>`;
    box.appendChild(div);
    if (content.intake_actions_active) renderIntakeActions(box, {
      can_generate: content.intake_can_generate,
      block_reason: content.intake_block_reason,
    });
    if (content.itinerary_preview && !content.applied && !content.superseded) {
      renderItineraryPreview(box, content.itinerary_preview, m.message_id);
    } else if (content.itinerary_preview && content.superseded) {
      box.insertAdjacentHTML("beforeend", '<div class="preview-superseded">此预览已被更新版本取代，未应用。</div>');
    } else if (content.card_ids && content.card_ids.length) {
      const strip = document.createElement("div");
      strip.className = "cards-strip";
      for (const cid of content.card_ids) {
        const card = S.cards[cid];
        if (card && !card.is_anchor) strip.appendChild(renderCardEl(card));
      }
      if (strip.children.length) box.appendChild(strip);
    }
    if (content.suggestions && content.suggestions.length) {
      renderSuggestPanel(content.suggestions);
    }
    if (content.applied && content.previous_canvas && (content.previous_canvas.nodes || []).length) {
      const restore = document.createElement("button");
      restore.className = "btn ghost restore-version";
      restore.textContent = "恢复到此版本之前（先预览）";
      restore.addEventListener("click", async () => {
        restore.disabled = true;
        restore.textContent = "正在生成恢复预览…";
        try {
          await POST(`/api/plans/${S.planId}/itinerary-versions/${encodeURIComponent(m.message_id)}/restore-preview`, {});
          await selectConversation(S.convId);
          showToast("恢复预览已生成，确认后才会更新画板。", "info");
        } catch (error) {
          restore.disabled = false;
          restore.textContent = "恢复到此版本之前（先预览）";
          showToast(`无法生成恢复预览：${error.message}`, "error");
        }
      });
      box.appendChild(restore);
    }
  }

  function renderIntakeActions(container, options = {}) {
    const root = document.createElement("div");
    root.className = "intake-actions";
    const allowed = options.can_generate !== false;
    const confirm = document.createElement("button");
    confirm.className = "btn primary intake-confirm";
    confirm.textContent = allowed ? "确认并生成" : "先解决待确认冲突";
    confirm.disabled = S.streaming || !allowed;
    confirm.title = allowed ? "" : (options.block_reason || "仍有待确认事项");
    confirm.addEventListener("click", () => sendMessage("确认需求"));
    const supplement = document.createElement("button");
    supplement.className = "btn ghost intake-supplement";
    supplement.textContent = "继续补充";
    supplement.addEventListener("click", () => {
      const input = $("inputBox");
      input.placeholder = "直接补充餐饮、住宿、玩法或其他要求，Enter 发送";
      input.focus();
    });
    const hint = document.createElement("span");
    hint.className = "intake-actions-hint";
    hint.textContent = allowed ? "也可以直接回复“准确”“对”或“可以”。" : (options.block_reason || "请先补充或解决冲突。");
    root.append(confirm, supplement, hint);
    container.appendChild(root);
  }

  function renderItineraryPreview(container, preview, messageId) {
    const root = document.createElement("div");
    root.className = "itinerary-preview";
    root.dataset.messageId = messageId;
    const quality = preview.quality;
    if (quality) {
      const banner = document.createElement("div");
      banner.className = `preview-quality ${quality.can_apply ? "is-valid" : "is-blocked"}`;
      banner.textContent = `缺失 ${quality.old.missing}→${quality.new.missing} · 距离 ${quality.old.distance_km}→${quality.new.distance_km} 公里 · 交通 ${quality.old.duration_min}→${quality.new.duration_min} 分钟`
        + (quality.can_apply ? "。可确认应用。" : `。不可应用：${(quality.reasons || []).join("；")}`);
      root.appendChild(banner);
    }
    const anchors = (preview.cards || []).filter(card => card.is_anchor);
    if (anchors.length) {
      const note = document.createElement("div");
      note.className = "preview-quality is-valid";
      note.textContent = `往返锚点：${anchors[0].title}（不计入景点数量和停留时间）`;
      root.appendChild(note);
    }
    const strip = document.createElement("div");
    strip.className = "cards-strip";
    (preview.cards || []).filter(card => !card.is_anchor).forEach(card => strip.appendChild(renderCardEl(card)));
    root.appendChild(strip);
    const button = document.createElement("button");
    button.className = "btn primary confirm-itinerary";
    button.disabled = Boolean(quality && !quality.can_apply);
    button.textContent = button.disabled ? "预览未通过质量检查" : "确认应用预览并归档旧卡";
    button.addEventListener("click", async () => {
      button.disabled = true;
      button.textContent = "应用中…";
      try {
        await POST(`/api/plans/${S.planId}/itinerary-previews/${encodeURIComponent(messageId)}/apply`, {});
        await refreshCurrentPlan();
        await reloadPlanData();
        await selectConversation(S.convId);
        showToast("已应用预览；未再使用的旧卡已归档。", "success");
      } catch (error) {
        button.disabled = Boolean(quality && !quality.can_apply);
        button.textContent = button.disabled ? "预览未通过质量检查" : "确认应用预览并归档旧卡";
        showToast(`预览未应用：${error.message}`, "error");
      }
    });
    root.appendChild(button);
    container.appendChild(root);
  }

  /* ---------------- 卡片渲染 ---------------- */
  function showReputationCard(card) {
    if (!window.Reputation) return;
    const dialog = document.createElement("dialog");
    dialog.className = "photo-dialog reputation-dialog";
    const header = document.createElement("header");
    const title = document.createElement("h3");
    title.textContent = `${card.title} · 口碑分析`;
    const close = document.createElement("button");
    close.type = "button";
    close.className = "link-btn";
    close.textContent = "关闭";
    close.onclick = () => dialog.close();
    header.append(title, close);
    const host = document.createElement("div");
    host.className = "rep-host";
    dialog.append(header, host);
    document.body.appendChild(dialog);
    dialog.addEventListener("close", () => dialog.remove());
    dialog.showModal();
    window.Reputation.mount(host, card.plan_id, card.card_id);
  }

  function renderCardEl(card) {
    const el = document.createElement("div");
    el.className = "tcard";
    const facts = (card.facts || []).slice(0, 4).map(f => `<span class="fact">${esc(f.k)}: ${esc(f.v)}</span>`).join("");
    const tips = (card.tips || []).slice(0, 1).map(t => `<div class="tip">💡 ${esc(t)}</div>`).join("");
    const srcs = (card.source_urls || []).slice(0, 2).map(u => `<a href="${esc(u)}" target="_blank">🔗 来源</a>`).join("");
    const schedule = card.type === "hotel" && card.end_day
      ? `第 ${card.day}～${card.end_day - 1} 天 · ${card.end_day - card.day} 晚`
      : `第 ${card.day || "?"} 天 · 停留 ${card.stay_minutes} 分钟`;
    el.innerHTML = `
      ${card.image_local ? `<img class="cover" src="${esc(card.image_local)}" alt="${esc(card.title)}" loading="lazy">` : `<div class="place-cover"><span>${(card.subtitle || '').startsWith('购物服务') ? '🛍️' : TYPE_ICON[card.type] || '📍'}</span><strong>${esc(card.title)}</strong><small>地点档案 · ${esc((card.subtitle || typeName(card.type)).split(';').slice(-1)[0])}</small></div>`}
      <div class="body">
        <div class="row1"><span class="title" title="${esc(card.title)}">${esc(card.title)}</span>
          <span class="type-chip ${card.type}">${(card.subtitle || '').startsWith('购物服务') ? '🛍️ 购物' : `${TYPE_ICON[card.type] || "📍"} ${typeName(card.type)}`}</span></div>
        <div class="sub">${esc(card.subtitle || "")}</div>
        <div class="facts">${facts}</div>
        ${tips}
        <div class="meta-day">${schedule}</div>
        <div class="src">${srcs}</div>
      </div>`;
    return el;
  }

  function renderCardLib() {
    const lib = $("cardLib");
    lib.innerHTML = "";
    const cards = Object.values(S.cards).sort((a, b) => (a.day || 0) - (b.day || 0) || (a.slot_index || 0) - (b.slot_index || 0));
    $("cardCount").textContent = cards.length ? `${cards.length} 张` : "";
    for (const c of cards) {
      const row = document.createElement("div");
      row.className = "lib-card" + (c.status === "candidate" ? " candidate" : "");
      const onCanvas = S.canvas.nodes.some(n => n.card_id === c.card_id);
      row.innerHTML = `<span class="ic">${TYPE_ICON[c.type] || "📍"}</span>
        <span class="t" title="${esc(c.title)}">${esc(c.title)}${c.status === "candidate" ? "（备选）" : ""}</span>
        <span class="d">${c.day ? "D" + c.day : (onCanvas ? "▣" : "")}</span>
        <button class="lib-act rep" title="口碑分析与可信度">★</button>
        <button class="lib-act add" title="${onCanvas ? "已在画板上，点击定位" : "加入画板"}">＋</button>
        <button class="lib-act del" title="移入备选（并从画板移除）">✕</button>`;
      row.onclick = () => {
        setTab("canvas");
        const node = S.canvas.nodes.find(n => n.card_id === c.card_id);
        if (node) flow.focusNode(node.node_id);
      };
      row.querySelector(".lib-act.rep").onclick = (e) => {
        e.stopPropagation();
        showReputationCard(c);
      };
      row.querySelector(".lib-act.add").onclick = async (e) => {
        e.stopPropagation();
        setTab("canvas");
        await addNodeToCanvas(c.card_id);
      };
      row.querySelector(".lib-act.del").onclick = async (e) => {
        e.stopPropagation();
        if (!confirm(`把「${c.title}」移入备选并从画板移除？`)) return;
        await removeCardEverywhere(c.card_id);
      };
      lib.appendChild(row);
    }
  }

  /* ---------------- 画板加/删卡片 ---------------- */
  function setNewCardSearchStatus(message, isError = false) {
    const status = $("newCardSearchStatus");
    status.textContent = message || "";
    status.classList.toggle("is-error", Boolean(isError));
  }

  function clearNewCardPlace() {
    selectedNewCardPlace = null;
    selectedNewCardQuery = "";
    selectedNewCardPlanId = null;
    $("newCardSelected").classList.add("hidden");
    $("newCardSelected").replaceChildren();
  }

  function resetNewCardForm() {
    clearTimeout(newCardSearchTimer);
    newCardSearchSequence += 1;
    clearNewCardPlace();
    ["newCardTitle", "newCardSub", "newCardUrl", "newCardTip"].forEach(id => $(id).value = "");
    $("newCardType").value = "attraction";
    $("newCardStay").value = 90;
    $("newCardManual").open = false;
    $("newCardSearchResults").replaceChildren();
    $("newCardSearch").disabled = false;
    $("newCardSearch").textContent = "搜索";
    $("newCardOk").disabled = false;
    $("newCardOk").textContent = "创建";
    setNewCardSearchStatus("");
  }

  function openNewCardModal(placeOnCanvas) {
    if (!S.planId) { alert("先新建或选择一个计划"); return; }
    S._placeOnCanvas = !!placeOnCanvas;
    resetNewCardForm();
    const plan = S.plans.find(item => item.plan_id === S.planId) || {};
    const destination = (plan.destination || "").trim();
    $("newCardSearchHint").textContent = destination
      ? `输入至少 2 个字符，自动搜索${destination}的地点；选择结果后无需填写来源链接。`
      : "当前计划未填写目的地，请展开下方手动录入并填写来源链接。";
    if (!destination) {
      $("newCardSearch").disabled = true;
      $("newCardManual").open = true;
    }
    showModal("modalNewCard");
    setTimeout(() => $("newCardTitle").focus(), 50);
  }

  function closeNewCardModal() {
    clearTimeout(newCardSearchTimer);
    newCardSearchSequence += 1;
    hideModal("modalNewCard");
  }

  function scheduleNewCardSearch() {
    clearNewCardPlace();
    clearTimeout(newCardSearchTimer);
    newCardSearchSequence += 1;
    $("newCardSearchResults").replaceChildren();
    $("newCardSearch").disabled = false;
    $("newCardSearch").textContent = "搜索";
    const query = $("newCardTitle").value.trim();
    if (query.length < 2) {
      setNewCardSearchStatus(query ? "再输入至少 1 个字符即可自动搜索" : "");
      return;
    }
    setNewCardSearchStatus("停止输入后自动搜索…");
    newCardSearchTimer = setTimeout(() => searchNewCardPlaces(query), 500);
  }

  function changeNewCardType() {
    clearNewCardPlace();
    $("newCardSearchResults").replaceChildren();
    if ($("newCardTitle").value.trim().length >= 2) searchNewCardPlaces();
    else setNewCardSearchStatus("");
  }

  function renderNewCardResults(pois, query) {
    const results = $("newCardSearchResults");
    results.replaceChildren();
    pois.forEach(poi => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "new-card-result";
      button.dataset.poiId = poi.poi_id || "";
      const category = poi.poi_type || poi.subtitle || typeName(poi.type);
      const address = [poi.district, poi.address].filter(Boolean).join(" · ") || poi.city || "地址待核实";
      const demo = poi.data_source === "demo" ? '<small class="new-card-result-demo">演示数据</small>' : "";
      button.innerHTML = `<span class="new-card-result-main"><strong>${esc(poi.title)}</strong><small>${esc(category)}</small>${demo}</span>
        <span class="new-card-result-address">${esc(address)}</span><span class="new-card-result-action">选择</span>`;
      button.addEventListener("click", () => selectNewCardPlace(poi, query));
      results.appendChild(button);
    });
  }

  function selectNewCardPlace(poi, query) {
    clearTimeout(newCardSearchTimer);
    newCardSearchSequence += 1;
    selectedNewCardPlace = poi;
    selectedNewCardQuery = query;
    selectedNewCardPlanId = S.planId;
    $("newCardTitle").value = poi.title || "";
    $("newCardSub").value = poi.subtitle || "";
    $("newCardStay").value = Math.max(15, Math.min(720, parseInt(poi.stay_minutes, 10) || 90));
    $("newCardUrl").value = "";
    $("newCardManual").open = false;
    $("newCardSearchResults").replaceChildren();
    setNewCardSearchStatus("");
    const location = [...new Set([poi.city, poi.district, poi.address].filter(Boolean))].join(" · ");
    const selected = $("newCardSelected");
    selected.innerHTML = `<strong>已选择：${esc(poi.title)}</strong><span>${esc(location || "地点坐标已匹配")}</span>
      <span>${poi.data_source === "demo" ? "演示地点" : "高德地点"}的来源、坐标和可用配图将自动带入。</span>`;
    selected.classList.remove("hidden");
  }

  async function searchNewCardPlaces(expectedQuery) {
    clearTimeout(newCardSearchTimer);
    const query = $("newCardTitle").value.trim();
    if (expectedQuery !== undefined && query !== expectedQuery) return;
    clearNewCardPlace();
    if (query.length < 2) {
      setNewCardSearchStatus("请输入至少 2 个字符再搜索");
      return;
    }
    const planId = S.planId;
    const kind = $("newCardType").value;
    const sequence = ++newCardSearchSequence;
    $("newCardSearchResults").replaceChildren();
    $("newCardSearch").disabled = true;
    $("newCardSearch").textContent = "搜索中";
    setNewCardSearchStatus("正在搜索匹配地点…");
    try {
      const data = await GET(`/api/plans/${planId}/place-search?kind=${encodeURIComponent(kind)}&query=${encodeURIComponent(query)}`);
      if (sequence !== newCardSearchSequence || planId !== S.planId) return;
      const pois = data.pois || [];
      if (!pois.length) {
        setNewCardSearchStatus("未找到匹配地点，可换个名称，或手动填写来源链接。", true);
        $("newCardManual").open = true;
        return;
      }
      setNewCardSearchStatus(`找到 ${pois.length} 个候选，请选择一个地点：`);
      renderNewCardResults(pois, query);
    } catch (err) {
      if (sequence !== newCardSearchSequence) return;
      setNewCardSearchStatus(err.message || "搜索失败，请使用手动录入", true);
      $("newCardManual").open = true;
    } finally {
      if (sequence === newCardSearchSequence) {
        $("newCardSearch").disabled = false;
        $("newCardSearch").textContent = "搜索";
      }
    }
  }

  async function createCardFromModal() {
    const title = $("newCardTitle").value.trim();
    if (!title) { alert("请填写卡片名称"); return; }
    const poi = selectedNewCardPlace;
    const url = $("newCardUrl").value.trim();
    if (poi && selectedNewCardPlanId !== S.planId) {
      alert("计划已切换，请重新搜索并选择地点");
      return;
    }
    if (!poi && !url) {
      $("newCardManual").open = true;
      alert("请选择一个搜索结果，或手动填写来源链接");
      return;
    }
    const tip = $("newCardTip").value.trim();
    const stay = Math.max(15, Math.min(720, parseInt($("newCardStay").value, 10) || 90));
    $("newCardOk").disabled = true;
    $("newCardOk").textContent = "创建中";
    try {
      const card = poi
        ? await POST(`/api/plans/${S.planId}/cards/from-place`, {
            query: selectedNewCardQuery,
            poi_id: poi.poi_id,
            type: $("newCardType").value,
            subtitle: $("newCardSub").value.trim(),
            stay_minutes: stay,
            tip,
          })
        : await POST(`/api/plans/${S.planId}/cards`, {
            type: $("newCardType").value,
            title,
            subtitle: $("newCardSub").value.trim(),
            stay_minutes: stay,
            facts: [],
            tips: tip ? [tip] : [],
            source_urls: [url],
            status: "planned",
          });
      S.cards[card.card_id] = card;
      renderCardLib();
      closeNewCardModal();
      if (S._placeOnCanvas) {
        setTab("canvas");
        await addNodeToCanvas(card.card_id);
      }
      showToast(`已创建「${card.title}」`, "success");
    } catch (err) {
      alert("创建失败：" + err.message);
    } finally {
      $("newCardOk").disabled = false;
      $("newCardOk").textContent = "创建";
    }
  }

  async function addNodeToCanvas(cardId) {
    if (!S.planId || !cardId) return;
    const existing = S.canvas.nodes.find(n => n.card_id === cardId);
    if (existing) { flow.focusNode(existing.node_id); return; }
    // Card status and behavior events are committed with the canvas.
    pushHistory();
    const c = flow.worldCenter();
    const jitter = () => Math.random() * 60 - 30;
    S.canvas.nodes.push({
      node_id: "node_" + Math.random().toString(16).slice(2, 12),
      card_id: cardId,
      x: c.x + jitter(),
      y: c.y + jitter(),
      stay_minutes_override: null,
    });
    await saveCanvas(S.canvas.nodes, S.canvas.edges, false);
    if (flow.ensureClearance()) await saveCanvas(flow.nodes, S.canvas.edges, false);
    flow.focusNode(S.canvas.nodes[S.canvas.nodes.length - 1].node_id);
  }

  async function deleteNodeFromCanvas(nodeId) {
    if (!S.planId || !nodeId) return;
    const node = S.canvas.nodes.find(n => n.node_id === nodeId);
    if (!node) return;
    const card = S.cards[node.card_id];
    if (!confirm(`从画板移除「${card ? card.title : "该卡片"}」？卡片会转入备选，可随时再加回来。`)) return;
    pushHistory();
    S.canvas.nodes = S.canvas.nodes.filter(n => n.node_id !== nodeId);
    S.canvas.edges = S.canvas.edges.filter(e => e.from_node_id !== nodeId && e.to_node_id !== nodeId);
    await saveCanvas(S.canvas.nodes, S.canvas.edges, false);
  }

  async function removeCardEverywhere(cardId) {
    pushHistory();
    const node = S.canvas.nodes.find(n => n.card_id === cardId);
    if (node) {
      S.canvas.nodes = S.canvas.nodes.filter(n => n.card_id !== cardId);
      S.canvas.edges = S.canvas.edges.filter(e => e.from_node_id !== node.node_id && e.to_node_id !== node.node_id);
    }
    await saveCanvas(S.canvas.nodes, S.canvas.edges, false);
    if (!node) {
      const updated = await DEL(`/api/cards/${cardId}`);
      if (updated && updated.card_id) S.cards[cardId] = updated;
      queueMapRefresh();
    }
    renderCardLib();
  }

  async function refreshChildren() {
    if (!S.planId) return;
    const planId = S.planId;
    const children = await GET(`/api/plans/${planId}/card-children`);
    if (S.planId !== planId) return;
    S.children = children || {};
    flow.setChildren(S.children);
    const expanded = flow.nodes.find(node => node.children_expanded);
    if (expanded) setTimeout(() => flow.revealNode(expanded.node_id), 60);
  }

  function openChildCreator(cardId) {
    const card = S.cards[cardId];
    if (!card) return;
    $("childId").value = "";
    $("childParentId").value = cardId;
    $("childKind").value = card.type === "meal" ? "dish" : "activity";
    $("childTitle").value = "";
    $("childDetails").value = "";
    $("childSource").value = "";
    $("childModalTitle").textContent = `添加子卡片 · ${card.title}`;
    showModal("modalChild");
    setTimeout(() => $("childTitle").focus(), 50);
  }

  function openChildEditor(cardId, child) {
    $("childId").value = child.child_id;
    $("childParentId").value = cardId;
    $("childKind").value = child.kind || "generic";
    $("childTitle").value = child.title || "";
    $("childDetails").value = child.details || "";
    $("childSource").value = (child.source_urls || [])[0] || "";
    $("childModalTitle").textContent = `编辑子卡片 · ${child.title}`;
    showModal("modalChild");
    setTimeout(() => $("childTitle").focus(), 50);
  }

  async function saveChildFromModal() {
    const childId = $("childId").value;
    const cardId = $("childParentId").value;
    const title = $("childTitle").value.trim();
    if (!title) { alert("请填写子卡片标题"); return; }
    const source = $("childSource").value.trim();
    const existing = (S.children[cardId] || []).find(child => child.child_id === childId);
    const body = {
      kind: $("childKind").value,
      title,
      details: $("childDetails").value.trim(),
      source_urls: source ? [source] : [],
      order_index: existing ? existing.order_index : (S.children[cardId] || []).length,
    };
    $("childSave").disabled = true;
    try {
      if (childId) await PATCH(`/api/children/${encodeURIComponent(childId)}`, body);
      else await POST(`/api/cards/${encodeURIComponent(cardId)}/children`, body);
      await refreshChildren();
      hideModal("modalChild");
      setSaveState("子卡片已保存");
    } catch (error) {
      alert("子卡片保存失败：" + error.message);
    } finally {
      $("childSave").disabled = false;
    }
  }

  async function deleteChild(cardId, child) {
    if (!confirm(`删除子卡片「${child.title}」？主卡片和行程不会改变。`)) return;
    try {
      await DEL(`/api/children/${encodeURIComponent(child.child_id)}`);
      await refreshChildren();
      setSaveState("子卡片已删除");
    } catch (error) {
      alert("子卡片删除失败：" + error.message);
    }
  }

  async function saveChildrenExpanded(nodeId, expanded) {
    const node = S.canvas.nodes.find(item => item.node_id === nodeId);
    const flowNode = flow.nodes.find(item => item.node_id === nodeId);
    const previous = !expanded;
    pushHistory();
    if (node) node.children_expanded = expanded;
    try {
      const request = async () => PUT(`/api/canvas/nodes/${encodeURIComponent(nodeId)}/children-state`, { expanded });
      S.savePromise = S.savePromise.catch(() => {}).then(request);
      await S.savePromise;
      setSaveState("已保存");
    } catch (error) {
      if (node) node.children_expanded = previous;
      if (flowNode) flowNode.children_expanded = previous;
      flow.render();
      setSaveState("展开状态保存失败");
      alert(error.message);
    }
  }

  /* ---------------- 发送消息 / SSE ---------------- */
  async function sendMessage(overrideText = null) {
    const text = typeof overrideText === "string" ? overrideText.trim() : $("inputBox").value.trim();
    if (!text || S.streaming) return;
    if (!S.planId || !S.convId) {
      if (!S.planId) { alert("请先新建一个计划（左上角「＋ 新建」）"); return; }
      await createConversation();
    }
    document.querySelectorAll("#messages .intake-actions").forEach(actions => actions.remove());
    $("inputBox").value = "";
    $("emptyHint") && ($("emptyHint").style.display = "none");
    $("messages").insertAdjacentHTML("beforeend",
      `<div class="msg user"><div class="bubble">${esc(text)}</div></div>`);

    const div = document.createElement("div");
    div.className = "msg assistant";
    div.innerHTML = `<div class="bubble"><div class="stage-line hidden"></div><span class="stream-text"></span><span class="caret">&nbsp;</span></div>`;
    $("messages").appendChild(div);
    const stageEl = div.querySelector(".stage-line");
    scrollChat(true);

    S.streaming = true;
    const sendButton = $("btnSend");
    sendButton.disabled = true;
    sendButton.dataset.originalText = sendButton.textContent;
    sendButton.textContent = "思考中…";
    const streamEl = div.querySelector(".stream-text");
    let newCards = [];
    let pendingPreview = null;
    let pendingIntake = null;
    let appliedPreview = false;

    try {
      const res = await fetch(`/api/conversations/${S.convId}/messages`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: text }),
      });
      if (!res.ok || !res.body) throw new Error("HTTP " + res.status);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n\n")) >= 0) {
          const block = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          const ev = parseSseBlock(block);
          if (!ev) continue;
          if (ev.event === "meta" && ev.data.action === "apply_preview") appliedPreview = true;
          if (ev.event === "token") {
            if (!stageEl.classList.contains("hidden")) stageEl.classList.add("hidden");
            streamEl.textContent += ev.data;
            scrollChat();
          } else if (ev.event === "stage") {
            stageEl.textContent = ev.data.text || "";
            stageEl.classList.remove("hidden");
            scrollChat();
          } else if (ev.event === "cards") {
            for (const c of ev.data) { S.cards[c.card_id] = c; newCards.push(c); }
            if (ev.data.some(c => c.status === "candidate")) {
              $("btnInit").textContent = "一键修改";
              S.pendingModification = true;
            }
          } else if (ev.event === "intake") {
            pendingIntake = ev.data;
          } else if (ev.event === "preview") {
            pendingPreview = ev.data;
          } else if (ev.event === "routes") {
            for (const r of ev.data) S.routes[r.route_id] = r;
          } else if (ev.event === "canvas") {
            S.canvas = ev.data;
            await reloadRoutes();
            flow.setData(S.canvas, S.cards, S.routes, S.children);
            flow.fitView();
            renderCardLib();
          } else if (ev.event === "suggestions") {
            renderSuggestPanel(ev.data);
          } else if (ev.event === "error") {
            streamEl.textContent += `\n⚠️ ${ev.data.message || "出错了"}`;
          }
        }
      }
    } catch (e) {
      streamEl.textContent += `\n⚠️ 连接失败：${e.message}`;
      showToast(`暂时无法完成请求：${e.message}`, "error");
    }

    await refreshCurrentPlan().catch(() => {});
    if (newCards.length) flow.render();
    if (S.convId) {
      const convs = await GET(`/api/plans/${S.planId}/conversations`).catch(() => []);
      renderConvList(convs);
    }
    div.querySelector(".caret").remove();
    S.streaming = false;
    sendButton.disabled = false;
    sendButton.textContent = sendButton.dataset.originalText || "发送";
    if (appliedPreview) {
      await selectConversation(S.convId);
      showToast("预览已应用，画板和路线已更新。", "success");
      scrollChat(true);
      return;
    }
    if (newCards.length) {
      const strip = document.createElement("div");
      strip.className = "cards-strip";
      newCards.filter(c => !c.is_anchor).forEach(c => strip.appendChild(renderCardEl(c)));
      $("messages").appendChild(strip);
    }
    if (pendingIntake && pendingIntake.active) renderIntakeActions($("messages"), pendingIntake);
    if (pendingPreview) renderItineraryPreview($("messages"), pendingPreview, pendingPreview.message_id);
    if (newCards.length || pendingPreview) flow.fitView();
    if (pendingPreview) showToast("预览已生成，确认后才会更新画板。", "info");
    else if (newCards.length) showToast("内容已更新，可以在画板和地图中继续调整。", "success");
    scrollChat(true);
  }

  function parseSseBlock(block) {
    let event = "message", dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return null;
    let data = dataLines.join("\n");
    try { data = JSON.parse(data); } catch (e) { /* plain text token */ }
    return { event, data };
  }

  /* ---------------- 画板操作 ---------------- */
  function pushHistory() {
    S.undoStack.push(JSON.stringify({ nodes: S.canvas.nodes, edges: S.canvas.edges }));
    if (S.undoStack.length > 60) S.undoStack.shift();
    S.redoStack = [];
  }

  async function undo() {
    if (!S.undoStack.length) return;
    S.redoStack.push(JSON.stringify({ nodes: S.canvas.nodes, edges: S.canvas.edges }));
    const snap = JSON.parse(S.undoStack.pop());
    await saveCanvas(snap.nodes, snap.edges, false, "undo");
  }

  async function redo() {
    if (!S.redoStack.length) return;
    S.undoStack.push(JSON.stringify({ nodes: S.canvas.nodes, edges: S.canvas.edges }));
    const snap = JSON.parse(S.redoStack.pop());
    await saveCanvas(snap.nodes, snap.edges, false, "redo");
  }

  function setSaveState(t) {
    $("saveState").textContent = t;
    if (t && /失败|错误/.test(t)) showToast(t, "error");
  }

  async function saveCanvas(nodes, edges, push, source = "canvas") {
    if (!S.planId) return;
    const planId = S.planId;
    if (push !== false) pushHistory();
    setSaveState("保存中…");
    const body = JSON.parse(JSON.stringify({ nodes: nodes || flow.nodes, edges: edges || S.canvas.edges, source }));
    const task = async () => {
    const canvas = await PUT(`/api/plans/${planId}/canvas`, body);
    const cards = await GET(`/api/plans/${planId}/cards`);
    if (S.planId !== planId) return;
    S.canvas = canvas;
    S.cards = Object.fromEntries(cards.map(c => [c.card_id, c]));
    renderCardLib();
    flow.setData(S.canvas, S.cards, S.routes, S.children);
    queueMapRefresh();
    setSaveState("已保存");
    };
    S.savePromise = S.savePromise.catch(() => {}).then(task);
    return S.savePromise;
  }

  function queueSave(nodes, edges) {
    S.canvas = { nodes, edges };
    setSaveState("保存中…");
    clearTimeout(S.saveTimer);
    S.saveTimer = setTimeout(() => {
      S.saveTimer = null;
      saveCanvas(null, null, false).catch(() => setSaveState("保存失败，请重试"));
    }, 600);
  }

  async function saveNodePositions(nodes) {
    if (!S.planId) return;
    clearTimeout(S.saveTimer);
    await saveCanvas(nodes, S.canvas.edges);
  }

  async function initCanvas() {
    if (!S.planId) { alert("先选择计划"); return; }
    clearTimeout(S.saveTimer);
    pushHistory();
    try {
      S.canvas = await POST(`/api/plans/${S.planId}/canvas/init`);
    } catch (err) {
      setSaveState("修改未应用");
      alert(err.message);
      return;
    }
    const cards = await GET(`/api/plans/${S.planId}/cards`);
    S.cards = Object.fromEntries(cards.map(c => [c.card_id, c]));
    renderCardLib();
    S.pendingModification = false;
    $("btnInit").textContent = "一键整理";
    await reloadRoutes();
    flow.setData(S.canvas, S.cards, S.routes, S.children);
    flow.fitView();
    queueMapRefresh();
    setSaveState("已保存");
  }

  async function handleConnect(fromNodeId, toNodeId, confirmed) {
    if (!S.planId) return;
    const plan = await GET(`/api/plans/${S.planId}`);
    const mode = plan.transit_preference || "auto";
    const fromNode = S.canvas.nodes.find(n => n.node_id === fromNodeId);
    const toNode = S.canvas.nodes.find(n => n.node_id === toNodeId);
    if (!fromNode || !toNode) return;
    const dup = S.canvas.edges.some(e => e.from_node_id === fromNodeId && e.to_node_id === toNodeId);
    if (dup) return;
    setSaveState("算路线中…");
    try {
      const route = await POST("/api/routes", {
        plan_id: S.planId,
        from_card_id: fromNode.card_id,
        to_card_id: toNode.card_id,
        mode,
      });
      S.routes[route.route_id] = route;
      pushHistory();
      S.canvas.edges.push({ edge_id: "edge_" + Math.random().toString(16).slice(2, 12), from_node_id: fromNodeId, to_node_id: toNodeId, route_id: route.route_id });
      await saveCanvas(S.canvas.nodes, S.canvas.edges, false);
    } catch (e) {
      setSaveState("路线失败");
      alert("算路线失败：" + e.message);
    }
  }

  async function changeTransport(edgeId, mode) {
    const planId = S.planId;
    const edge = S.canvas.edges.find(e => e.edge_id === edgeId);
    if (!edge) return;
    const from = S.canvas.nodes.find(n => n.node_id === edge.from_node_id);
    const to = S.canvas.nodes.find(n => n.node_id === edge.to_node_id);
    clearTimeout(S.saveTimer);
    flow.root.inert = true;
    setSaveState("更新交通中…");
    $("btnSuggest").disabled = true;
    try {
      const route = await POST("/api/routes", { plan_id: planId,
        from_card_id: from.card_id, to_card_id: to.card_id, mode, user_selected: true });
      if (S.planId !== planId) return;
      S.routes[route.route_id] = route;
      const edges = S.canvas.edges.map(e => e.edge_id === edgeId ? { ...e, route_id: route.route_id } : e);
      await saveCanvas(flow.nodes, edges);
      queueMapRefresh();
    } catch (err) {
      if (S.planId === planId) flow.setData(S.canvas, S.cards, S.routes, S.children);
      setSaveState("交通修改失败");
      alert(err.message);
    } finally { flow.root.inert = false; $("btnSuggest").disabled = false; }
  }

  /* ---------------- 建议 ---------------- */
  async function askSuggest() {
    if (!S.planId) { alert("先选择计划"); return; }
    const planId = S.planId;
    const button = $("btnSuggest");
    button.disabled = true;
    clearTimeout(S.saveTimer);
    try {
      await saveCanvas(flow.nodes, S.canvas.edges, false);
      const res = await POST(`/api/plans/${planId}/canvas/suggest`);
      if (S.planId === planId) renderSuggestPanel(res.suggestions, res.facts);
    } catch (err) {
      if (S.planId === planId) renderSuggestPanel([{ severity: "warn", text: "暂时无法检查行程：" + err.message }]);
    } finally { button.disabled = false; }
  }

  function renderSuggestPanel(suggestions, facts) {
    const panel = $("suggestPanel");
    panel.classList.remove("hidden");
    panel.innerHTML = "<h4>💡 行程体检建议" + (facts ? "（按当前画板计算）" : "") + "</h4>";
    if (facts) panel.insertAdjacentHTML("beforeend", `<p>${esc(facts)}</p>`);
    if (!suggestions || !suggestions.length) {
      panel.innerHTML += "<div class='sug-row'><span class='sev info'></span><span class='txt'>暂无建议：画板上还没有安排，或当前节奏正常。</span></div>";
      return;
    }
    for (const sug of suggestions) {
      const row = document.createElement("div");
      row.className = "sug-row";
      row.innerHTML = `<span class="sev ${sug.severity}"></span><span class="txt">${esc(sug.text)}</span>
        <button class="adopt">采纳</button>`;
      row.querySelector(".adopt").onclick = (e) => {
        e.target.textContent = "已采纳 ✓";
        e.target.classList.add("done");
        e.target.disabled = true;
        if (sug.action && sug.action.kind === "set_stay" && sug.action.node_id) {
          const node = S.canvas.nodes.find(n => n.node_id === sug.action.node_id);
          if (node) {
            pushHistory();
            node.stay_minutes_override = sug.action.minutes;
            saveCanvas(S.canvas.nodes, S.canvas.edges, false);
          }
        }
      };
      panel.appendChild(row);
    }
  }

  /* ---------------- 时间窗弹窗 ---------------- */
  function openWindowsModal() {
    if (!S.planId) { alert("先选择计划"); return; }
    const plan = S.plans.find(p => p.plan_id === S.planId);
    const wins = (plan && plan.day_windows) || [];
    $("windowsList").innerHTML = "";
    if (!wins.length) addWindowRow(1);
    wins.forEach(w => addWindowRow(w.day, w.start, w.end));
    showModal("modalWindows");
  }

  function addWindowRow(day, start, end) {
    const row = document.createElement("div");
    row.className = "win-row";
    row.innerHTML = `<span class="wd">第 ${day} 天</span>
      <input type="time" class="ws" value="${start || "09:00"}">
      <span>→</span>
      <input type="time" class="we" value="${end || "20:00"}">
      <button class="wdel" title="删除">✕</button>`;
    row.querySelector(".wdel").onclick = () => row.remove();
    $("windowsList").appendChild(row);
  }

  async function saveWindows() {
    const plan = S.plans.find(p => p.plan_id === S.planId);
    const existing = plan?.day_windows || [];
    const rows = [...document.querySelectorAll(".win-row")].map((r, i) => ({
      day: i + 1,
      start: r.querySelector(".ws").value || "09:00",
      end: r.querySelector(".we").value || "20:00",
      ...(existing[i]?.lodging_only ? { lodging_only: true } : {}),
      ...(existing[i]?.end_after_lunch ? { end_after_lunch: true } : {}),
    }));
    await patchPlan({ day_windows: rows });
    hideModal("modalWindows");
  }

  /* ---------------- PDF ---------------- */
  async function exportPdf() {
    if (!S.planId) { alert("先选择计划"); return; }
    const res = await fetch(`/api/plans/${S.planId}/export.pdf`);
    if (res.headers.get("content-type")?.includes("json")) {
      const data = await res.json();
      const w = window.open("", "_blank");
      w.document.write(data.html || `<pre>${esc(data.error)}</pre>`);
      w.document.close();
      w.onload = () => setTimeout(() => w.print(), 300);
      setTimeout(() => { try { w.print(); } catch (e) { /* user prints manually */ } }, 800);
      return;
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "行程单.pdf"; a.click();
    URL.revokeObjectURL(url);
  }

  /* ---------------- 地图模式 ---------------- */
  function setWorkspaceMode(mode) {
    const chat = mode === "chat";
    const photo = mode === "photo";
    $("workbench").classList.toggle("chat-mode", chat);
    $("workbench").classList.toggle("photo-mode", photo);
    [["tabInspiration", "inspiration"], ["tabPhoto", "photo"], ["tabChat", "chat"]].forEach(([id, name]) => {
      const tab = $(id);
      if (!tab) return;
      tab.classList.toggle("active", mode === name);
      tab.setAttribute("aria-selected", String(mode === name));
    });
    $("conversationPanel").open = chat;
    $("mapPreview").hidden = mode !== "inspiration";
    if (chat) setTimeout(() => $("chatScroll").scrollTop = $("chatScroll").scrollHeight, 0);
    else if (tmap) tmap.invalidate();
  }

  const CANVAS_ONLY_BTNS = ["btnAddCard", "btnZoomOut", "btnZoomFit", "btnZoomIn", "btnUndo", "btnRedo"];

  async function setViewMode(mode) {
    S.viewMode = mode === "map" ? "map" : "canvas";
    const isMap = S.viewMode === "map";
    $("canvasWrap").classList.toggle("hidden", isMap);
    (isMap ? $("canvascol") : $("mapPreviewHost")).appendChild($("mapWrap"));
    $("mapWrap").classList.remove("hidden");
    $("btnCanvasMode").setAttribute("aria-pressed", String(!isMap));
    $("btnModeToggle").setAttribute("aria-pressed", String(isMap));
    $("btnExpandMap").textContent = isMap ? "地图已在右侧展开" : "展开地图";
    $("btnModeToggle").textContent = "地图";
    $("btnModeToggle").title = isMap
      ? "切回卡片画板"
      : "切换到地图模式：显示各卡片对应地点与真实道路导航路线";
    CANVAS_ONLY_BTNS.forEach(id => $(id).classList.toggle("hidden", isMap));
    $("saveState").classList.toggle("hidden", isMap);
    if (!isMap && flow) flow.fitView();
    await refreshMap();
  }

  /* 地图数据要跑真实路径规划，比较慢；频繁改动时合并成一次请求 */
  function queueMapRefresh() {
    clearTimeout(S.mapTimer);
    S.mapTimer = setTimeout(() => refreshMap(), 500);
  }

  async function refreshMap() {
    if (!tmap) return;
    if (!tmap.ensure()) {
      tmap.notice("<b>地图组件未加载</b><p>请确认 web/static/vendor/leaflet/ 下的文件存在。</p>");
      return;
    }
    tmap.invalidate();
    if (!S.planId) {
      tmap.notice("<b>先选择一个计划</b><p>地图会显示该计划里每张卡片对应的地点，并用真实道路路线把它们连起来。</p>");
      return;
    }
    if (S.mapBusy) { queueMapRefresh(); return; }

    if (!S.mapCfg) {
      try {
        S.mapCfg = await GET("/api/map/config");
      } catch (err) {
        tmap.notice("<b>读取地图配置失败</b><p>" + esc(err.message) + "</p>");
        return;
      }
    }

    const planId = S.planId;
    S.mapBusy = true;
    $("mapLoading").classList.remove("hidden");
    try {
      const data = await GET(`/api/plans/${planId}/map`);
      if (S.planId !== planId) return;
      tmap.render(data, S.mapCfg);
    } catch (err) {
      if (S.planId === planId) tmap.notice("<b>地图数据加载失败</b><p>" + esc(err.message) + "</p>");
    } finally {
      S.mapBusy = false;
      if (S.planId === planId) $("mapLoading").classList.add("hidden");
      else queueMapRefresh(); // 新计划等待旧请求结束后再刷新。
    }
  }

  /* 信息窗里点「在卡片模式中定位」→ 切回画板并聚焦这张卡片 */
  function locateCardInCanvas(cardId) {
    const node = S.canvas.nodes.find(n => n.card_id === cardId);
    setViewMode("canvas");
    if (node) setTimeout(() => flow.focusNode(node.node_id), 60);
  }

  /* ---------------- 小屏 Tab ---------------- */
  function buildTabbar() {
    const bar = document.createElement("div");
    bar.id = "tabbar";
    bar.innerHTML = `
      <button data-tab="side">计划</button>
      <button data-tab="chat">灵感</button>
      <button data-tab="canvas">画板</button>`;
    document.body.appendChild(bar);
    bar.querySelectorAll("button").forEach(b => b.onclick = () => setTab(b.dataset.tab));
    document.body.dataset.tab = "chat";
  }

  function setTab(tab) {
    document.body.dataset.tab = tab;
    document.querySelectorAll("#tabbar button").forEach(b => b.classList.toggle("on", b.dataset.tab === tab));
    if (tmap) tmap.invalidate();
    if (tab === "canvas") setTimeout(() => {
      if (S.viewMode === "map" && tmap) tmap.invalidate();
      else flow.fitView();
    }, 50);
  }

  /* ---------------- 工具 ---------------- */
  function compactTitle(value, fallback = "未命名", max = 18) {
    const text = String(value || "").trim().replace(/\s+/g, " ") || fallback;
    return text.length > max ? text.slice(0, max - 1) + "…" : text;
  }

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  function fmtText(t) {
    return esc(t).replace(/\n/g, "<br>");
  }
  function typeName(t) {
    return { attraction: "景点", meal: "餐厅", hotel: "住宿" }[t] || t;
  }
  function scrollChat(force) {
    const el = $("chatScroll");
    if (force || el.scrollHeight - el.scrollTop - el.clientHeight < 140) el.scrollTop = el.scrollHeight;
  }
  function showModal(id) { $(id).classList.remove("hidden"); }
  function hideModal(id) { $(id).classList.add("hidden"); }

  boot().catch(err => console.error(err));
})();
