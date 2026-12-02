/* FlowCanvas —— 自研动物节点画板（零依赖）
 * 有向边决定日内行程顺序；节点坐标只负责显示，拖动不重排、不重算路线。
 * 支持拖动、拉线、平移缩放、子卡片手风琴、详情浮层、脚印轻踏及视觉游荡。
 * 游荡只修改独立视觉偏移，不持久化，也不请求路线；拖拽使用 setPointerCapture。
 * 回调：onConnect, onPositions, onStayChange, onDeleteNode, child CRUD 与展开状态。 */
(function () {
  "use strict";

  const MODE_ICON = { walk: "🚶", bike: "🚲", transit: "🚌", drive: "🚗" };
  const NODE_W = 248;

  class FlowCanvas {
    constructor(rootEl, opts) {
      this.root = rootEl;
      this.opts = opts || {};
      this.nodes = [];              // {node_id, card_id, x, y, stay_minutes_override}
      this.edges = [];              // {edge_id, from_node_id, to_node_id, route_id}
      this.cards = {};              // card_id -> card
      this.children = {};           // card_id -> editable child cards
      this.routes = {};             // route_id -> route
      this.wander = new Map();      // node_id -> transient visual offset; never persisted
      this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
      this.lastWanderTime = 0;
      this.accordionObserver = typeof ResizeObserver === "function" ? new ResizeObserver(() => this._layoutEdges()) : null;
      this.pan = { x: 30, y: 20 };
      this.k = 0.9;
      this.selected = null;
      this.nodeEls = {};            // node_id -> DOM 元素（锚点按真实尺寸测量）
      this.edgeEls = [];            // [{edge, path, label}] 结构变化时重建，拖动时只挪位置
      this.cardTooltip = null;
      this.tooltipHideTimer = 0;

      this.svg = this.root.querySelector("#edgeSvg");
      this.svg.innerHTML = '<g id="edgeG"></g><defs></defs>';
      this.edgeG = this.svg.querySelector("#edgeG");
      this.nodeLayer = this.root.querySelector("#nodeLayer");

      this._bindBase();
      this._startWander();
      this.render();
    }

    /* ---------------- 数据设置 ---------------- */
    setData(canvasData, cards, routes, children) {
      this.nodes = (canvasData && canvasData.nodes ? canvasData.nodes : []).map(n => ({ ...n }));
      this.edges = (canvasData && canvasData.edges ? canvasData.edges : []).map(e => ({ ...e }));
      this.cards = cards || {};
      if (children) this.children = children;
      const liveIds = new Set(this.nodes.map(n => n.node_id));
      for (const id of this.wander.keys()) if (!liveIds.has(id)) this.wander.delete(id);
      this.routes = routes || {};
      this.selected = null;
      this.render();
    }

    setChildren(children) {
      this.children = children || {};
      this.render();
    }

    ensureClearance() {
      const ordered = [...this.nodes].sort((a, b) => a.y - b.y || a.x - b.x || a.node_id.localeCompare(b.node_id));
      let changed = false;
      for (let pass = 0; pass < ordered.length; pass++) {
        let moved = false;
        for (let i = 0; i < ordered.length; i++) {
          for (let j = i + 1; j < ordered.length; j++) {
            const a = ordered[i], b = ordered[j];
            const sa = this._nodeSize(a), sb = this._nodeSize(b);
            const overlapX = Math.min(a.x + sa.w, b.x + sb.w) - Math.max(a.x, b.x);
            const overlapY = Math.min(a.y + sa.h, b.y + sb.h) - Math.max(a.y, b.y);
            if (overlapX > -30 && overlapY > -30) {
              b.y = a.y + sa.h + 36;
              changed = moved = true;
            }
          }
        }
        if (!moved) break;
      }
      return changed;
    }

    toWorld(clientX, clientY) {
      const r = this.root.getBoundingClientRect();
      return { x: (clientX - r.left - this.pan.x) / this.k, y: (clientY - r.top - this.pan.y) / this.k };
    }

    worldCenter() {
      const r = this.root.getBoundingClientRect();
      return {
        x: (r.width / 2 - this.pan.x) / this.k,
        y: (r.height / 2 - this.pan.y) / this.k,
      };
    }

    /* ---------------- 基础交互：平移 / 缩放 ---------------- */
    _bindBase() {
      let panning = null;
      this.root.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        if (e.target.closest(".fnode") || e.target.closest(".fedge-label") || e.target.closest(".fedge-hit")) return;
        this._hideTooltip();
        panning = { x: e.clientX - this.pan.x, y: e.clientY - this.pan.y };
        this.root.classList.add("panning");
        this.root.setPointerCapture(e.pointerId);
      });
      this.root.addEventListener("pointermove", (e) => {
        if (!panning) return;
        this.pan.x = e.clientX - panning.x;
        this.pan.y = e.clientY - panning.y;
        this._applyTransform();
      });
      const endPan = () => { panning = null; this.root.classList.remove("panning"); };
      this.root.addEventListener("pointerup", endPan);
      this.root.addEventListener("pointercancel", endPan);

      this.root.addEventListener("wheel", (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
        const old = this.k;
        this.k = Math.min(2.2, Math.max(0.25, this.k * factor));
        const r = this.root.getBoundingClientRect();
        const cx = e.clientX - r.left, cy = e.clientY - r.top;
        this.pan.x = cx - ((cx - this.pan.x) / old) * this.k;
        this.pan.y = cy - ((cy - this.pan.y) / old) * this.k;
        this._applyTransform();
      }, { passive: false });

      window.addEventListener("resize", () => {
        this._applyTransform();
        clearTimeout(this.resizeTimer);
        this.resizeTimer = setTimeout(() => {
          if (this.nodes.length) this.fitView();
        }, 160);
      });
    }

    zoomBy(factor) {
      const r = this.root.getBoundingClientRect();
      const cx = r.width / 2, cy = r.height / 2;
      const old = this.k;
      this.k = Math.min(2.2, Math.max(0.25, this.k * factor));
      this.pan.x = cx - ((cx - this.pan.x) / old) * this.k;
      this.pan.y = cy - ((cy - this.pan.y) / old) * this.k;
      this._applyTransform();
    }

    fitView() {
      if (!this.nodes.length) return;
      let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
      for (const n of this.nodes) {
        const s = this._nodeSize(n);
        const p = this._nodePosition(n);
        minX = Math.min(minX, p.x); minY = Math.min(minY, p.y);
        maxX = Math.max(maxX, p.x + s.w); maxY = Math.max(maxY, p.y + s.h);
      }
      const r = this.root.getBoundingClientRect();
      const pad = 40;
      this.k = Math.min(1.2, Math.max(0.25, Math.min((r.width - pad * 2) / (maxX - minX), (r.height - pad * 2) / (maxY - minY))));
      this.pan.x = pad - minX * this.k + (r.width - pad * 2 - (maxX - minX) * this.k) / 2;
      this.pan.y = pad - minY * this.k + (r.height - pad * 2 - (maxY - minY) * this.k) / 2;
      this._applyTransform();
    }

    _applyTransform() {
      this._hideCardTooltip();
      const t = `translate(${this.pan.x}px, ${this.pan.y}px) scale(${this.k})`;
      this.nodeLayer.style.transform = t;
      this.edgeG.setAttribute("transform", `translate(${this.pan.x} ${this.pan.y}) scale(${this.k})`);
    }

    /* ---------------- 渲染 ---------------- */
    render() {
      this._hideCardTooltip();
      const { startTimes, overruns } = this._timing();
      this.startTimes = startTimes;
      this.opts.onTimeWindowOverruns?.(overruns);
      this.accordionObserver?.disconnect();
      this.nodeLayer.innerHTML = "";
      this.nodeEls = {};
      this.edgeEls = [];
      for (const n of this.nodes) this._renderNode(n);
      this._renderEdges();
      this._applyTransform();
      document.getElementById("canvasEmpty").style.display = this.nodes.length ? "none" : "flex";
    }

    _renderNode(n) {
      const card = this.cards[n.card_id] || {};
      const children = this.children[n.card_id] || [];
      const stay = Number(n.stay_minutes_override ?? card.stay_minutes ?? 90);
      const el = document.createElement("div");
      el.className = "fnode" + (this.selected === n.node_id ? " selected" : "");
      el.dataset.nodeId = n.node_id;
      el.style.left = n.x + "px";
      el.style.top = n.y + "px";
      const visual = this._wanderState(n.node_id);
      el.style.transform = `translate(${visual.dx}px, ${visual.dy}px)`;

      const remove = document.createElement("button");
      remove.className = "node-del";
      remove.type = "button";
      remove.textContent = "✕";
      remove.title = "从画板移除（卡片转入备选）";
      el.appendChild(remove);

      const figure = window.AnimalPaper.create(card, children, !!n.children_expanded);
      const start = document.createElement("p");
      start.className = "animal-tooltip-line animal-start-time";
      start.textContent = `行程开始：${this.startTimes[n.node_id] || "待连接"}`;
      figure.root.querySelector(".animal-tooltip").appendChild(start);
      el.appendChild(figure.root);
      this.accordionObserver?.observe(figure.accordion);

      if (card.inspiration) {
        const evidence = document.createElement("button");
        evidence.className = "inspiration-origin animal-evidence";
        evidence.type = "button";
        evidence.textContent = "依据";
        evidence.title = "查看该地点的素材与推荐依据";
        evidence.onpointerdown = event => event.stopPropagation();
        evidence.onclick = event => {
          event.stopPropagation();
          window.InspirationPanel.showPoi(card.inspiration.poi_id);
        };
        el.appendChild(evidence);
      }

      const controls = document.createElement("div");
      controls.className = "animal-node-controls";
      const expand = document.createElement("button");
      expand.className = "animal-expand";
      expand.type = "button";
      expand.dataset.nodeId = n.node_id;
      expand.setAttribute("aria-expanded", String(!!n.children_expanded));
      expand.textContent = `${n.children_expanded ? "收起" : "展开"} · ${children.length}`;
      const stayEdit = document.createElement("span");
      stayEdit.className = "stay-edit";
      const minus = document.createElement("button");
      minus.className = "stay-minus";
      minus.type = "button";
      minus.textContent = "−";
      minus.title = "减少停留";
      const value = document.createElement("b");
      value.className = "stay-val";
      value.textContent = stay;
      const unit = document.createElement("span");
      unit.textContent = "分";
      const plus = document.createElement("button");
      plus.className = "stay-plus";
      plus.type = "button";
      plus.textContent = "＋";
      plus.title = "增加停留";
      stayEdit.append(minus, value, unit, plus);
      controls.append(expand, stayEdit);
      el.appendChild(controls);

      const outHandle = document.createElement("div");
      outHandle.className = "handle out";
      outHandle.title = "拖动到另一张卡片连线";
      const inHandle = document.createElement("div");
      inHandle.className = "handle in";
      el.append(outHandle, inHandle);
      this.nodeLayer.appendChild(el);
      this.nodeEls[n.node_id] = el;
      this._bindNode(el, n);
      window.AnimalPaper.ambient(figure.root);
    }

    _orderedDayNodes(dayNodes) {
      const remaining = new Map(dayNodes.map(node => [node.node_id, node]));
      const original = new Map(dayNodes.map(node => [node.node_id, node]));
      const edges = this.edges.filter(edge => original.has(edge.from_node_id) && original.has(edge.to_node_id) && edge.from_node_id !== edge.to_node_id);
      const priority = node => [Number(this.cards[node.card_id]?.slot_index || 0), String(node.node_id)];
      const compare = (a, b) => priority(a)[0] - priority(b)[0] || priority(a)[1].localeCompare(priority(b)[1]);
      const nodes = [];
      const incoming = [];
      while (remaining.size) {
        const starts = [...remaining.values()].filter(node => !edges.some(edge => edge.to_node_id === node.node_id && remaining.has(edge.from_node_id)));
        let current = (starts.length ? starts : [...remaining.values()]).sort(compare)[0];
        let incomingEdge = null;
        while (current) {
          remaining.delete(current.node_id);
          nodes.push(current);
          incoming.push(incomingEdge);
          const outgoing = edges.filter(edge => edge.from_node_id === current.node_id).sort((a, b) => {
            const targetOrder = compare(original.get(a.to_node_id), original.get(b.to_node_id));
            return targetOrder || String(a.edge_id).localeCompare(String(b.edge_id));
          });
          if (!outgoing.length) break;
          const next = outgoing[0];
          if (!remaining.has(next.to_node_id)) break;
          incomingEdge = next;
          current = remaining.get(next.to_node_id);
        }
      }
      return { nodes, incoming };
    }

    _timing() {
      const startTimes = {};
      const overruns = [];
      const groups = {};
      const windows = this.opts.dayWindows ? this.opts.dayWindows() : [];
      const toMinutes = (time) => {
        const [h, m] = time.split(":").map(Number);
        return h * 60 + m;
      };
      for (const node of this.nodes) (groups[this.cards[node.card_id]?.day || 1] ||= []).push(node);
      for (const [day, dayNodes] of Object.entries(groups)) {
        const { nodes, incoming: orderedIncoming } = this._orderedDayNodes(dayNodes);

        const currentWindow = windows.find(w => Number(w.day) === Number(day));
        const start = toMinutes(currentWindow?.start || "09:00");
        const end = toMinutes(currentWindow?.end || "20:00");
        const stays = nodes.map(node => {
          // Older canvases can return a stay override as a string.
          const stay = Number(node.stay_minutes_override ?? this.cards[node.card_id]?.stay_minutes ?? 90);
          return Number.isFinite(stay) ? stay : 90;
        });
        const incoming = nodes.map((node, i) => {
          if (!i) return null;
          const edge = orderedIncoming[i];
          return edge ? this.routes[edge.route_id] : null;
        });
        // Even with missing routes, the known duration can already exceed the window.
        const total = stays.reduce((sum, stay, i) => sum + stay + Number(incoming[i]?.duration_min || 0), 0);
        if (end > start && start + total > end) {
          overruns.push({ day: Number(day), minutes: start + total - end });
        }

        const savedScheduleValid = nodes.every((node, i) => {
          const schedule = this.cards[node.card_id]?.inspiration?.schedule;
          if (!schedule || schedule.sequence !== i || schedule.day !== Number(day)
              || stays[i] !== schedule.stay_minutes
              || schedule.day_window?.start !== currentWindow?.start || schedule.day_window?.end !== currentWindow?.end) return false;
          return !i || (incoming[i] && incoming[i].duration_min === schedule.incoming_duration_min);
        });
        let minutes = start;
        for (let i = 0; i < nodes.length; i++) {
          const node = nodes[i];
          if (savedScheduleValid) { startTimes[node.node_id] = this.cards[node.card_id].inspiration.schedule.start; continue; }
          if (i) {
            minutes = minutes === null || !incoming[i] ? null : minutes + stays[i - 1] + Number(incoming[i].duration_min || 0);
          }
          startTimes[node.node_id] = minutes === null ? "待连接" :
            (minutes >= 1440 ? `+${Math.floor(minutes / 1440)}天 ` : "")
            + String(Math.floor(minutes / 60) % 24).padStart(2, "0") + ":" + String(minutes % 60).padStart(2, "0");
        }
      }
      return { startTimes, overruns };
    }

    /* 锚点 = 手柄圆点的真实圆心（按节点实际渲染尺寸测量，保证连线端点与卡片点重合） */
    _wanderState(nodeId) {
      if (!this.wander.has(nodeId)) {
        this.wander.set(nodeId, { dx: 0, dy: 0, vx: 0, vy: 0, tx: 0, ty: 0, nextTarget: 0, paused: false, dragging: false });
      }
      return this.wander.get(nodeId);
    }

    _nodePosition(n) {
      const visual = this._wanderState(n.node_id);
      return { x: n.x + visual.dx, y: n.y + visual.dy };
    }

    _nodeSize(n) {
      const el = this.nodeEls[n.node_id];
      if (el) return { w: el.offsetWidth, h: el.offsetHeight };
      return { w: NODE_W, h: 320 };
    }

    _anchorOut(n) {
      const s = this._nodeSize(n);
      const p = this._nodePosition(n);
      return { x: p.x + s.w + 1.5, y: p.y + s.h / 2 };
    }

    _anchorIn(n) {
      const s = this._nodeSize(n);
      const p = this._nodePosition(n);
      return { x: p.x - 1.5, y: p.y + s.h / 2 };
    }

    _bindNode(el, n) {
      el.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        if (e.target.closest("button, select, a, input, .handle, .animal-child, .animal-tooltip")) return;
        this._hideTooltip();
        const wander = this._wanderState(n.node_id);
        wander.dragging = true;
        wander.dx = wander.dy = wander.vx = wander.vy = 0;
        el.style.transform = "translate(0px, 0px)";
        this.selected = n.node_id;
        this._markSelected();
        e.preventDefault();
        // 指针捕获：快速拖动/指针移出元素或窗口都不丢事件（修复断触）
        try { el.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
        el.classList.add("dragging");
        const start = { mx: e.clientX, my: e.clientY, nx: n.x, ny: n.y };
        let done = false;
        let moved = false;
        const move = (ev) => {
          if (Math.hypot(ev.clientX - start.mx, ev.clientY - start.my) > 3) moved = true;
          n.x = start.nx + (ev.clientX - start.mx) / this.k;
          n.y = start.ny + (ev.clientY - start.my) / this.k;
          el.style.left = n.x + "px";
          el.style.top = n.y + "px";
          this._layoutEdges();   // 只更新几何，不重建 DOM → 拖动流畅
        };
        const up = () => {
          if (done) return;
          done = true;
          for (const t of [el, window]) {
            t.removeEventListener("pointermove", move);
            t.removeEventListener("pointerup", up);
            t.removeEventListener("pointercancel", up);
          }
          el.classList.remove("dragging");
          wander.dragging = false;
          if (moved && this.opts.onPositions) this.opts.onPositions(this.nodes);
        };
        // 捕获路径（真实输入）与冒泡路径（window 兜底）双挂载，幂等收尾
        for (const t of [el, window]) {
          t.addEventListener("pointermove", move);
          t.addEventListener("pointerup", up);
          t.addEventListener("pointercancel", up);
        }
      });

      el.querySelector(".stay-plus").addEventListener("click", () => this._bumpStay(n, 15));
      el.querySelector(".stay-minus").addEventListener("click", () => this._bumpStay(n, -15));
      el.querySelector(".node-del").addEventListener("click", (e) => {
        e.stopPropagation();
        this._hideTooltip();
        if (this.opts.onDeleteNode) this.opts.onDeleteNode(n.node_id);
      });

      el.querySelector(".animal-expand").addEventListener("click", event => {
        event.stopPropagation();
        this._toggleChildren(n, el);
      });
      el.querySelector(".child-add")?.addEventListener("click", event => {
        event.stopPropagation();
        this.opts.onAddChild?.(n.card_id);
      });
      for (const childEl of el.querySelectorAll(".animal-child")) {
        const child = (this.children[n.card_id] || []).find(item => item.child_id === childEl.dataset.childId);
        childEl.querySelector(".child-edit")?.addEventListener("click", event => {
          event.stopPropagation();
          if (child) this.opts.onEditChild?.(n.card_id, child);
        });
        childEl.querySelector(".child-delete")?.addEventListener("click", event => {
          event.stopPropagation();
          if (child) this.opts.onDeleteChild?.(n.card_id, child);
        });
      }
      el.addEventListener("pointerover", event => {
        this._wanderState(n.node_id).paused = true;
        this._showCardTooltip(el, event.target);
      });
      el.addEventListener("pointerleave", () => {
        if (!n.children_expanded) this._wanderState(n.node_id).paused = false;
        this._scheduleHideCardTooltip();
      });
      el.addEventListener("focusin", event => this._showCardTooltip(el, event.target));
      el.addEventListener("focusout", () => this._scheduleHideCardTooltip());

      const outHandle = el.querySelector(".handle.out");
      outHandle.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        e.stopPropagation();
        this._startConnect(n, e, outHandle);
      });
    }

    _toggleChildren(n, el) {
      const expanding = !n.children_expanded;
      n.children_expanded = expanding;
      const accordion = el.querySelector(".animal-accordion");
      const button = el.querySelector(".animal-expand");
      const count = (this.children[n.card_id] || []).length;
      button.setAttribute("aria-expanded", String(expanding));
      button.textContent = `${expanding ? "收起" : "展开"} · ${count}`;
      this._wanderState(n.node_id).paused = expanding;
      accordion.setAttribute("aria-hidden", String(!expanding));
      if (this.reducedMotion.matches) {
        accordion.hidden = !expanding;
        accordion.style.height = "auto";
        this._layoutEdges();
      } else if (expanding) {
        accordion.hidden = false;
        accordion.style.height = "0px";
        requestAnimationFrame(() => {
          accordion.style.height = accordion.scrollHeight + "px";
        });
        const opened = event => {
          if (event.propertyName !== "height") return;
          accordion.style.height = "auto";
          accordion.removeEventListener("transitionend", opened);
          this._layoutEdges();
        };
        accordion.addEventListener("transitionend", opened);
      } else {
        accordion.style.height = accordion.scrollHeight + "px";
        requestAnimationFrame(() => {
          accordion.style.height = "0px";
        });
        setTimeout(() => {
          if (!n.children_expanded) accordion.hidden = true;
          accordion.style.height = "auto";
          this._layoutEdges();
        }, 320);
      }
      this.opts.onExpandedChange?.(n.node_id, expanding);
      if (expanding) setTimeout(() => {
        if (n.children_expanded) this.revealNode(n.node_id);
      }, this.reducedMotion.matches ? 0 : 340);
    }

    _showCardTooltip(el, target) {
      const child = target && target.closest ? target.closest(".animal-child") : null;
      const source = child || el.querySelector(".animal-figure");
      const original = source && source.querySelector(child ? ".animal-child-tooltip" : ".animal-tooltip");
      if (!original || (this.cardTooltip && this.cardTooltip.original === original)) return;
      this._hideCardTooltip();
      clearTimeout(this.tooltipHideTimer);
      const tooltip = original.cloneNode(true);
      tooltip.classList.add("animal-tooltip-portal");
      document.body.appendChild(tooltip);
      document.body.classList.add("tooltip-portal-active");
      original.setAttribute("aria-hidden", "true");
      this.cardTooltip = { source, original, element: tooltip };
      if (window.matchMedia("(max-width: 980px)").matches) {
        Object.assign(tooltip.style, { left: "16px", right: "16px", top: "auto", bottom: "76px", width: "auto", maxHeight: "48dvh" });
      } else {
        const rect = source.getBoundingClientRect();
        const wrap = document.getElementById("canvasWrap").getBoundingClientRect();
        const width = Math.min(280, window.innerWidth - 16);
        const height = Math.min(tooltip.offsetHeight, 360);
        const rightSpace = wrap.right - rect.right;
        const leftSpace = rect.left - wrap.left;
        const preferLeft = rightSpace < 310 && leftSpace > rightSpace;
        const left = Math.max(8, Math.min(window.innerWidth - width - 8,
          preferLeft ? rect.left - width - 17 : rect.right + 17));
        const top = Math.max(8, Math.min(window.innerHeight - height - 8, rect.top + 14));
        Object.assign(tooltip.style, { left: `${left}px`, top: `${top}px`, width: `${width}px`, right: "auto", bottom: "auto", maxHeight: "360px" });
      }
      tooltip.addEventListener("pointerenter", () => clearTimeout(this.tooltipHideTimer));
      tooltip.addEventListener("pointerleave", () => this._scheduleHideCardTooltip());
      tooltip.addEventListener("focusin", () => clearTimeout(this.tooltipHideTimer));
      tooltip.addEventListener("focusout", () => this._scheduleHideCardTooltip());
    }

    _scheduleHideCardTooltip() {
      clearTimeout(this.tooltipHideTimer);
      this.tooltipHideTimer = setTimeout(() => {
        if (!this.cardTooltip) return;
        const { source, element } = this.cardTooltip;
        const active = document.activeElement;
        if (source.matches(":hover") || element.matches(":hover") || source.contains(active) || element.contains(active)) return;
        if (window.Reputation?.hoverOpen?.()) {
          this._scheduleHideCardTooltip();
          return;
        }
        this._hideCardTooltip();
      }, 100);
    }

    _hideCardTooltip() {
      clearTimeout(this.tooltipHideTimer);
      window.Reputation?.closeHover?.();
      if (this.cardTooltip) {
        this.cardTooltip.original.removeAttribute("aria-hidden");
        this.cardTooltip.element.remove();
        this.cardTooltip = null;
      }
      document.body.classList.remove("tooltip-portal-active");
    }

    _positionTooltips(el) {
      const wrap = document.getElementById("canvasWrap").getBoundingClientRect();
      for (const parent of el.querySelectorAll(".animal-figure, .animal-child")) {
        const rect = parent.getBoundingClientRect();
        const rightSpace = wrap.right - rect.right;
        const leftSpace = rect.left - wrap.left;
        parent.classList.toggle("tooltip-left", rightSpace < 310 && leftSpace > rightSpace);
      }
    }

    _startWander() {
      const frame = time => {
        this._wanderTick(time);
        this.wanderFrame = requestAnimationFrame(frame);
      };
      this.wanderFrame = requestAnimationFrame(frame);
    }

    _wanderTick(time) {
      const dt = Math.min(.04, Math.max(.001, (time - (this.lastWanderTime || time - 16)) / 1000));
      this.lastWanderTime = time;
      if (document.hidden || this.reducedMotion.matches || !this.root.offsetParent) return;
      const active = this.nodes.filter(n => {
        const state = this._wanderState(n.node_id);
        return !state.paused && !state.dragging;
      });
      for (const n of active) {
        const state = this._wanderState(n.node_id);
        if (time >= state.nextTarget) {
          state.tx = (Math.random() * 2 - 1) * 13;
          state.ty = (Math.random() * 2 - 1) * 9;
          state.nextTarget = time + 2400 + Math.random() * 3400;
        }
        state.vx += ((state.tx - state.dx) * 1.7 - state.vx * 3.1) * dt;
        state.vy += ((state.ty - state.dy) * 1.7 - state.vy * 3.1) * dt;
      }
      const positions = new Map(this.nodes.map(n => [n.node_id, this._nodePosition(n)]));
      const sizes = new Map(this.nodes.map(n => [n.node_id, this._nodeSize(n)]));
      for (const edge of this.edges) {
        const a = this.nodes.find(n => n.node_id === edge.from_node_id);
        const b = this.nodes.find(n => n.node_id === edge.to_node_id);
        if (!a || !b) continue;
        const sa = this._wanderState(a.node_id), sb = this._wanderState(b.node_id);
        const pa = positions.get(a.node_id), pb = positions.get(b.node_id);
        const dx = pb.x - pa.x, dy = pb.y - pa.y;
        const distance = Math.max(1, Math.hypot(dx, dy));
        if (distance <= 410) continue;
        const pull = Math.min(1.3, (distance - 410) * .012);
        if (!sa.paused && !sa.dragging) { sa.vx += dx / distance * pull; sa.vy += dy / distance * pull; }
        if (!sb.paused && !sb.dragging) { sb.vx -= dx / distance * pull; sb.vy -= dy / distance * pull; }
      }
      for (let i = 0; i < this.nodes.length; i++) {
        for (let j = i + 1; j < this.nodes.length; j++) {
          const a = this.nodes[i], b = this.nodes[j];
          const sa = this._wanderState(a.node_id), sb = this._wanderState(b.node_id);
          if ((sa.paused || sa.dragging) && (sb.paused || sb.dragging)) continue;
          const pa = positions.get(a.node_id), pb = positions.get(b.node_id);
          const za = sizes.get(a.node_id), zb = sizes.get(b.node_id);
          const dx = pb.x - pa.x, dy = pb.y - pa.y;
          const overlapX = (za.w + zb.w) / 2 + 12 - Math.abs(dx);
          const overlapY = (za.h + zb.h) / 2 + 12 - Math.abs(dy);
          if (overlapX <= 0 || overlapY <= 0) continue;
          const push = Math.min(2.2, Math.min(overlapX, overlapY) * .055);
          const direction = dx === 0 && dy === 0 ? (a.node_id < b.node_id ? -1 : 1) : 0;
          if (overlapX < overlapY || dy === 0) {
            const sign = direction || Math.sign(dx);
            if (!sa.paused && !sa.dragging) sa.vx -= sign * push;
            if (!sb.paused && !sb.dragging) sb.vx += sign * push;
          } else {
            const sign = direction || Math.sign(dy);
            if (!sa.paused && !sa.dragging) sa.vy -= sign * push;
            if (!sb.paused && !sb.dragging) sb.vy += sign * push;
          }
        }
      }
      for (const n of active) {
        const state = this._wanderState(n.node_id);
        state.dx = Math.max(-25, Math.min(25, state.dx + state.vx * dt));
        state.dy = Math.max(-19, Math.min(19, state.dy + state.vy * dt));
        if (Math.abs(state.dx) >= 25) state.vx *= -.25;
        if (Math.abs(state.dy) >= 19) state.vy *= -.25;
        const el = this.nodeEls[n.node_id];
        if (el) el.style.transform = `translate(${state.dx.toFixed(2)}px, ${state.dy.toFixed(2)}px)`;
      }
      this._layoutEdges();
    }

    _bumpStay(n, delta) {
      const card = this.cards[n.card_id] || {};
      // 同 _computeStartTimes：override 可能是字符串，先转数字，否则 cur + delta 会变成拼接
      const curRaw = Number(n.stay_minutes_override || card.stay_minutes || 90);
      const cur = Number.isFinite(curRaw) ? curRaw : 90;
      const next = Math.max(15, Math.min(720, cur + delta));
      n.stay_minutes_override = next;
      this.render();
      if (this.opts.onStayChange) this.opts.onStayChange(n.node_id, next);
    }

    _startConnect(fromNode, e, handle) {
      const temp = document.createElementNS("http://www.w3.org/2000/svg", "path");
      temp.classList.add("connection-draft");
      temp.setAttribute("fill", "none");
      this.edgeG.appendChild(temp);
      this._hideTooltip();
      this.root.classList.add("is-connecting");
      const sourceEl = this.nodeEls[fromNode.node_id];
      sourceEl?.classList.add("connect-source");
      let snapTarget = null;
      const setSnapTarget = target => {
        if (snapTarget === target) return;
        if (snapTarget) this.nodeEls[snapTarget.node_id]?.classList.remove("connect-target");
        snapTarget = target;
        if (snapTarget) this.nodeEls[snapTarget.node_id]?.classList.add("connect-target");
        temp.classList.toggle("is-snapping", Boolean(snapTarget));
      };
      // 指针捕获在锚点上：拉线过程中指针移出锚点/窗口仍持续跟随（修复断触）
      try { handle.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      const draw = (cx, cy) => {
        const a = this._anchorOut(fromNode);
        setSnapTarget(this._snapTargetAtPoint(cx, cy, fromNode.node_id));
        let p = this.toWorld(cx, cy);
        if (snapTarget) {
          const targetHandle = this.nodeEls[snapTarget.node_id]?.querySelector(".handle.in");
          if (targetHandle) {
            const rect = targetHandle.getBoundingClientRect();
            p = this.toWorld(rect.left + rect.width / 2, rect.top + rect.height / 2);
          }
        }
        temp.setAttribute("d", FlowCanvas.bezier(a.x, a.y, p.x, p.y));
      };
      draw(e.clientX, e.clientY);
      let done = false;
      const cleanup = () => {
        if (done) return;
        done = true;
        for (const t of [handle, window]) {
          t.removeEventListener("pointermove", move);
          t.removeEventListener("pointerup", up);
          t.removeEventListener("pointercancel", cancel);
        }
        setSnapTarget(null);
        sourceEl?.classList.remove("connect-source");
        this.root.classList.remove("is-connecting");
        temp.remove();
      };
      const move = (ev) => draw(ev.clientX, ev.clientY);
      const up = (ev) => {
        const hitPoint = { x: ev.clientX, y: ev.clientY };
        const snapped = snapTarget;
        cleanup();
        const hit = snapped || this._nodeAtPoint(hitPoint.x, hitPoint.y, fromNode.node_id);
        if (hit && this.opts.onConnect) this.opts.onConnect(fromNode.node_id, hit.node_id);
      };
      const cancel = cleanup;
      // 捕获路径（真实输入）与冒泡路径（window 兜底）双挂载，幂等收尾
      for (const t of [handle, window]) {
        t.addEventListener("pointermove", move);
        t.addEventListener("pointerup", up);
        t.addEventListener("pointercancel", cancel);
      }
    }

    _snapTargetAtPoint(clientX, clientY, excludeId) {
      let nearest = null;
      let nearestDistance = 44;
      for (const n of this.nodes) {
        if (n.node_id === excludeId) continue;
        const handle = this.nodeEls[n.node_id]?.querySelector(".handle.in");
        if (!handle) continue;
        const rect = handle.getBoundingClientRect();
        const distance = Math.hypot(clientX - rect.left - rect.width / 2, clientY - rect.top - rect.height / 2);
        if (distance <= nearestDistance) {
          nearest = n;
          nearestDistance = distance;
        }
      }
      return nearest;
    }

    _nodeAtPoint(clientX, clientY, excludeId) {
      for (const n of this.nodes) {
        if (n.node_id === excludeId) continue;
        const el = this.nodeEls[n.node_id];
        if (!el) continue;
        const rect = el.getBoundingClientRect();
        if (clientX >= rect.left - 8 && clientX <= rect.right + 8 && clientY >= rect.top - 8 && clientY <= rect.bottom + 8) return n;
      }
      return null;
    }

    static bezier(x1, y1, x2, y2) {
      const dx = Math.max(40, Math.abs(x2 - x1) * 0.5);
      return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
    }

    /* 结构变化（增删边/节点重渲染）时整体重建 */
    _renderEdges() {
      this.edgeG.innerHTML = "";
      this.nodeLayer.querySelectorAll(".fedge-label").forEach(l => l.remove());
      this.edgeEls = [];
      const nodeById = {};
      for (const n of this.nodes) nodeById[n.node_id] = n;
      for (const e of this.edges) {
        const a = nodeById[e.from_node_id], b = nodeById[e.to_node_id];
        if (!a || !b) continue;
        const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
        path.classList.add("fedge-line");
        path.setAttribute("fill", "none");
        path.dataset.edgeId = e.edge_id;
        const hit = document.createElementNS("http://www.w3.org/2000/svg", "path");
        hit.classList.add("fedge-hit");
        hit.setAttribute("fill", "none");
        hit.dataset.edgeId = e.edge_id;
        this.edgeG.append(path, hit);

        const route = this.routes[e.route_id] || {};
        const label = document.createElement("div");
        label.className = "fedge-label";
        label.textContent = `${MODE_ICON[route.mode] || "🚶"} ${route.duration_min ?? "?"}min`;
        const select = document.createElement("select");
        select.setAttribute("aria-label", "本段交通方式");
        select.title = "仅修改这一段。自动推荐按直线距离：1.5公里内步行、30公里内公交、更远驾车；并非实时最快方案。";
        for (const [value, text] of [["auto", "自动推荐"], ["walk", "步行"], ["bike", "骑行"], ["transit", "公交"], ["drive", "驾车"]]) {
          const option = document.createElement("option");
          option.value = value; option.textContent = text; select.appendChild(option);
        }
        select.value = route.mode_user_confirmed ? route.mode : "auto";
        for (const event of ["click", "pointerdown", "mousedown"]) select.addEventListener(event, ev => ev.stopPropagation());
        select.addEventListener("change", ev => {
          ev.stopPropagation(); this._hideTooltip();
          this.opts.onChangeTransport?.(e.edge_id, select.value);
        });
        label.appendChild(select);
        const remove = document.createElement("button");
        remove.className = "edge-delete";
        remove.textContent = "×";
        remove.title = "删除路线";
        remove.setAttribute("aria-label", "删除路线");
        remove.addEventListener("click", (ev) => {
          ev.stopPropagation();
          this._hideTooltip();
          if (this.opts.onDeleteEdge) this.opts.onDeleteEdge(e.edge_id);
        });
        label.appendChild(remove);
        label.dataset.edgeId = e.edge_id;
        this.nodeLayer.appendChild(label);

        const entry = { edge: e, path, hit, label, a, b };
        this.edgeEls.push(entry);
        this._layoutEntry(entry);

        const show = (ev, pinned) => this._showTooltip(ev, route, label, pinned);
        const setHovered = hovered => {
          path.classList.toggle("is-hovered", hovered);
          label.classList.toggle("is-hovered", hovered);
        };
        const selectEntry = () => {
          for (const item of this.edgeEls) {
            item.path.classList.remove("is-selected");
            item.label.classList.remove("is-selected");
          }
          path.classList.add("is-selected");
          label.classList.add("is-selected");
        };
        for (const target of [hit, label]) {
          target.addEventListener("mouseenter", ev => { setHovered(true); show(ev, false); });
          target.addEventListener("mouseleave", () => { setHovered(false); this._hideTooltip(); });
          target.addEventListener("click", ev => { ev.stopPropagation(); selectEntry(); show(ev, true); });
          target.addEventListener("pointerdown", ev => {
            if (ev.button !== 0) return;
            ev.stopPropagation();
            path.classList.add("is-pressing");
            const release = () => {
              path.classList.remove("is-pressing");
              window.removeEventListener("pointerup", release);
              window.removeEventListener("pointercancel", release);
            };
            window.addEventListener("pointerup", release);
            window.addEventListener("pointercancel", release);
          });
        }
      }
    }

    /* 拖动节点时只更新已有连线几何与标签位置（高频路径，避免 DOM 重建） */
    _layoutEdges() {
      if (this.edgeEls.length !== this.edges.length) {
        this._renderEdges();
        return;
      }
      const nodeById = {};
      for (const n of this.nodes) nodeById[n.node_id] = n;
      for (const entry of this.edgeEls) {
        const a = nodeById[entry.edge.from_node_id];
        const b = nodeById[entry.edge.to_node_id];
        if (!a || !b) { this._renderEdges(); return; }
        entry.a = a; entry.b = b;
        this._layoutEntry(entry);
      }
    }

    _layoutEntry(entry) {
      const p1 = this._anchorOut(entry.a);
      const p2 = this._anchorIn(entry.b);
      const d = FlowCanvas.bezier(p1.x, p1.y, p2.x, p2.y);
      entry.path.setAttribute("d", d);
      entry.hit.setAttribute("d", d);
      const mid = entry.path.getPointAtLength(entry.path.getTotalLength() / 2);
      entry.label.style.left = mid.x + "px";
      entry.label.style.top = mid.y + "px";
    }

    _showTooltip(ev, route, labelEl, pinned) {
      const tip = document.getElementById("edgeTooltip");
      const lr = labelEl.getBoundingClientRect();
      const steps = (route.steps_text || []).map(s => `<div>· ${this._esc(s)}</div>`).join("");
      const srcs = (route.source_urls || []).map(u => `<a href="${this._esc(u)}" target="_blank">路线来源</a>`).join("");
      tip.innerHTML = `
        <img src="${this._esc(route.map_image_local || "/static/placeholder.svg")}" alt="路线地图">
        <div class="tt">${this._esc(route.from_name || "")} → ${this._esc(route.to_name || "")}</div>
        <div>${MODE_ICON[route.mode] || "🚶"} ${this._esc(route.mode || "")} · ${route.distance_km ?? "?"} 公里 · 约 ${route.duration_min ?? "?"} 分钟</div>
        <div class="steps">${steps}</div>
        <div class="srcs">${srcs}</div>`;
      tip.style.display = "block";
      const wrap = document.getElementById("canvasWrap").getBoundingClientRect();
      let x = lr.left - wrap.left - 160;
      let y = lr.bottom - wrap.top + 8;
      x = Math.max(8, Math.min(x, wrap.width - 346));
      if (y + 260 > wrap.height) y = Math.max(8, lr.top - wrap.top - 250);
      tip.style.left = x + "px";
      tip.style.top = y + "px";
      if (pinned) {
        const onDoc = (e2) => {
          if (!tip.contains(e2.target) && !e2.target.closest(".fedge-label")) {
            this._hideTooltip();
            document.removeEventListener("pointerdown", onDoc, true);
          }
        };
        setTimeout(() => document.addEventListener("pointerdown", onDoc, true), 0);
      }
    }

    _hideTooltip() {
      this._hideCardTooltip();
      const tip = document.getElementById("edgeTooltip");
      if (tip) tip.style.display = "none";
    }

    _markSelected() {
      this.nodeLayer.querySelectorAll(".fnode").forEach(el => {
        el.classList.toggle("selected", el.dataset.nodeId === this.selected);
      });
    }

    revealNode(nodeId) {
      const node = this.nodes.find(item => item.node_id === nodeId);
      if (!node) return;
      const size = this._nodeSize(node);
      const rect = this.root.getBoundingClientRect();
      const fit = Math.min(this.k, (rect.width - 56) / size.w, (rect.height - 56) / size.h);
      this.k = Math.max(.25, fit);
      this.focusNode(nodeId);
    }

    focusNode(nodeId) {
      const n = this.nodes.find(x => x.node_id === nodeId);
      if (!n) return;
      this.selected = nodeId;
      this._markSelected();
      const s = this._nodeSize(n);
      const r = this.root.getBoundingClientRect();
      this.pan.x = r.width / 2 - (this._nodePosition(n).x + s.w / 2) * this.k;
      this.pan.y = r.height / 2 - (this._nodePosition(n).y + s.h / 2) * this.k;
      this._applyTransform();
    }

    _esc(s) {
      return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
    }
  }

  window.FlowCanvas = FlowCanvas;
})();
