/* TravelMap —— 地图模式控制器（Leaflet + 栅格底图 + 真实道路导航路线）
 *
 * 底图：默认高德栅格瓦片（免密钥，中文标注），可在 .env 用 MAP_TILE_URL 换成别家。
 * 路线：服务端用 OSRM 取真实道路几何（见 server/mapview.py），前端只负责画。
 * 坐标：服务端已统一转换到底图坐标系（GCJ-02），前端不做任何换算。
 *
 * 与卡片模式的关系：共用同一份画板数据（app.js 里的 S.canvas / S.cards），
 * 地图只是换一种方式呈现「同一批卡片 + 同一批连线」。
 * 回调：onPickCard(cardId) —— 点击信息窗里的「在卡片模式中定位」时回主程序。 */
(function () {
  "use strict";

  const TYPE_ICON = { attraction: "🎡", meal: "🍜", hotel: "🏨" };
  const TYPE_NAME = { attraction: "景点", meal: "餐厅", hotel: "住宿" };
  const MODE_ICON = { walk: "🚶", bike: "🚲", transit: "🚌", drive: "🚗" };
  const MODE_COLOR = { walk: "#2563eb", bike: "#059669", transit: "#d97706", drive: "#dc2626" };
  const TYPE_COLOR = { attraction: "#0284c7", meal: "#dc2626", hotel: "#7c3aed" };

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, c =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  class TravelMap {
    constructor(containerId, opts) {
      this.el = document.getElementById(containerId);
      this.opts = opts || {};
      this.map = null;
      this.layer = null;
      this.tileLayer = null;
      this.tileKey = "";
      this.legend = null;
      this.tileErrors = 0;
      this.emptyBox = null;
    }

    get ready() { return !!this.map; }

    /* 容器可见后再建图：display:none 时 Leaflet 量不到尺寸 */
    ensure() {
      if (this.map) return true;
      if (typeof window.L === "undefined") return false;
      this.map = window.L.map(this.el, {
        zoomControl: true,
        attributionControl: true,
        minZoom: 3,
        maxZoom: 19,
        worldCopyJump: true,
      }).setView([30.25, 120.15], 12);

      this.layer = window.L.layerGroup().addTo(this.map);

      // 「适应范围」按钮
      const self = this;
      const FitCtl = window.L.Control.extend({
        options: { position: "topleft" },
        onAdd() {
          const box = window.L.DomUtil.create("div", "leaflet-bar map-fit-ctl");
          const btn = window.L.DomUtil.create("a", "", box);
          btn.href = "#";
          btn.title = "显示全部地点";
          btn.innerHTML = "⤢";
          window.L.DomEvent.on(btn, "click", window.L.DomEvent.stop).on(btn, "click", () => self.fit());
          return box;
        },
      });
      this.map.addControl(new FitCtl());

      // 图例
      const LegendCtl = window.L.Control.extend({
        options: { position: "bottomleft" },
        onAdd() { return window.L.DomUtil.create("div", "map-legend"); },
      });
      this.legend = new LegendCtl();
      this.map.addControl(this.legend);

      this.map.on("tileerror", () => {
        this.tileErrors += 1;
        if (this.tileErrors === 4) this._banner("底图瓦片加载失败，请检查网络或 .env 里的 MAP_TILE_URL。");
      });
      return true;
    }

    /* 尺寸变了要重新测量，否则瓦片只画一半 */
    invalidate() {
      if (!this.map) return;
      const m = this.map;
      setTimeout(() => m.invalidateSize(), 30);
    }

    _setTiles(cfg) {
      const key = [cfg.tile_url, (cfg.subdomains || []).join(","), cfg.min_zoom, cfg.max_zoom].join("|");
      if (this.tileLayer && this.tileKey === key) return;
      if (this.tileLayer) this.map.removeLayer(this.tileLayer);
      this.tileErrors = 0;
      this.tileLayer = window.L.tileLayer(cfg.tile_url, {
        subdomains: (cfg.subdomains && cfg.subdomains.length) ? cfg.subdomains : "abc",
        minZoom: cfg.min_zoom || 3,
        maxZoom: cfg.max_zoom || 18,
        attribution: cfg.attribution || "",
        crossOrigin: false,
      }).addTo(this.map);
      this.tileKey = key;
    }

    _banner(text) {
      this._clearEmpty();
      const box = document.createElement("div");
      box.className = "map-banner";
      box.textContent = text;
      this.el.appendChild(box);
      this.emptyBox = box;
      setTimeout(() => { if (box.parentNode) box.parentNode.removeChild(box); }, 6000);
    }

    _clearEmpty() {
      if (this.emptyBox && this.emptyBox.parentNode) this.emptyBox.parentNode.removeChild(this.emptyBox);
      this.emptyBox = null;
    }

    _showEmpty(html) {
      this._clearEmpty();
      const box = document.createElement("div");
      box.className = "map-empty";
      box.innerHTML = html;
      this.el.appendChild(box);
      this.emptyBox = box;
    }

    /* 对外：直接在地图上盖一层提示（未选计划、组件缺失等） */
    notice(html) {
      if (!this.ensure()) return;
      this.layer.clearLayers();
      this._showEmpty(html);
      if (this.legend && this.legend.getContainer()) {
        this.legend.getContainer().innerHTML = "";
      }
    }

    /* ------------------------- 渲染 ------------------------- */
    render(data, cfg) {
      if (!this.ensure()) return false;
      this._setTiles(cfg);
      this.layer.clearLayers();
      this._clearEmpty();

      const points = (data && data.points) || [];
      const segments = (data && data.segments) || [];
      const color = MODE_COLOR[data.mode] || "#2563eb";
      const modeIcon = MODE_ICON[data.mode] || "🚶";

      if (!points.length) {
        this._showEmpty(
          "<b>这个计划还没有带坐标的地点</b>" +
          "<p>先在对话里生成行程卡片，或从卡片库把卡片加到画板，再回到地图。</p>");
        this._renderLegend(data, cfg, 0, 0);
        return true;
      }

      // 先画线（在点下面），再画点
      segments.forEach(seg => this._drawSegment(seg, color, modeIcon));

      const bounds = [];
      points.forEach(p => {
        const ll = [p.lat, p.lng];
        bounds.push(ll);
        this._drawMarker(p, ll);
      });

      if (bounds.length === 1) {
        this.map.setView(bounds[0], 14);
      } else {
        this.map.fitBounds(window.L.latLngBounds(bounds), { padding: [46, 46], maxZoom: 16 });
      }
      this._renderLegend(data, cfg, points.length, segments.length);
      return true;
    }

    _drawSegment(seg, color, modeIcon) {
      const paths = (seg.polyline_parts ?? [seg.polyline || []]).filter(part => part.length >= 2);
      if (!paths.length) return;
      const est = !!seg.estimated;
      // 白色描边 + 彩色线，做出导航线观感
      window.L.polyline(paths, {
        color: "#ffffff", weight: 9, opacity: .9, lineJoin: "round", lineCap: "round",
        interactive: false,
      }).addTo(this.layer);
      const line = window.L.polyline(paths, {
        color: est ? "#94a3b8" : color,
        weight: 4.5,
        opacity: est ? .8 : .95,
        dashArray: est ? "6 7" : null,
        lineJoin: "round", lineCap: "round",
      }).addTo(this.layer);

      const label = `${modeIcon} ${esc(seg.mode_label || "")} ${seg.distance_km} 公里 · 约 ${seg.duration_min} 分钟`;
      line.bindTooltip(label, { sticky: true, className: "map-tip" });

      const steps = (seg.steps_text || []).map(t => `<li>${esc(t)}</li>`).join("");
      const providerText = seg.provider === "amap" ? "高德路径规划" : seg.provider === "osrm-alt"
        ? "OSRM 备用服务器（道路几何为真实路网，耗时按当前交通方式折算）"
        : "OSRM 开源路径规划（OpenStreetMap 道路数据）";
      line.bindPopup(
        `<div class="map-pop">
           <div class="mp-head"><span class="mp-seq">${modeIcon}</span>
             <span class="mp-title">${esc(seg.from_title)} → ${esc(seg.to_title)}</span></div>
           <div class="mp-meta">${label}${est ? "（直线示意，非真实道路）" : ""}</div>
           ${steps ? `<div class="mp-sub">导航步骤</div><ul class="mp-steps">${steps}</ul>` : ""}
           <div class="mp-src">数据来源：${esc(est ? "本地直线估算" : providerText)}</div>
         </div>`,
        { maxWidth: 320, autoPan: true });
    }

    _drawMarker(p, ll) {
      const icon = window.L.divIcon({
        className: "map-pin-wrap",
        html: `<div class="map-pin" style="background:${TYPE_COLOR[p.type] || "#2563eb"}">
                 <span class="pin-seq">${p.seq}</span>
               </div><div class="pin-tail" style="border-top-color:${TYPE_COLOR[p.type] || "#2563eb"}"></div>`,
        iconSize: [30, 40],
        iconAnchor: [15, 40],
        popupAnchor: [0, -36],
      });
      const marker = window.L.marker(ll, { icon, title: p.title, riseOnHover: true }).addTo(this.layer);
      marker.bindPopup(this._popupHtml(p), { maxWidth: 330, autoPan: true });
    }

    _popupHtml(p) {
      const tIcon = TYPE_ICON[p.type] || "📍";
      const tName = TYPE_NAME[p.type] || p.type;
      const facts = (p.facts || []).slice(0, 6)
        .map(f => `<span class="fact">${esc(f.k)}: ${esc(f.v)}</span>`).join("");
      const tips = (p.tips || []).slice(0, 2)
        .map(t => `<div class="tip">💡 ${esc(t)}</div>`).join("");
      const srcs = (p.source_urls || []).slice(0, 2)
        .map(u => `<a href="${esc(u)}" target="_blank" rel="noopener">🔗 来源</a>`).join(" ");
      const meta = [
        `第 ${p.day} 天`,
        p.start_time ? `预计 ${esc(p.start_time)}` : "",
        `停留 ${p.stay_minutes} 分钟`,
      ].filter(Boolean).join(" · ");
      const extra = [
        p.opening_hours ? `营业 ${esc(p.opening_hours)}` : "",
        p.price_level ? `价位 ${esc(p.price_level)}` : "",
      ].filter(Boolean).join(" · ");
      return `<div class="map-pop">
        <div class="mp-head">
          <span class="mp-seq" style="background:${TYPE_COLOR[p.type] || "#2563eb"}">${p.seq}</span>
          <span class="mp-title">${tIcon} ${esc(p.title)}</span>
        </div>
        <div class="mp-meta"><span class="type-chip ${esc(p.type)}">${tName}</span> ${esc(meta)}</div>
        ${p.inspiration ? `<div class="insp-tag">${p.inspiration.origin === 'external' ? '补充推荐' : p.inspiration.origin === 'existing' ? '原有地点' : '来自导入'}</div>` : ''}
        ${p.subtitle ? `<div class="mp-sub">${esc(p.subtitle)}</div>` : ""}
        ${extra ? `<div class="mp-src">${extra}</div>` : ""}
        ${facts ? `<div class="facts">${facts}</div>` : ""}
        ${tips}
        <div class="mp-src">${srcs}
          <button class="mp-locate" data-card-id="${esc(p.card_id)}">▦ 在卡片模式中定位</button>
        </div>
      </div>`;
    }

    _renderLegend(data, cfg, nPoints, nSegs) {
      if (!this.legend || !this.legend.getContainer()) return;
      const box = this.legend.getContainer();
      const modeIcon = MODE_ICON[data.mode] || "🚶";
      const warn = (data.warnings || []).map(w => `<div class="ml-warn">! ${esc(w)}</div>`).join("");
      box.innerHTML =
        `<div class="ml-title">${modeIcon} ${esc(data.mode_label || "")}路线 · ${nPoints} 个地点 · ${nSegs} 段路线</div>
         <div class="ml-rows">
           <span><i style="background:${TYPE_COLOR.attraction}"></i>景点</span>
           <span><i style="background:${TYPE_COLOR.meal}"></i>餐厅</span>
           <span><i style="background:${TYPE_COLOR.hotel}"></i>住宿</span>
         </div>
         ${warn}`;
    }

    /* 主程序在信息窗里点「在卡片模式中定位」时用 */
    bindLocate(handler) {
      this.el.addEventListener("click", (e) => {
        const btn = e.target.closest(".mp-locate");
        if (!btn) return;
        e.preventDefault();
        handler(btn.dataset.cardId);
      });
    }

    fit() {
      if (!this.map || !this.layer) return;
      const b = window.L.latLngBounds([]);
      this.layer.eachLayer(l => {
        if (l.getLatLng) b.extend(l.getLatLng());
        else if (l.getBounds) b.extend(l.getBounds());
      });
      if (b.isValid()) this.map.fitBounds(b, { padding: [46, 46], maxZoom: 16 });
    }
  }

  window.TravelMap = TravelMap;
})();
