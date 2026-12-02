/* 出片打卡点面板：机位清单、编辑、打卡、自动导入与书签收录。 */
(function () {
  'use strict';
  const SCENE_ICON = { water: '🌊', landmark: '🏛', street: '🏘', park: '🌲', indoor: '🖼', food: '🍜', night: '🌃', generic: '📍' };
  const DAY_TEXT = (day) => (day ? `第${day}天` : '自由安排');
  let host = null, root = null, planId = null, state = null, message = null, busy = false;
  let filterScene = '';
  let filterOpenOnly = false;
  function el(tag, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined && text !== null) node.textContent = String(text);
    if (cls) node.className = cls;
    return node;
  }
  function button(text, onClick, cls) {
    const node = el('button', text, cls);
    node.type = 'button';
    node.addEventListener('click', async () => {
      if (node.disabled || busy) return;
      node.disabled = true;
      try { await onClick(); } catch (err) { setMessage(err && err.message ? err.message : '操作失败', 'error'); }
      finally { node.disabled = false; }
    });
    return node;
  }
  function setMessage(text, kind) {
    message = text ? { text, kind: kind || 'info' } : null;
    const slot = root && root.querySelector('.photo-message');
    if (!slot) return;
    slot.textContent = message ? message.text : '';
    slot.dataset.kind = message ? message.kind : '';
    slot.hidden = !message;
  }
  async function api(path, method, body) {
    const options = { method: method || 'GET', headers: {} };
    if (body !== undefined) {
      options.headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(body);
    }
    const response = await fetch(path, options);
    let data = null;
    try { data = await response.json(); } catch (err) { data = null; }
    if (!response.ok) {
      const detail = data && (data.detail || (data.error && data.error.message));
      throw new Error(detail || `请求失败（${response.status}）`);
    }
    return data;
  }
  function mount() {
    host = document.getElementById('photoHost');
    if (!host) return;
    root = el('section', undefined, 'photo-panel');
    root.id = 'photo';
    root.setAttribute('aria-label', '出片打卡点');
    host.append(root);
    render();
  }
  async function setPlan(id) {
    if (planId === id) return;
    planId = id || null;
    state = null;
    message = null;
    filterScene = '';
    filterOpenOnly = false;
    if (!planId) { render(); return; }
    render();
    await refresh();
  }
  async function refresh() {
    if (!planId) { render(); return; }
    try { state = await api(`/api/plans/${encodeURIComponent(planId)}/photo/spots`); }
    catch (err) { state = null; setMessage(err.message, 'error'); }
    render();
  }
  function render() {
    if (!root) return;
    root.replaceChildren();
    root.append(header());
    const msg = el('p', message ? message.text : '', 'photo-message');
    msg.setAttribute('role', 'status');
    msg.dataset.kind = message ? message.kind : '';
    msg.hidden = !message;
    root.append(msg);
    if (!planId) {
      root.append(emptyState('先选择或新建一个旅行计划，机位清单会跟着计划一起保存。'));
      return;
    }
    if (!state) {
      root.append(el('p', '正在读取机位…', 'photo-placeholder'));
      return;
    }
    root.append(toolbar(), progress(state.summary), grid(state.spots));
    if (state.demo_sources) root.append(demoNotice(state.demo_sources));
    root.append(el('p',
      '机位来源只收抖音和小红书：「⚡ 自动找真实机位」会按行程用搜索索引找这两个平台的公开笔记，'
        + '只记录链接和标题、不抓正文；其余来源的卡片不会出现在这里。',
      'photo-footnote'));
  }
  function header() {
    const box = el('header', undefined, 'photo-head');
    const copy = el('div', undefined, 'photo-head-copy');
    copy.append(el('h2', '📸 出片打卡点'));
    copy.append(el('p', '行程和攻略里值得拍照的地点，整理成什么时间、站在哪、怎么构图的机位清单。', 'photo-sub'));
    box.append(copy);
    return box;
  }
  function toolbar() {
    const bar = el('div', undefined, 'photo-actions');
    bar.append(
      button('⚡ 自动找真实机位', () => autoImport(), 'primary'),
      button('从攻略提取', async () => {
        const result = await api(`/api/plans/${encodeURIComponent(planId)}/photo/spots/from-sources`, 'POST', {});
        await refresh();
        setMessage(`从攻略素材里找到了 ${result.created} 条出片线索。`, 'success');
      }, 'secondary'),
      button('＋ 添加机位', () => openEditor(null), 'ghost'),
    );
    const spacer = el('div', undefined, 'spacer');
    bar.append(spacer);
    const sceneSelect = el('select', undefined, 'photo-filter');
    sceneSelect.setAttribute('aria-label', '按场景筛选');
    sceneSelect.append(new Option('全部场景', ''));
    const scenes = (state && state.scenes) || {};
    Object.entries(scenes).forEach(([key, label]) => {
      if (!state.summary.by_scene[key]) return;
      sceneSelect.append(new Option(`${SCENE_ICON[key] || ''} ${label}`, key));
    });
    sceneSelect.value = filterScene;
    sceneSelect.addEventListener('change', () => { filterScene = sceneSelect.value; render(); });
    const openOnly = el('label', undefined, 'photo-toggle');
    const checkbox = el('input');
    checkbox.type = 'checkbox';
    checkbox.checked = filterOpenOnly;
    checkbox.addEventListener('change', () => { filterOpenOnly = checkbox.checked; render(); });
    openOnly.append(checkbox, el('span', '只看还没打卡的'));
    bar.append(sceneSelect, openOnly);
    return bar;
  }
  async function autoImport() {
    const caps = (state && state.capabilities) || {};
    if (!caps.search) {
      setMessage('自动搜索要一个网页搜索密钥（BOCHA_API_KEY 或 TAVILY_API_KEY），没配的话先「＋ 添加机位」手工记，配好密钥后再回来一键搜。', 'error');
      return;
    }
    const total = (state.summary && state.summary.total) || 0;
    const quota = state.search_quota || {};
    const left = typeof quota.remaining === 'number' && quota.remaining >= 0
      ? `今天还剩 ${quota.remaining} 次自动搜索（内置密钥按天限次）。` : '';
    if (total && !window.confirm(`会按行程在小红书/抖音里搜公开笔记并导入真实链接，成功后重建现有 ${total} 个机位卡片（来源只保留这两个平台）。${left}继续？`)) return;
    setMessage('正在按行程搜索抖音/小红书的公开链接…', 'info');
    try {
      const result = await api(`/api/plans/${encodeURIComponent(planId)}/photo/spots/auto-import`, 'POST', { replace: true, per_place: 2 });
      await refresh();
      setMessage(`搜到并导入了 ${result.created} 个真实来源机位`
        + (result.replaced ? `，替换掉 ${result.replaced} 个旧卡片` : '')
        + (result.created ? '。' : `。${result.hint || ''}`), result.created ? 'success' : 'info');
    } catch (err) { setMessage(err.message || '自动搜索失败了', 'error'); }
  }
  function demoNotice(count) {
    const box = el('div', undefined, 'photo-demo-note');
    box.append(el('span', `有 ${count} 个机位写着演示来源（example.com 占位地址，点开打不开）。`
      + '用「⚡ 自动找真实机位」重新收一遍，就都是小红书/抖音的真实笔记了。', 'photo-demo-text'));
    box.append(button('清掉演示来源', async () => {
      const result = await api(`/api/plans/${encodeURIComponent(planId)}/photo/spots/clear-demo-sources`, 'POST', {});
      await refresh();
      setMessage(`清掉了 ${result.cleared} 个演示来源，机位本身还在。`, 'success');
    }, 'link-btn'));
    box.append(button('连这些机位一起删掉', async () => {
      const targets = (state.spots || []).filter((spot) => !spot.source_href && (spot.source_urls || []).length);
      if (!targets.length) return;
      if (!window.confirm(`删除这 ${targets.length} 个带演示来源的机位？删掉后可以点「⚡ 自动找真实机位」重新收。`)) return;
      for (const spot of targets) await api(`/api/photo/spots/${encodeURIComponent(spot.spot_id)}`, 'DELETE');
      await refresh();
      setMessage(`删掉了 ${targets.length} 个带演示来源的机位。`, 'success');
    }, 'link-btn danger'));
    return box;
  }
  function progress(summary) {
    const box = el('div', undefined, 'photo-progress');
    const total = summary.total || 0;
    const checked = summary.checked || 0;
    const ratio = total ? checked / total : 0;
    const ring = el('div', undefined, 'photo-ring');
    ring.style.setProperty('--ratio', String(Math.round(ratio * 100)) + '%');
    ring.append(el('span', `${checked}/${total}`));
    const copy = el('div', undefined, 'photo-progress-copy');
    copy.append(el('strong', total ? `已打卡 ${checked} 个，还剩 ${total - checked} 个` : '还没有机位'));
    const scenes = Object.entries(summary.by_scene || {}).map(([key, count]) => `${(state.scenes[key] || key)} ${count}`).join(' · ');
    copy.append(el('span', scenes || '生成后按场景分组显示'));
    box.append(ring, copy);
    return box;
  }
  function visibleSpots(spots) {
    return (spots || []).filter((spot) => {
      if (filterScene && spot.scene !== filterScene) return false;
      if (filterOpenOnly && spot.checked_at) return false;
      return true;
    });
  }
  function grid(spots) {
    const list = visibleSpots(spots);
    if (!spots.length) return emptyState('还没有机位。点「⚡ 自动找真实机位」按行程搜小红书/抖音的公开笔记，或「从攻略提取」看攻略里提到的出片点；也可以直接「＋ 添加机位」。');
    if (!list.length) return emptyState('当前筛选下没有机位，换个场景或取消筛选试试。');
    const wrap = el('div', undefined, 'photo-grid');
    list.forEach((spot, index) => wrap.append(card(spot, index + 1)));
    return wrap;
  }
  function card(spot, index) {
    const node = el('article', undefined, 'photo-card');
    node.dataset.scene = spot.scene;
    node.dataset.checked = spot.checked_at ? '1' : '0';
    if (spot.image_local) {
      const cover = el('img', undefined, 'photo-cover');
      cover.src = spot.image_local;
      cover.alt = spot.title;
      cover.loading = 'lazy';
      node.append(cover);
    }
    const head = el('header', undefined, 'photo-card-head');
    head.append(el('span', String(index).padStart(2, '0'), 'photo-index'));
    head.append(el('h3', spot.title));
    const badges = el('div', undefined, 'photo-badges');
    badges.append(el('span', `${SCENE_ICON[spot.scene] || ''} ${spot.scene_label}`, 'photo-badge'));
    badges.append(el('span', DAY_TEXT(spot.day), 'photo-badge dim'));
    if (spot.checked_at) badges.append(el('span', '已打卡', 'photo-badge done'));
    head.append(badges);
    node.append(head);
    if (spot.checked_at) {
      const stamp = el('p', `✓ ${formatWhen(spot.checked_at)} 打卡${spot.note ? '：' + spot.note : ''}`, 'photo-stamp');
      node.append(stamp);
    }
    const facts = el('dl', undefined, 'photo-facts');
    [['最佳时段', spot.best_time], ['机位', spot.angle], ['构图', spot.composition]].forEach(([label, value]) => {
      if (!value) return;
      const row = el('div');
      row.append(el('dt', label), el('dd', value));
      facts.append(row);
    });
    if (facts.children.length) node.append(facts);
    if ((spot.tips || []).length) {
      const tips = el('ul', undefined, 'photo-tips');
      spot.tips.forEach((tip) => tips.append(el('li', tip)));
      node.append(tips);
    }
    if ((spot.props || []).length || (spot.tags || []).length) {
      const tags = el('div', undefined, 'photo-tags');
      (spot.props || []).forEach((prop) => tags.append(el('span', '🧥 ' + prop, 'photo-tag prop')));
      (spot.tags || []).forEach((tag) => tags.append(el('span', tag, 'photo-tag')));
      node.append(tags);
    }
    const foot = el('footer', undefined, 'photo-card-foot');
    foot.append(button(spot.checked_at ? '✓ 已打卡' : '打卡', async () => {
      const updated = await api(`/api/photo/spots/${encodeURIComponent(spot.spot_id)}/check`, 'POST',
        { checked: !spot.checked_at, note: spot.note || null });
      spot.checked_at = updated.checked_at;
      await refresh();
      setMessage(updated.checked_at ? `已打卡：${spot.title}` : `已取消打卡：${spot.title}`, 'success');
    }, spot.checked_at ? 'photo-check done' : 'photo-check'));
    foot.append(button('编辑', () => openEditor(spot), 'link-btn'));
    if ((spot.source_urls || []).length) {
      const label = spot.source_label ? `来源 · ${spot.source_label}` : '来源';
      const href = spot.source_href || (window.LinkUtil ? LinkUtil.href(spot.source_urls[0]) : '');
      if (href) {
        const link = el('a', label, 'photo-source');
        link.href = href;
        link.title = href;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        foot.append(link);
      } else {
        const tag = el('span', `${label}（无链接）`, 'photo-source dim');
        tag.title = '演示数据没有真实链接；换成自己的笔记或攻略后这里就能点开';
        foot.append(tag);
      }
    }
    foot.append(button('移除', async () => {
      if (!window.confirm(`移除机位「${spot.title}」？`)) return;
      await api(`/api/photo/spots/${encodeURIComponent(spot.spot_id)}`, 'DELETE');
      await refresh();
      setMessage('已移除这个机位。', 'info');
    }, 'link-btn danger'));
    node.append(foot);
    return node;
  }
  function emptyState(text) {
    const box = el('div', undefined, 'photo-empty');
    box.append(el('p', text));
    return box;
  }
  function formatWhen(value) {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return '刚刚';
    const pad = (n) => String(n).padStart(2, '0');
    return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
  }
  function dialog(title) {
    const box = el('dialog', undefined, 'photo-dialog');
    const head = el('header');
    head.append(el('h3', title), button('关闭', () => box.close(), 'link-btn'));
    const body = el('div', undefined, 'photo-dialog-body');
    box.append(head, body);
    document.body.append(box);
    box.addEventListener('close', () => box.remove());
    box.showModal();
    return { box, body };
  }
  function field(label, value, placeholder, multiline) {
    const wrap = el('label', undefined, 'photo-field');
    wrap.append(el('span', label));
    const input = multiline ? el('textarea') : el('input');
    if (multiline) input.rows = 3; else input.type = 'text';
    input.value = value || '';
    if (placeholder) input.placeholder = placeholder;
    wrap.append(input);
    return { wrap, input };
  }
  function openEditor(spot) {
    if (!planId) { setMessage('先选择一个计划', 'error'); return; }
    const { box, body } = dialog(spot ? '编辑机位' : '添加机位');
    const title = field('机位名称', spot ? spot.title : '', '例如：外滩｜江边栏杆蓝调机位');
    const day = field('第几天（可空）', spot && spot.day ? String(spot.day) : '', '例如：1');
    const time = field('最佳时段', spot && spot.best_time ? spot.best_time : '', '例如：日落前 40 分钟到蓝调');
    const angle = field('机位 / 角度', spot && spot.angle ? spot.angle : '', '例如：离水 2—3 米，胸口高度侧逆光');
    const compose = field('构图', spot && spot.composition ? spot.composition : '', '例如：水面占 2/3，留 1/3 天空', true);
    const tips = field('拍摄提示（每行一条）', ((spot && spot.tips) || []).join('\n'), '例如：开 HDR\n正午容易黑脸，等云影再拍', true);
    const props = field('穿搭 / 道具（逗号分隔）', ((spot && spot.props) || []).join('，'), '例如：浅色风衣，透明伞');
    const tags = field('风格标签（逗号分隔）', ((spot && spot.tags) || []).join('，'), '例如：日落，倒影，人像');
    [title, day, time, angle, compose, tips, props, tags].forEach((item) => body.append(item.wrap));
    body.append(el('p', '这里只记录怎么拍和是否去过；照片留在你自己的手机相册里。', 'photo-hint'));
    const actions = el('div', undefined, 'photo-dialog-actions');
    const save = button(spot ? '保存' : '添加', async () => {
      const payload = {
        title: title.input.value.trim(),
        day: day.input.value.trim() ? Number(day.input.value.trim()) : null,
        best_time: time.input.value.trim(),
        angle: angle.input.value.trim(),
        composition: compose.input.value.trim(),
        tips: splitList(tips.input.value, '\n'),
        props: splitList(props.input.value),
        tags: splitList(tags.input.value),
      };
      if (!payload.title) throw new Error('机位名称不能为空');
      if (payload.day !== null && (!Number.isInteger(payload.day) || payload.day < 1)) throw new Error('第几天要填正整数');
      if (spot) await api(`/api/photo/spots/${encodeURIComponent(spot.spot_id)}`, 'PATCH', payload);
      else await api(`/api/plans/${encodeURIComponent(planId)}/photo/spots`, 'POST', payload);
      box.close();
      await refresh();
      setMessage(spot ? '机位已更新' : '已添加机位', 'success');
    }, 'primary');
    actions.append(button('取消', () => box.close(), 'ghost'), save);
    body.append(actions);
    title.input.focus();
  }
  function splitList(text, separator) {
    const parts = separator ? String(text || '').split(separator) : String(text || '').split(/[，,、;；]/);
    return parts.map((part) => part.trim()).filter(Boolean).slice(0, 8);
  }
  async function importCaptured(items) {
    if (!planId) { setMessage('先选择一个计划，再收录笔记', 'error'); return; }
    const list = (items || []).filter((item) => item && item.url).slice(0, 12);
    if (!list.length) { setMessage('这一页没带回可导入的笔记。', 'info'); return; }
    const { box, body } = dialog('收录这一页的笔记');
    body.append(el('p', `浏览器带回来 ${list.length} 条笔记（只取页面上已经显示的卡片）。勾选要导入的，导入后都是带真实链接的机位：`, 'photo-hint'));
    const rows = el('div', undefined, 'photo-captured-list');
    const choices = list.map((item) => {
      const row = el('label', undefined, 'photo-captured-row');
      const cb = el('input');
      cb.type = 'checkbox';
      cb.checked = true;
      const text = el('span', undefined, 'photo-captured-text');
      const platform = /douyin|iesdouyin/.test(item.url) ? '抖音' : '小红书';
      text.append(el('strong', item.title || `（没读到标题的${platform}笔记）`));
      text.append(el('small', `${platform} · ${item.note_id || '笔记'}`));
      row.append(cb, text);
      rows.append(row);
      return { cb, item };
    });
    body.append(rows);
    const status = el('p', '', 'photo-status');
    const actions = el('div', undefined, 'photo-dialog-actions');
    actions.append(button('取消', () => box.close(), 'ghost'));
    const pick = button('导入选中的', async () => {
      const chosen = choices.filter((choice) => choice.cb.checked)
        .map((choice) => ({ url: choice.item.url, title: choice.item.title || '' }));
      if (!chosen.length) { status.textContent = '至少勾一条再导入。'; return; }
      status.textContent = '正在导入…';
      try {
        const result = await api(`/api/plans/${encodeURIComponent(planId)}/photo/spots/from-capture-list`, 'POST', { items: chosen });
        box.close();
        await refresh();
        setMessage(`导入了 ${result.created} 个带真实来源的机位`
          + (result.skipped ? `，跳过 ${result.skipped} 条（已经收录过或不是单条笔记）` : '') + '。', 'success');
      } catch (err) { status.textContent = err.message || '导入失败，请重试'; }
    }, 'primary');
    actions.prepend(pick);
    actions.append(button('全不选', () => { choices.forEach((choice) => { choice.cb.checked = false; }); }, 'link-btn'));
    body.append(actions, status);
  }
  window.PhotoPanel = { mount, setPlan, refresh, importCaptured };
})();
