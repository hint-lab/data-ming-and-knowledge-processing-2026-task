(() => {
  'use strict';

  const KIND_LABEL = { activity: '游玩项目', dish: '菜品', package: '套餐', generic: '子卡片' };
  const TYPE_LABEL = { attraction: '景点', meal: '餐厅', hotel: '住宿' };
  const DECORATION_COUNT = 7;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function safeLink(value) {
    const url = String(value || '').trim();
    return /^(https?:\/\/|\/static\/|\/media\/)/i.test(url) ? url : '';
  }

  function pawSvg() {
    const print = '<ellipse cx="19" cy="29" rx="6" ry="9" transform="rotate(-24 19 29)"/><ellipse cx="33" cy="19" rx="6.5" ry="9.5" transform="rotate(-8 33 19)"/><ellipse cx="48" cy="19" rx="6.5" ry="9.5" transform="rotate(8 48 19)"/><ellipse cx="61" cy="29" rx="6" ry="9" transform="rotate(24 61 29)"/><path d="M19 53C19 43 28 37 38 43 40 44 42 44 44 42 54 37 62 44 61 54 60 65 49 69 40 66 29 70 18 64 19 53Z"/>';
    const highlight = '<g fill="#fff" opacity=".38"><ellipse cx="29" cy="17" rx="2.5" ry="4"/><ellipse cx="30" cy="49" rx="6" ry="3"/></g>';
    return `<svg class="paw-print" viewBox="0 0 80 80" aria-hidden="true"><g fill="var(--card-accent)">${print}</g>${highlight}</svg>`;
  }

  function antlerSvg() {
    return '<svg class="antler-print" viewBox="0 0 64 72" aria-hidden="true"><g fill="none" stroke="var(--antler-color)" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"><path d="M46 66C35 53 29 35 27 11"/><path d="M34 46C22 43 14 34 10 24"/><path d="M29 32C38 27 42 19 43 10"/><path d="M27 22C19 20 14 14 12 7"/></g><path d="M43 59C36 46 32 32 31 18" fill="none" stroke="#d6b18a" stroke-width="2" stroke-linecap="round" opacity=".65"/></svg>';
  }

  function tooltipForCard(card) {
    const tooltip = element('aside', 'animal-tooltip');
    tooltip.setAttribute('role', 'tooltip');
    tooltip.append(element('h3', '', card.title || '未命名地点'));
    const meta = [TYPE_LABEL[card.type] || '地点', card.day ? `第 ${card.day} 天` : '', `${card.stay_minutes || 90} 分钟`].filter(Boolean).join(' · ');
    tooltip.append(element('p', 'animal-tooltip-meta', meta));
    const reputation = element('button', 'animal-tooltip-reputation', '口碑');
    reputation.type = 'button';
    reputation.dataset.reputationTrigger = 'true';
    reputation.dataset.planId = card.plan_id || '';
    reputation.dataset.cardId = card.card_id || '';
    reputation.setAttribute('aria-haspopup', 'dialog');
    reputation.setAttribute('aria-label', `查看${card.title || '当前卡片'}口碑`);
    tooltip.append(reputation);
    if (card.subtitle) tooltip.append(element('p', '', card.subtitle));
    if (card.opening_hours) tooltip.append(element('p', 'animal-tooltip-line', `营业：${card.opening_hours}`));
    for (const fact of (card.facts || []).slice(0, 4)) {
      tooltip.append(element('p', 'animal-tooltip-line', `${fact.k || '信息'}：${fact.v || ''}`));
    }
    for (const tip of (card.tips || []).slice(0, 2)) tooltip.append(element('p', 'animal-tooltip-tip', tip));
    const sources = (card.source_urls || []).map(safeLink).filter(Boolean).slice(0, 2);
    for (const url of sources) {
      const link = element('a', 'animal-tooltip-source', '查看来源');
      link.href = url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      tooltip.append(link);
    }
    return tooltip;
  }

  function renderChild(child) {
    const item = element('article', 'animal-child');
    item.dataset.childId = child.child_id;
    item.tabIndex = 0;
    const fold = element('div', 'animal-child-fold');
    fold.append(element('span', 'animal-child-kind', KIND_LABEL[child.kind] || KIND_LABEL.generic));
    fold.append(element('strong', 'animal-child-title', child.title));
    const actions = element('div', 'animal-child-actions');
    const edit = element('button', 'child-edit', '编辑');
    edit.type = 'button';
    edit.setAttribute('aria-label', `编辑子卡片：${child.title}`);
    const remove = element('button', 'child-delete', '删除');
    remove.type = 'button';
    remove.setAttribute('aria-label', `删除子卡片：${child.title}`);
    actions.append(edit, remove);
    fold.append(actions);
    item.append(fold);
    const tooltip = element('aside', 'animal-child-tooltip');
    tooltip.setAttribute('role', 'tooltip');
    tooltip.append(element('h4', '', child.title));
    tooltip.append(element('p', 'animal-tooltip-meta', KIND_LABEL[child.kind] || KIND_LABEL.generic));
    if (child.details) tooltip.append(element('p', '', child.details));
    for (const url of (child.source_urls || []).map(safeLink).filter(Boolean).slice(0, 2)) {
      const link = element('a', 'animal-tooltip-source', '查看来源');
      link.href = url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      tooltip.append(link);
    }
    item.append(tooltip);
    return item;
  }

  function decorationVariant(card) {
    const text = String(card.card_id || card.title || 'travel');
    let hash = 0;
    for (let index = 0; index < text.length; index++) hash = (hash * 31 + text.charCodeAt(index)) >>> 0;
    return hash % DECORATION_COUNT;
  }

  function create(card, children, expanded) {
    const type = ['attraction', 'meal', 'hotel'].includes(card.type) ? card.type : 'attraction';
    const isDeer = decorationVariant(card) === DECORATION_COUNT - 1;
    const root = element('div', `animal-figure animal-${type} ${isDeer ? 'deer-card' : 'cat-card'}`);
    root.tabIndex = 0;
    root.setAttribute('aria-label', card.title || '未命名地点');
    root.dataset.decoration = isDeer ? '鹿角' : '猫爪';
    const body = element('div', 'animal-body');
    const photo = element('div', 'animal-photo');
    const image = element('img');
    image.src = safeLink(card.image_local) || '/static/placeholder.svg';
    image.alt = card.title ? `${card.title}的照片` : '地点照片';
    image.draggable = false;
    image.loading = 'lazy';
    photo.append(image);
    body.append(photo);
    const accordion = element('div', 'animal-accordion');
    accordion.hidden = !expanded;
    accordion.setAttribute('aria-hidden', String(!expanded));
    const list = element('div', 'animal-children');
    for (const child of children) list.append(renderChild(child));
    accordion.append(list);
    const add = element('button', 'child-add', children.length ? '＋ 添加子卡片' : '＋ 添加游玩项目 / 菜品');
    add.type = 'button';
    add.dataset.cardId = card.card_id;
    accordion.append(add);
    body.append(accordion);
    root.append(body);
    if (isDeer) {
      const left = element('div', 'antler-badge antler-left');
      const right = element('div', 'antler-badge antler-right');
      left.innerHTML = antlerSvg();
      right.innerHTML = antlerSvg();
      root.append(left, right, tooltipForCard(card));
    } else {
      const badge = element('div', 'paw-badge');
      badge.title = '猫爪脚印';
      badge.innerHTML = pawSvg();
      root.append(badge, tooltipForCard(card));
    }
    return { root, accordion };
  }

  function ambient(root) {
    if (reducedMotion.matches) return;
    const later = () => {
      setTimeout(() => {
        if (!root.isConnected) return;
        root.classList.add('is-paw-stepping');
        setTimeout(() => root.classList.remove('is-paw-stepping'), 650);
        later();
      }, 2800 + Math.random() * 4800);
    };
    later();
  }

  window.AnimalPaper = { create, ambient, kindLabel: KIND_LABEL };
})();
