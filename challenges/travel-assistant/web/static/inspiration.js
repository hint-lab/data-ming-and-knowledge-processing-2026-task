/* Source-first travel inspiration. All untrusted text is rendered with textContent. */
(function () {
  'use strict';
  let root, config, composer, planId = null, revision = 0, state = null, generation = 0, timer = null, abort = null, modal = null;
  let poiAddQueue = Promise.resolve();
  const activity = '散步 摄影 看展 参观 阅读 喝咖啡 吃饭 早餐 购物 骑行 徒步 观景 休息'.split(' ');
  const environment = '海边 湖边 河边 公园 湿地 山林 老建筑 街区 美术馆 博物馆 书店 咖啡馆 餐馆 市场 室内 户外'.split(' ');
  const atmosphere = '安静 热闹 松弛 浪漫 历史感 文艺 自然 精致'.split(' ');
  const statusText = {draft:'待分析',queued:'排队',extracting:'正在读取',ready:'已完成',partial:'部分完成',failed:'失败',running:'处理中',succeeded:'已完成',cancelled:'已取消'};
  let draggedSource = null;
  async function moveSource(id, delta) {
    const ids=state.sources.map(s=>s.source_id),i=ids.indexOf(id),j=i+delta;
    if(i<0||j<0||j>=ids.length)return;
    [ids[i],ids[j]]=[ids[j],ids[i]];await change('/source-order','PUT',{source_ids:ids});
  }
  function el(tag, text, cls) { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; }
  function message(text, error = false) { const n = root?.querySelector('.insp-message'); if (n) { n.textContent = text; n.classList.toggle('error',error); } }
  function button(text, fn, cls) {
    const b = el('button',text,cls); b.type = 'button'; b.onclick = async () => {
      if (b.disabled) return; b.disabled = true;
      try { await fn(); } catch (e) { if (e.name !== 'AbortError') { message(e.message,true); if (modal?.open) modal.querySelector('.insp-error').textContent = e.message; } }
      finally { b.disabled = false; }
    }; return b;
  }
  function label(text, input) { const l = el('label'); l.append(el('span',text), input); return l; }
  function input(value = '', type = 'text') { const n = el('input'); n.type=type; n.value=value; return n; }
  function select(options,value) { const n=el('select'); options.forEach(([v,t])=>{const o=el('option',t);o.value=v;n.append(o);});n.value=value;return n; }
  function close() { if(modal){modal.close();modal.remove();modal=null;} }
  function shareDialog() {
    const box = dialog('导入抖音/小红书链接');
    box.append(el('p','把 App 里「分享 → 复制链接」的整段文字粘进来，可以一次贴多条。这里只解析链接和标题，不会打开或抓取这些页面；正文和截图仍要你自己提供。','insp-share-note'));
    const area = el('textarea'); area.rows = 5; area.maxLength = 20000;
    area.setAttribute('aria-label','分享文本');
    area.placeholder = '示例：48 【上海武康路citywalk - 小红书】 http://xhslink.com/a/abc123 长按复制此条消息，打开【小红书】查看笔记！';
    const list = el('ul',undefined,'insp-share-list'); list.hidden = true;
    const notice = el('p','','insp-share-notice'); notice.setAttribute('role','status');
    const footer = el('div',undefined,'insp-composer-footer');
    const importBtn = el('button','导入为素材','insp-primary'); importBtn.type='button'; importBtn.disabled=true;
    footer.append(button('识别链接',doParse,'link-btn'),importBtn);
    box.append(area,list,notice,footer);
    let items = [];
    function render() {
      list.replaceChildren();
      list.hidden = !items.length;
      for (const item of items) {
        const li = el('li');
        li.append(el('span',item.platform_name,'insp-share-badge'),
          el('strong',item.title||`${item.platform_name}笔记`),
          el('small',item.note_id||item.url));
        list.append(li);
      }
      importBtn.disabled = !items.length;
    }
    async function doParse() {
      const res = await fetch('/api/share/parse',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:area.value})});
      const data = await res.json().catch(()=>({}));
      if (!res.ok) throw new Error(data.error?.message || '识别失败，请稍后重试');
      items = data.items || [];
      render();
      const counts = Object.entries(data.platforms||{}).map(([k,v])=>`${k} ${v}`).join('、');
      notice.textContent = items.length ? `认出 ${items.length} 条（${counts}），导入后补正文或截图再分析。` : '没认出抖音或小红书链接，请粘贴完整的分享文本。';
      notice.classList.toggle('error',!items.length);
    }
    importBtn.onclick = async () => {
      if (importBtn.disabled) return;
      importBtn.disabled = true;
      try {
        const result = await change('/share-sources','POST',{text:area.value});
        close();
        message(`已按链接建好 ${result.count} 篇素材，补正文或截图后点「分析素材」。`);
      } catch (e) {
        notice.textContent = e.message; notice.classList.add('error');
        importBtn.disabled = false;
      }
    };
    box.append(el('h4','找不到链接？让网络搜索帮忙','insp-share-title'));
    box.append(el('p','关键词会交给博查/Tavily 搜索，只取搜索结果里指向抖音、小红书的链接。程序不会打开这些页面，也不绕过它们的登录和风控。','insp-share-note'));
    const row = el('div',undefined,'insp-share-row');
    const kw = input(); kw.placeholder='目的地或地点，如：上海 武康路 拍照'; kw.maxLength = 120;
    kw.setAttribute('aria-label','搜索关键词');
    const chips = el('div',undefined,'insp-share-chips'); chips.hidden = true;
    const hits = el('ul',undefined,'insp-share-list'); hits.hidden = true;
    const sNotice = el('p','','insp-share-notice'); sNotice.setAttribute('role','status');
    const sFooter = el('div',undefined,'insp-composer-footer');
    const importHit = el('button','导入选中的链接','insp-primary'); importHit.type='button'; importHit.disabled=true;
    sFooter.append(importHit);
    row.append(kw,button('搜索',doSearch,'link-btn'),button('AI 推荐关键词',doQueries,'link-btn'));
    box.append(row,chips,hits,sNotice,sFooter);
    let found = [];
    function renderHits() {
      hits.replaceChildren();
      hits.hidden = !found.length;
      found.forEach((hit,index) => {
        const li = el('li',undefined,'insp-share-hit');
        const box_ = el('input'); box_.type='checkbox'; box_.checked = hit.selected;
        box_.setAttribute('aria-label',`选择：${hit.title||hit.platform_name+'笔记'}`);
        box_.onchange = () => { found[index].selected = box_.checked; syncImport(); };
        const body = el('div',undefined,'insp-share-hit-body');
        const head = el('div',undefined,'insp-share-hit-head');
        head.append(el('span',hit.platform_name,'insp-share-badge'),el('strong',hit.title||`${hit.platform_name}笔记`));
        body.append(head,el('small',hit.snippet||hit.url));
        li.append(box_,body);
        hits.append(li);
      });
      syncImport();
    }
    function syncImport() { importHit.disabled = !found.some(hit=>hit.selected); }
    function showQueries(queries) {
      chips.replaceChildren();
      chips.hidden = !queries.length;
      for (const q of queries) {
        const chip = el('button',q,'insp-share-chip'); chip.type='button';
        chip.onclick = () => { kw.value = q; sNotice.textContent = `已填入「${q}」，点「搜索」开始找。`; sNotice.classList.remove('error'); };
        chips.append(chip);
      }
      if (queries.length) kw.value = queries[0];
    }
    async function post(url,payload,fallback) {
      const res = await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
      const data = await res.json().catch(()=>({}));
      if (!res.ok) throw new Error(typeof data.detail==='string' ? data.detail : (data.error?.message || fallback));
      return data;
    }
    async function doSearch() {
      const data = await post('/api/share/search',{query:kw.value.trim(),plan_id:planId,count:12},'搜索失败，请稍后重试');
      found = (data.items||[]).map(item=>({...item,selected:true}));
      renderHits();
      sNotice.classList.toggle('error',!found.length);
      sNotice.textContent = found.length
        ? `搜到 ${found.length} 条（${data.queries.join(' / ')}）。打开前请自己确认内容是否对得上。`
        : '这次没搜到抖音/小红书链接，换个关键词试试（冷门地点结果会很少）。';
    }
    async function doQueries() {
      const data = await post('/api/share/queries',{plan_id:planId,keywords:kw.value.trim()},'生成关键词失败');
      showQueries(data.queries||[]);
      sNotice.textContent = '已按行程生成关键词，挑一个再点「搜索」；也可以自己改写。';
      sNotice.classList.remove('error');
    }
    importHit.onclick = async () => {
      const picked = found.filter(hit=>hit.selected);
      if (!picked.length) return;
      importHit.disabled = true;
      try {
        const result = await change('/share-sources','POST',{links:picked.map(hit=>({url:hit.url,title:hit.title}))});
        close();
        message(`已按链接建好 ${result.count} 篇素材，补正文或截图后点「分析素材」。`);
      } catch (e) {
        sNotice.textContent = e.message; sNotice.classList.add('error');
        syncImport();
      }
    };
  }
  function dialog(title, drawer=false) {
    close(); const d=el('dialog',undefined,'insp-dialog'+(drawer?' drawer':'')); const h=el('header'); const content=el('section');
    h.append(el('h3',title),button('关闭',()=>close())); const err=el('p','', 'insp-error');err.setAttribute('role','alert');content.append(err);d.append(h,content);document.body.append(d);modal=d;
    d.addEventListener('close',()=>{d.remove();if(modal===d)modal=null;});d.showModal();return content;
  }
  async function api(path='',method='GET',body,headers={}) {
    if(!planId) throw new Error('请先选择或创建计划');
    const current=planId, gen=generation;
    const opts={method,signal:abort?.signal,headers:{...headers}};
    if(method!=='GET') {opts.headers['If-Match']=String(revision);if(method==='POST')opts.headers['Idempotency-Key']=crypto.randomUUID();}
    if(body!==undefined) {opts.body=JSON.stringify(body);opts.headers['Content-Type']='application/json';}
    const res=await fetch(`/api/plans/${encodeURIComponent(current)}/inspiration${path}`,opts);const data=await res.json();
    if(gen!==generation||current!==planId) throw new DOMException('已切换计划','AbortError');
    if(data.revision!==undefined) revision=data.revision;
    if(!res.ok) throw new Error(data.error?.message||'请求失败');
    return data.data;
  }
  async function refresh() { if(!planId)return; state=await api();render(); }
  async function change(path,method,body) {const value=await api(path,method,body);await refresh();return value;}
  function mount(cfg) {
    config=cfg;root=el('section');root.id='inspiration';root.setAttribute('aria-label','旅行灵感');document.getElementById('inspirationHost').append(root);render();
  }
  async function setPlan(id) {
    if(planId===id&&state)return;
    generation++;clearTimeout(timer);abort?.abort();abort=new AbortController();close();planId=id;revision=0;state=null;composer=null;render();
    if(id)try {await refresh();const job=state.jobs.find(j=>['running','queued'].includes(j.status));if(job)poll(job.job_id);}catch(e){if(e.name!=='AbortError')message(e.message,true);}
  }
  function render() {
    if(!root)return;
    const scrollTop=root.querySelector('.insp-strip')?.scrollTop||0;
    const optionsOpen=root.querySelector('.insp-options')?.open||false;
    const focusedField=composer?.form.contains(document.activeElement)?document.activeElement:null;
    const header=el('div',undefined,'insp-head'), body=el('div',undefined,'insp-body');
    header.append(el('h2','导入灵感'),el('span',`已收集 ${state?.sources.length||0}`,'source-count'));
    if(state) {
      composer ||= createComposer();
      body.append(composer.form);
    } else {
      body.append(el('p',planId?'正在加载素材…':'先选择或创建一个旅行计划','insp-empty'));
    }
    const wrap=el('div',undefined,'insp-strip-wrap'),strip=el('div',undefined,'insp-strip');
    strip.tabIndex=0;strip.setAttribute('aria-label','已收集的攻略素材');wrap.append(strip);
    for(const source of state?.sources||[]) {
      const card=button('',()=>showSource(source.source_id),'insp-card');
      card.draggable=true;card.ondragstart=e=>{draggedSource=source.source_id;e.dataTransfer.setData('text/plain',source.source_id);};
      card.ondragover=e=>{if(draggedSource)e.preventDefault();};card.ondrop=async e=>{if(!draggedSource)return;e.preventDefault();e.stopPropagation();const ids=state.sources.map(s=>s.source_id),i=ids.indexOf(draggedSource),j=ids.indexOf(source.source_id);draggedSource=null;if(i<0||j<0)return;const [moved]=ids.splice(i,1);ids.splice(j,0,moved);try{await change('/source-order','PUT',{source_ids:ids});}catch(err){message(err.message,true);}};card.ondragend=()=>draggedSource=null;
      if(source.asset_ids.length) {const img=el('img');img.src=`/api/plans/${planId}/inspiration/assets/${source.asset_ids[0]}/content?variant=preview`;img.alt='';img.loading='lazy';card.append(img);}
      const foot=el('footer'), photoCount=source.asset_ids.length;
      foot.append(el('span',source.text.trim().slice(0,100)||(photoCount?'截图素材':'攻略素材'),'insp-excerpt'));
      foot.append(el('small',[photoCount?`${photoCount} 张截图`:null,statusText[source.status]||source.status].filter(Boolean).join(' · ')));
      card.append(foot);strip.append(card);
    }
    if(state?.sources.length)body.append(wrap);
    const controls=el('div',undefined,'insp-controls'),intents=el('div',undefined,'insp-intents');
    for(const [value,text] of [['places','想去这些地方'],['experiences','喜欢这种感觉'],['balanced','综合两者']]) {
      const b=button(text,()=>change('/settings','PATCH',{intent:value}));b.setAttribute('aria-pressed',String((state?.settings.intent||'balanced')===value));intents.append(b);
    }
    const options=el('details',undefined,'insp-options'); options.append(el('summary','分析设置')); options.append(intents);
    options.open=optionsOpen;
    const policy=select([['off','关闭'],['fill_gaps','仅补缺失体验'],['explore','探索更多地点']],state?.settings.external_policy||'off');policy.onchange=()=>change('/settings','PATCH',{external_policy:policy.value}).catch(e=>message(e.message,true));
    options.append(label('补充地点',policy),button('旅行安排',settingsDialog),button('推荐候选',()=>startJob('recommend',{})));
    const analysisHead=el('div',undefined,'analysis-heading');
    analysisHead.append(el('h2','AI 分析'),button('分析素材',analyzeMaterials));body.append(analysisHead);
    controls.append(button(state?.settings.destination_city||'确认目的地',cityDialog),options,button('生成行程',()=>draftOptions(),'insp-primary'));
    const counts=state?.counts||{};const summaryRow=el('div',undefined,'insp-summary-row');summaryRow.append(button(`${counts.places||0}个地点 · ${counts.experience_only||0}条无地点体验`,showCandidates,'insp-summary'));controls.append(summaryRow);body.append(controls);
    const themes=el('div',undefined,'insp-themes');
    if(state?.themes.length)themes.append(el('span','发现的旅行主题：'));
    for(const t of (state?.themes||[]).slice(0,6)) {const b=button((t.polarity==='negative'?'避开线索 · ':'')+t.name,()=>themeDialog(t),'insp-theme');b.style.fontSize=(t.weight>.3?26:t.weight>=.15?22:18)+'px';b.setAttribute('aria-pressed',String(t.confirmed));themes.append(b);}
    if((state?.themes.length||0)>6)themes.append(button('展开全部',()=>{const c=dialog('全部旅行主题');state.themes.forEach(t=>c.append(button(t.name,()=>themeDialog(t))));}));
    if(state?.themes.some(t=>t.weight>0))themes.append(button('按体验推荐地点',recommendByExperience,'insp-primary'));
    const feedback=el('div','', 'insp-message');feedback.setAttribute('role','status');
    body.append(themes,feedback);root.replaceChildren(header,body);
    strip.scrollTop=scrollTop;
    focusedField?.focus({preventScroll:true});
    if(!state)body.querySelectorAll('button,select').forEach(b=>b.disabled=true);
    const active=state?.jobs.find(j=>['queued','running'].includes(j.status));if(active)message(`${active.stage} · ${active.done}/${active.total}`);
  }
  async function uploadScreenshot(source, file) {
    const gen=generation;
    const res=await fetch(`/api/plans/${planId}/inspiration/sources/${source.source_id}/assets`,{
      method:'POST',body:file,signal:abort.signal,
      headers:{'Content-Type':file.type||'application/octet-stream','X-Source-Revision':source.updated_at,'X-File-Name':encodeURIComponent(file.name)}
    });
    const result=await res.json();
    if(gen!==generation)throw new DOMException('已切换计划','AbortError');
    if(result.revision!==undefined)revision=result.revision;
    if(!res.ok)throw new Error(result.error?.message||'截图上传失败');
    if(!source.asset_ids.includes(result.data.asset_id))source.asset_ids.push(result.data.asset_id);
  }
  function createComposer(existingSource=null) {
    let source=existingSource, saving=false;
    const pending=[], form=el('form',undefined,'insp-composer');
    form.tabIndex=-1;
    const content=el('div',undefined,'insp-composer-content');
    const text=el('textarea');
    text.setAttribute('aria-label','攻略文字');
    text.placeholder='在这里粘贴或输入攻略文字';
    text.maxLength=20000;
    text.value=source?.text||'';
    const photos=el('div',undefined,'insp-composer-photos');
    const picker=input('','file');
    picker.accept='image/jpeg,image/png,image/webp';
    picker.multiple=true;
    picker.setAttribute('aria-label','选择截图');
    const drop=el('label',undefined,'insp-drop');
    drop.append(picker,el('strong','上传图片'),el('span','拖入、粘贴或点击选择截图'));
    const previews=el('ul',undefined,'insp-previews');
    previews.setAttribute('aria-label','待上传截图');
    previews.hidden=true;
    const footer=el('div',undefined,'insp-composer-footer');
    const notice=el('p','', 'insp-composer-notice');
    notice.setAttribute('role','status');
    const submit=el('button',existingSource?'保存修改':'添加素材','insp-primary');
    submit.type='submit';
    photos.append(drop,previews);
    content.append(text,photos);
    footer.append(notice,submit);
    if(!existingSource)footer.prepend(button('📎 抖音/小红书链接',shareDialog,'link-btn'));
    if(!existingSource)form.append(el('h3','粘贴文本'));
    form.append(content,footer);

    const hasPending=()=>Boolean(pending.length||(source?text.value!==source.text:text.value.trim()));
    function update() {
      submit.disabled=saving||!hasPending();
      picker.disabled=saving;
      text.readOnly=saving;
      previews.hidden=!pending.length;
      pending.forEach(item=>item.remove.disabled=saving);
    }
    function removePhoto(item) {
      pending.splice(pending.indexOf(item),1);
      item.preview.remove();
      URL.revokeObjectURL(item.url);
      update();
    }
    function queuePhotos(files) {
      if(saving)return;
      const errors=new Set();
      for(const file of files) {
        if(file.type ? !picker.accept.split(',').includes(file.type) : !/\.(jpe?g|png|webp)$/i.test(file.name)) {
          errors.add('支持 JPG、PNG 和 WebP 截图');
          continue;
        }
        if(file.size>8*1024*1024) {
          errors.add('单张截图最多 8 MiB');
          continue;
        }
        if(pending.length+(source?.asset_ids.length||0)>=10) {
          errors.add('每份素材最多 10 张截图');
          break;
        }
        const preview=el('li'), image=el('img'), url=URL.createObjectURL(file);
        const item={file,preview,url};
        image.alt=file.name;
        image.onload=image.onerror=()=>URL.revokeObjectURL(url);
        image.src=url;
        item.remove=button('×',()=>removePhoto(item));
        item.remove.setAttribute('aria-label',`移除 ${file.name}`);
        preview.append(image,item.remove);
        pending.push(item);
        previews.append(preview);
      }
      notice.textContent=[...errors].join('。');
      update();
    }
    function handleDrag(e) {
      if(!e.dataTransfer.types.includes('Files'))return;
      e.preventDefault();
      if(e.type==='drop') {
        form.classList.remove('is-dragging');
        queuePhotos(e.dataTransfer.files);
      } else if(!saving) {
        form.classList.add('is-dragging');
        e.dataTransfer.dropEffect='copy';
      }
    }
    form.addEventListener('dragover',handleDrag);
    form.addEventListener('drop',handleDrag);
    form.addEventListener('dragleave',e=>{
      if(!form.contains(e.relatedTarget))form.classList.remove('is-dragging');
    });
    form.addEventListener('paste',e=>{
      const files=[...(e.clipboardData?.files||[])];
      if(!files.length)return;
      e.preventDefault();
      queuePhotos(files);
    });
    picker.onchange=()=>{
      queuePhotos(picker.files);
      picker.value='';
    };
    text.oninput=update;
    async function save() {
      if(saving)throw new Error('素材正在保存，请稍候。');
      if(!hasPending())return;
      const gen=generation;
      const editor=existingSource?modal:null;
      saving=true;
      notice.textContent='正在保存…';
      update();
      try {
        if(!source)source=await api('/sources','POST',{title:'旅行灵感',text:text.value,order:state.sources.length});
        else if(text.value!==source.text)source=await api(`/sources/${source.source_id}`,'PATCH',{text:text.value});
        for(const item of [...pending]) {
          await uploadScreenshot(source,item.file);
          removePhoto(item);
        }
        if(!existingSource) {
          source=null;
          text.value='';
        }
        await refresh();
        if(editor&&modal===editor)close();
        if(!existingSource) {
          const strip=root.querySelector('.insp-strip');
          if(strip)strip.scrollLeft=strip.scrollWidth;
        }
        notice.textContent='';
        message(existingSource?'素材已更新':'素材已添加，可点击「分析素材」。');
      } catch(err) {
        if(err.name!=='AbortError'&&gen===generation) {
          if(source)try {await refresh();}catch{/* Keep the draft available for retry. */}
          notice.textContent=err.message;
        }
        throw err;
      } finally {
        saving=false;
        update();
      }
    }
    form.onsubmit=async e=>{
      e.preventDefault();
      if(submit.disabled)return;
      try { await save(); } catch { /* The form already shows the error. */ }
    };
    update();
    return {form,hasPending,save};
  }
  async function showSource(id) {
    const data=await api(`/sources/${id}/evidence`);const c=dialog('攻略素材',true),actions=el('div',undefined,'insp-actions');
    const edit=button('编辑素材',()=>{
      const {form}=createComposer(data.source);
      dialog('编辑素材').append(form);
      form.querySelector('textarea').focus();
    });
    actions.append(edit,button('重试分析',()=>startJob('analyze',{source_ids:[id]})),button('前移',()=>moveSource(id,-1)),button('后移',()=>moveSource(id,1)),button('删除素材',()=>{
      const gen=generation;const undo=button('撤销删除',()=>{clearTimeout(deletion);close();message('已撤销');});c.append(el('p','5秒后删除素材；已应用行程仍保留。'),undo);
      const deletion=setTimeout(async()=>{if(gen!==generation)return;try{await change(`/sources/${id}`,'DELETE');close();message('素材已删除，草案需重新生成');}catch(e){message(e.message,true);}},5000);
    }));c.append(actions);
    if(data.source.text)c.append(el('p',data.source.text,'insp-source-text'));
    const grid=el('div',undefined,'insp-source-grid');
    for(const a of data.assets) {
      const item=el('div'),img=el('img');img.src=a.preview_url;img.alt='攻略截图';item.append(img,button('查看大图',()=>imageDialog(a)),button('前移',async()=>{const ids=[...data.source.asset_ids],i=ids.indexOf(a.asset_id);if(i>0){[ids[i-1],ids[i]]=[ids[i],ids[i-1]];await change(`/sources/${id}/asset-order`,'PUT',{asset_ids:ids});await showSource(id);}}),button('删除图片',async()=>{await change(`/assets/${a.asset_id}`,'DELETE');await showSource(id);}));grid.append(item);
    }c.append(grid);
    for(const f of data.fragments) {
      const row=el('div',undefined,'insp-row');row.append(el('p',f.canonical),el('small',{usable:'参与体验聚类',needs_detail:'需要补充活动或环境',needs_confirmation:'图片观察，需确认',excluded:'已排除'}[f.state]),button('编辑 / 确认体验',()=>fragmentDialog(f)));c.append(row);
    }
    for(const ev of data.evidence){c.append(el('blockquote',`${ev.kind==='ocr'?'截图识别：':ev.kind==='visual'?'图片观察：':''}${ev.quote}`,'insp-evidence'));const asset=data.assets.find(a=>a.asset_id===ev.asset_id);if(asset)c.append(button('定位到截图区域',()=>imageDialog(asset,asset.tiles.find(t=>t.tile_id===ev.tile_id))));}
    for(const b of data.blocks)if(['ocr','user'].includes(b.kind))c.append(button('修正识别文字',()=>{const box=dialog('修正识别文字'),t=el('textarea');t.value=b.normalized_text;box.append(t,button('保存修订',async()=>{await change(`/blocks/${b.block_id}`,'PATCH',{normalized_text:t.value});close();message('修订已保存，请重新分析本篇素材');}));}));
  }
  function imageDialog(asset,tile=null) {
    const c=dialog('原截图'),view=el('div');view.style.overflow='auto';view.style.maxHeight='65vh';const frame=el('div');frame.style.position='relative';frame.style.width='100%';const image=el('img');image.src=`/api/plans/${planId}/inspiration/assets/${asset.asset_id}/content?variant=full`;image.alt='原截图';image.style.width='100%';image.style.display='block';let zoom=100;const scale=d=>{zoom=Math.max(25,Math.min(300,zoom+d));frame.style.width=zoom+'%';};c.append(button('缩小',()=>scale(-25)),button('放大',()=>scale(25)),button('复位',()=>{zoom=100;scale(0);}));frame.append(image);if(tile){const highlight=el('div');Object.assign(highlight.style,{position:'absolute',pointerEvents:'none',border:'3px solid #A94B35',background:'#a94b3518',left:(tile.x/asset.width*100)+'%',top:(tile.y/asset.height*100)+'%',width:(tile.w/asset.width*100)+'%',height:(tile.h/asset.height*100)+'%'});frame.append(highlight);image.onload=()=>highlight.scrollIntoView({block:'center'});c.append(el('p','红框是识别切片范围，不是文字级定位。','insp-note'));}view.append(frame);c.append(view);
  }
  function fragmentDialog(f) {
    const c=dialog('补充具体旅行体验'),inputs={};
    for(const [key,title,values] of [['activities','活动',activity],['environments','环境',environment],['atmospheres','氛围',atmosphere]]) {
      const group=el('fieldset',undefined,'insp-fieldset');group.append(el('legend',title));inputs[key]=[];
      values.forEach(v=>{const check=input('','checkbox');check.checked=f[key].includes(v);inputs[key].push([v,check]);group.append(label(v,check));});c.append(group);
    }
    c.append(button('确认并保存',async()=>{const patch={state:'usable'};for(const key of Object.keys(inputs))patch[key]=inputs[key].filter(([v,n])=>n.checked).map(([v])=>v);await change(`/fragments/${f.fragment_id}`,'PATCH',patch);close();message('已确认体验，点击“推荐候选”重新归类。');},'insp-primary'));
  }
  async function themeDialog(t) {
    const c=dialog(t.name,true);c.append(el('p',`来自 ${t.independent_sources} 篇独立素材`));const weight=select([['0','不感兴趣'],['1','普通'],['2','更重要']],String(t.importance));c.append(label('重要程度',weight),button('确认此主题',async()=>{await change(`/themes/${t.theme_id}`,'PATCH',{importance:Number(weight.value),confirmed:true});close();},'insp-primary'));
    if(t.polarity==='negative')c.append(button('确认避开此类体验',async()=>{await change(`/themes/${t.theme_id}`,'PATCH',{avoid_confirmed:true});close();}));
    c.append(el('p',t.unmet_reason||'可用于已有地点匹配'));
    for(const source of state.sources){const data=await api(`/sources/${source.source_id}/evidence`);if(!c.isConnected)return;const fragments=data.fragments.filter(f=>t.fragment_ids.includes(f.fragment_id));if(!fragments.length)continue;c.append(button('查看来源 · '+(source.text.trim().slice(0,32)||'截图素材'),()=>showSource(source.source_id)));for(const f of fragments)c.append(el('blockquote',f.canonical,'insp-evidence'));}
  }
  async function cityDialog(afterConfirm) {
    const c=dialog('确认目的地城市'),query=input(state?.settings.destination_city||'');query.placeholder='例如：上海市';const result=el('div');c.append(label('中国大陆城市',query),button('查找城市',async()=>{const data=await api('/cities?q='+encodeURIComponent(query.value));result.replaceChildren();for(const city of data.candidates)result.append(button(city.name,async()=>{await change('/destination','POST',{adcode:city.adcode});close();if(afterConfirm)await afterConfirm();}));if(!data.candidates.length)result.append(el('p','没有找到城市，请输入所属城市名称。'));}),result);
  }
  function settingsDialog() {
    const c=dialog('旅行安排'),cfg=state.settings,days=input(cfg.days,'number'),pace=select([['slow','慢节奏'],['normal','正常'],['fast','紧凑']],cfg.pace),date=input(cfg.start_date||'','date'),estimated=input('','checkbox');estimated.checked=cfg.allow_estimated_routes;days.min=1;days.max=7;
    const origin=select([['','不指定出发点'],...state.pois.filter(p=>p.accepted&&!p.excluded).map(p=>[p.poi_id,p.name])],cfg.origin_poi_id||''),back=input('','checkbox');back.checked=cfg.return_to_origin;
    c.append(label('天数（每日时间窗沿用顶栏设置）',days),label('旅行节奏',pace),label('开始日期（可选）',date),label('出发地点',origin),label('每天返回出发点',back),label('允许估算交通（未核实道路连通）',estimated));
    c.append(button('保存安排',async()=>{await change('/settings','PATCH',{days:Number(days.value),pace:pace.value,start_date:date.value||null,origin_poi_id:origin.value||null,return_to_origin:back.checked,allow_estimated_routes:estimated.checked});close();},'insp-primary'));
    if(!state.capabilities?.text_configured)c.append(el('p','文章分析需要文本接口。请按 .env.example 配置后重启服务。','insp-note'));
    if(!state.capabilities?.embedding_configured)c.append(el('p','向量接口为可选项；未配置时使用体验标签聚类。','insp-note'));
    if(!state.capabilities?.qwen_configured)c.append(el('p','截图识别尚未配置视觉接口，可使用 DeepSeek Flash 或旧千问配置。','insp-note'));
  }
  async function recommendByExperience() {
    if(!state.settings.destination_adcode)return cityDialog(recommendByExperience);
    await composer.save();
    if(state.settings.external_policy==='off')await change('/settings','PATCH',{external_policy:'fill_gaps'});
    await startJob('recommend',{});
  }
  function canSchedule(p) {
    return p.accepted && !p.excluded && !p.policy_excluded
      && (p.origin==='existing' || p.citycode===state.settings.destination_citycode)
      && (p.origin!=='external' || state.settings.external_policy!=='off');
  }
  function addedToBoardMark() {
    const mark=el('span','✓','insp-board-mark is-added');
    mark.title='已加入画板';
    mark.setAttribute('role','img');
    mark.setAttribute('aria-label',mark.title);
    return mark;
  }
  function boardAction(p) {
    if(p.canvas_node_id)return addedToBoardMark();
    const add=button('＋',()=>{
      const current=generation;
      const task=poiAddQueue.then(async()=>{
        if(current!==generation)return;
        await config.beforePoiAdd();
        if(current!==generation)return;
        const result=await api(`/pois/${encodeURIComponent(p.poi_id)}/canvas`,'POST',{});
        await config.onPoiAdded(result);
        if(current!==generation)return;
        add.replaceWith(addedToBoardMark());
        message(`已将「${p.name}」加入画板`);
      });
      poiAddQueue=task.catch(()=>{});
      return task;
    },'insp-board-mark');
    add.title='加入画板';
    add.setAttribute('aria-label',`加入画板：${p.name}`);
    return add;
  }
  async function showCandidates(errors=[]) {
    await refresh();const c=dialog('地点与推荐依据');
    c.append(button('手动补充一个地点',()=>{const box=dialog('搜索你明确想去的地点'),name=input();name.placeholder='输入具体地点名';box.append(label('地点名称',name),button('搜索并核验',async()=>{await change('/manual-search','POST',{name:name.value.trim()});await showCandidates();}));}));
    if(state.pois.some(canSchedule))c.append(button('生成行程预览',draftOptions,'insp-primary'));
    if(!state.pois.length)c.append(el('p','目前没有已核验的地点。'));
    for(const error of errors)c.append(el('p',error,'insp-note'));
    if(state.themes.some(t=>t.weight>0)&&!state.pois.some(p=>p.origin==='external')) {
      c.append(button('按体验推荐地点',recommendByExperience,'insp-primary'));
      for(const t of state.themes.filter(t=>t.query_keys?.length&&t.unmet_reason==='没有找到可核验的匹配地点')) {
        c.append(el('p',`${t.name} · ${t.unmet_reason}`,'insp-note'));
      }
    }
    for(const mention of state.mentions)if(mention.state!=='resolved') {
      const row=el('div',undefined,'insp-row');row.append(el('h4',mention.raw_name),el('p',({ambiguous:'存在同名地点，请确认',out_of_city:'原文地点不在目的地城市',unresolved:'尚未核验'})[mention.state]||mention.state));
      for(const pid of mention.candidate_poi_ids){const p=state.pois.find(p=>p.poi_id===pid);row.append(button(p?`${p.name} · ${p.address}`:pid,async()=>{await change(`/mentions/${mention.mention_id}/resolve`,'POST',{poi_id:pid});await showCandidates();}));}
      const name=input(mention.raw_name);row.append(name,button('手动纠正名称',async()=>{await change(`/mentions/${mention.mention_id}/search`,'POST',{name:name.value,city_adcode:state.settings.destination_adcode});await showCandidates();}));c.append(row);
    }
    const allExternal=state.pois.length&&state.pois.every(p=>p.origin==='external');if(allExternal)c.append(el('p','这份行程的候选全部来自补充推荐，请逐项采用。','insp-tag'));
    for(const p of state.pois) {
      const row=el('div',undefined,'insp-row insp-poi-row'), details=el('div');
      details.append(el('span',{external:'补充推荐',imported:'来自导入',existing:'原有地点'}[p.origin],'insp-tag'),el('h4',p.name),el('p',p.reason),el('p',p.limitations.join('；')));
      const actions=el('div',undefined,'insp-actions');
      actions.append(button(p.accepted?'取消采用':'采用',async()=>{await change(`/pois/${p.poi_id}`,'PATCH',{accepted:!p.accepted,required:false});await showCandidates();}),button(p.required?'取消必去':'设为必去',async()=>{await change(`/pois/${p.poi_id}`,'PATCH',{required:!p.required,accepted:true,excluded:false});await showCandidates();}),button(p.excluded?'取消排除':'排除',async()=>{await change(`/pois/${p.poi_id}`,'PATCH',{excluded:!p.excluded,required:false});await showCandidates();}),button('查看依据',()=>showPoi(p.poi_id)));
      details.append(actions);
      row.append(details,boardAction(p));
      c.append(row);
    }
    if(state.pois.some(p=>p.accepted&&!p.excluded))c.append(button('生成行程预览',draftOptions,'insp-primary'));
  }
  async function showPoi(id) {
    const data=await api(`/pois/${id}/evidence`),p=data.poi,c=dialog(p.name,true);c.append(el('p',p.reason),el('p',`${p.category} · ${p.address}`));
    for(const ev of data.evidence)c.append(el('blockquote',ev.quote,'insp-evidence'),button('定位原素材',()=>showSource(ev.source_id)));
    if(!data.evidence.length)c.append(el('p','暂无原文体验证据；地点类别来自地图核验。'));
    c.append(el('p',p.limitations.join('；'),'insp-tag'));const duration=input(p.stay_minutes||'','number');duration.min=15;duration.max=360;c.append(label('停留分钟（留空用默认规则）',duration),button('保存停留时间',async()=>{await change(`/pois/${id}`,'PATCH',{stay_minutes:duration.value?Number(duration.value):null});close();}));
    const details=el('details',undefined,'insp-score-details'),summary=el('summary','排序依据');details.append(summary,el('pre',JSON.stringify(p.score_parts,null,2)));c.append(details);
  }
  async function analyzeMaterials() {
    await composer.save();
    const sourceIds=state.sources.map(s=>s.source_id);
    if(!sourceIds.length) {
      message('请先粘贴攻略文字或添加截图。',true);
      composer.form.querySelector('textarea').focus();
      return;
    }
    await startJob('analyze',{source_ids:sourceIds});
  }
  function draftOptions() {
    if(!state.settings.destination_adcode)return cityDialog();
    const c=dialog('生成行程预览'),reorder=input('','checkbox');
    if(composer.hasPending())c.append(el('p','生成时会先保存「待添加」里的文字和截图。'));
    c.append(label('允许重排现有非锁定地点（默认保留当前安排）',reorder),el('p','新素材会自动分析。确认草案后即可应用到画板。'),button('生成预览',async()=>{
      await composer.save();
      await startJob('drafts',{allow_reorder_existing:reorder.checked});
    },'insp-primary'));
  }
  async function startJob(kind,body) {
    const job=await api('/'+kind,'POST',body);close();await refresh();poll(job.job_id);
  }
  async function poll(id) {
    const gen=generation;clearTimeout(timer);
    try {
      const job=await api('/jobs/'+id);if(gen!==generation)return;
      message(`${job.stage} · ${job.done}/${job.total}`);
      if(['queued','running'].includes(job.status)) {
        const box=root.querySelector('.insp-message');if(box){const track=el('span',undefined,'job-pig-track'),pig=el('img');pig.src='/static/mascot/awake.png?v=2';pig.alt='小猪正在走';pig.className='job-pig';track.append(pig);box.prepend(track);box.append(button('取消',()=>api('/jobs/'+id+'/cancel','POST',{})));}
        timer=setTimeout(()=>poll(id),document.hidden?10000:2000);return;
      }
      await refresh();
      const errors=[...new Set(job.errors.map(e=>e.message))];
      message(errors.join('；')||(job.status==='succeeded'?'处理完成':job.status==='cancelled'?'已取消':job.stage),job.status==='failed');
      if(job.result.draft_id)await preview(job.result.draft_id,errors);
      else if(job.kind==='recommend'&&job.status!=='failed')await showCandidates(errors);
    }catch(e){if(e.name!=='AbortError')message(e.message,true);}
  }
  async function preview(id,errors=[]) {
    const draft=await api('/drafts/'+id),empty=!draft.stops.length;
    const c=dialog(empty?'还没有排入地点':'你的旅行草案');
    const hasRecommendations=state.pois.some(p=>p.origin==='external'&&!p.excluded&&!p.policy_excluded);
    const canRecommend=state.themes.some(t=>t.weight>0)&&!hasRecommendations;
    if(empty) {
      if(draft.unscheduled.length)c.append(el('p','当前时间或交通条件排不下这些地点。可调整旅行设置后重新生成。'));
      else if(hasRecommendations)c.append(el('p','已找到体验相关地点。打开地点候选，采用想去的地点后再生成预览。'));
      else if(canRecommend)c.append(el('p','已提取旅行体验，可以按体验查找目的地的候选地点。'));
      else if(state.mentions.length)c.append(el('p','查看地点候选，确认攻略里想去的地点。'));
      else if(state.sources.some(source=>source.status==='failed'))c.append(el('p','素材分析失败，行程尚未生成。你可以根据下方原因处理，然后重新生成。'));
      else c.append(el('p',state.sources.length?'素材暂未识别出可用地点。可补充含有具体地名的攻略，或手动添加地点。':'请先粘贴攻略文字、添加截图，或手动添加地点。'));
    } else {
      c.append(el('p',draft.status==='conflict'?'当前安排有冲突，请调整后重新生成。':'确认安排后，再应用到现有地图和画板。'));
    }
    for(let day=1;!empty&&day<=state.settings.days;day++) {
      c.append(el('h4','第 '+day+' 天'));const list=el('ol',undefined,'insp-steps');
      for(const stop of draft.stops.filter(s=>s.day===day))list.append(el('li',`${stop.start}–${stop.end}  ${stop.name} · ${stop.stay_minutes}分钟${stop.required?' · 必去':''}${stop.opening_status==='unknown'?' · 营业待确认':''}`));
      for(const b of draft.breaks.filter(b=>b.day===day))list.append(el('li',`${b.start}–${b.end}  ${b.label}`));c.append(list);
    }
    for(const leg of draft.legs){const name=p=>state.pois.find(x=>x.poi_id===p)?.name||p;c.append(el('p',`${name(leg.from_poi_id)} → ${name(leg.to_poi_id)} · ${leg.duration_min??'未知'}分钟 · ${leg.provenance==='amap'?'高德路线':'估算，未核实道路连通'}`,'insp-note'));}
    for(const text of draft.warnings)c.append(el('p',text,'insp-tag'));
    for(const p of draft.unscheduled)c.append(el('p',`未安排：${p.name||p.poi_id} — ${p.reason}`));
    for(const t of draft.unmet_themes)c.append(el('p',`未满足：${state.themes.find(x=>x.theme_id===t.theme_id)?.name||'旅行体验'} — ${t.reason}`));
    for(const error of errors)c.append(el('p',error,'insp-tag'));
    if(empty) {
      const actions=el('div',undefined,'insp-actions');
      if(canRecommend) {
        actions.append(button('按体验推荐地点',recommendByExperience,'insp-primary'));
      }
      actions.append(button('查看地点候选',showCandidates),button('返回补充素材',()=>{
        close();composer.form.querySelector('textarea').focus();
      }));
      if(draft.unscheduled.length)actions.append(button('调整旅行设置',settingsDialog));
      c.append(actions);
      return;
    }
    const apply=button('应用到画板',async()=>{const result=await api('/drafts/'+id+'/apply','POST',{base_plan_hash:draft.base_plan_hash});await config.onApplied();await refresh();close();message('已应用到现有地图和画板');root.querySelector('.insp-message').append(button('撤销本次应用',async()=>{await api('/applications/'+result.application_id+'/undo','POST',{});await config.onApplied();await refresh();}));},'insp-primary');apply.disabled=!draft.can_apply;c.append(apply);
  }
  window.InspirationPanel={mount,setPlan,showPoi,destroy(){generation++;clearTimeout(timer);abort?.abort();close();root?.remove();}};
})();
