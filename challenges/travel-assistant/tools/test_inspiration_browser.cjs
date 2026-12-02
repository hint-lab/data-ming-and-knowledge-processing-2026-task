/* Reproducible browser acceptance, entirely against an isolated fixture server. */
const {chromium}=require(process.env.PLAYWRIGHT_PACKAGE || 'playwright');
const {spawn}=require('child_process');const fs=require('fs');const path=require('path');
const root=path.resolve(__dirname,'..'),out=process.env.INSPIRATION_TEST_OUTPUT||path.join(root,'work','inspiration-ui');fs.mkdirSync(out,{recursive:true});
const python=path.join(root,'.venv',...(process.platform==='win32'?['Scripts','python.exe']:['bin','python']));
const server=spawn(python,[path.join(__dirname,'inspiration_browser_server.py')],{cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
let logs='';server.stderr.on('data',d=>logs+=d);server.stdout.on('data',d=>logs+=d);
async function edgeMidpointGeometry(page){
  return page.locator('.fedge-label').first().evaluate(label=>{
    const path=document.querySelector(`.fedge-line[data-edge-id="${label.dataset.edgeId}"]`);
    const point=path.getPointAtLength(path.getTotalLength()/2),screenPoint=path.ownerSVGElement.createSVGPoint();
    screenPoint.x=point.x;screenPoint.y=point.y;
    const screen=screenPoint.matrixTransform(path.getScreenCTM()),rect=label.getBoundingClientRect();
    return {position:getComputedStyle(label).position,delta:Math.hypot(rect.left+rect.width/2-screen.x,rect.top+rect.height/2-screen.y),x:screen.x,y:screen.y};
  });
}
(async()=>{let browser;
try {
  let ready=false;
  for(let i=0;i<80;i++){try{if((await fetch('http://127.0.0.1:5058/api/status')).ok){ready=true;break;}}catch{}await new Promise(r=>setTimeout(r,250));}
  if(!ready)throw new Error('Server not ready: '+logs);
  browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL || undefined});const page=await browser.newPage({viewport:{width:1440,height:900}});const errors=[],routePosts=[],canvasPuts=[];page.on('pageerror',e=>errors.push(e.message));page.on('dialog',dialog=>dialog.accept());page.on('request',request=>{if(request.method()==='POST'&&request.url().endsWith('/api/routes'))routePosts.push(request.url());if(request.method()==='PUT'&&/\/api\/plans\/[^/]+\/canvas$/.test(request.url()))canvasPuts.push(request.url());});
  await page.goto('http://127.0.0.1:5058');await page.locator('.insp-card footer').first().waitFor();
  await page.screenshot({path:path.join(out,'desktop-sources.png')});
  const inspirationButtonStyle=await page.locator('#inspiration .insp-controls>.insp-primary').evaluate(el=>({background:getComputedStyle(el).backgroundColor,align:getComputedStyle(el).alignItems}));
  if(inspirationButtonStyle.background!=='rgba(0, 0, 0, 0)'&&inspirationButtonStyle.background!=='transparent')throw new Error('Legacy bright primary background remains: '+inspirationButtonStyle.background);
  const summaryAlign=await page.locator('#inspiration .insp-summary').evaluate(el=>getComputedStyle(el).alignItems);
  if(summaryAlign!=='center')throw new Error('Summary text is not vertically centered');
  const compactControls=await page.evaluate(()=>{
    const textRect=element=>{const range=document.createRange();range.selectNodeContents(element);return range.getBoundingClientRect();};
    const source=document.querySelector('.insp-card'),sourceText=source.querySelector('.insp-excerpt');
    const summary=document.querySelector('.insp-summary'),summaryRow=summary.parentElement;
    const conversation=document.querySelector('#conversationPanel'),conversationSummary=conversation.querySelector(':scope>summary');
    return {
      sourceInset:textRect(sourceText).left-source.getBoundingClientRect().left,
      summaryWidth:summary.getBoundingClientRect().width,summaryRowWidth:summaryRow.getBoundingClientRect().width,
      summaryInset:textRect(summary).left-summary.getBoundingClientRect().left,
      conversationWidth:conversationSummary.getBoundingClientRect().width,conversationParentWidth:conversation.getBoundingClientRect().width,
      conversationInset:textRect(conversationSummary).left-conversationSummary.getBoundingClientRect().left,
    };
  });
  if(compactControls.sourceInset<8||compactControls.summaryInset<8||compactControls.conversationInset<8)throw new Error('Text is too close to a control border: '+JSON.stringify(compactControls));
  if(compactControls.summaryWidth>=compactControls.summaryRowWidth-40||compactControls.conversationWidth>=compactControls.conversationParentWidth-40)throw new Error('Summary controls are not content-width: '+JSON.stringify(compactControls));
  const planNameLayout=await page.locator('#planName').evaluate(element=>({align:getComputedStyle(element).textAlign,padding:parseFloat(getComputedStyle(element).paddingLeft)}));
  if(planNameLayout.align!=='center'||planNameLayout.padding<14)throw new Error('Plan name is cramped or not centered: '+JSON.stringify(planNameLayout));
  await page.locator('.insp-options>summary').click();
  await page.locator('.insp-options[open]').waitFor();
  const optionsLayout=await page.locator('.insp-options').evaluate(element=>{
    const selected=element.querySelector('.insp-intents button[aria-pressed=true]'),style=getComputedStyle(selected),face=getComputedStyle(selected,'::before');
    return {width:element.getBoundingClientRect().width,available:element.parentElement.getBoundingClientRect().width,summaryWidth:element.querySelector(':scope>summary').getBoundingClientRect().width,background:style.backgroundColor,faceBackground:face.backgroundColor};
  });
  if(optionsLayout.width>=optionsLayout.available-40||optionsLayout.summaryWidth>=optionsLayout.width-20)throw new Error('Expanded analysis settings are not compact: '+JSON.stringify(optionsLayout));
  if(optionsLayout.background!=='rgba(0, 0, 0, 0)'&&optionsLayout.background!=='transparent'||optionsLayout.faceBackground==='rgb(216, 235, 191)')throw new Error('Selected intent retains a green background: '+JSON.stringify(optionsLayout));
  await page.screenshot({path:path.join(out,'analysis-settings-compact.png')});
  await page.locator('.insp-options>summary').click();
  const overlaps=await page.evaluate(()=>{
    const rows=[];
    for(const el of document.querySelectorAll('button:not([disabled])')){
      const raw=el.getBoundingClientRect(),style=getComputedStyle(el);
      if(!raw.width||!raw.height||style.visibility==='hidden'||style.display==='none')continue;
      if(el.closest('details:not([open])')&&!el.closest('summary'))continue;
      let left=Math.max(0,raw.left),right=Math.min(innerWidth,raw.right),top=Math.max(0,raw.top),bottom=Math.min(innerHeight,raw.bottom);
      for(let parent=el.parentElement;parent;parent=parent.parentElement){
        const overflow=getComputedStyle(parent);
        const clip=parent.getBoundingClientRect();
        if(/hidden|auto|scroll|clip/.test(overflow.overflowY)){top=Math.max(top,clip.top);bottom=Math.min(bottom,clip.bottom);}
        if(/hidden|auto|scroll|clip/.test(overflow.overflowX)){left=Math.max(left,clip.left);right=Math.min(right,clip.right);}
      }
      if(right-left>1&&bottom-top>1)rows.push({el,r:{x:left,y:top,left,right,top,bottom,width:right-left,height:bottom-top}});
    }
    const conflicts=[];
    for(let i=0;i<rows.length;i++)for(let j=i+1;j<rows.length;j++){
      const a=rows[i],b=rows[j],w=Math.min(a.r.right,b.r.right)-Math.max(a.r.left,b.r.left),h=Math.min(a.r.bottom,b.r.bottom)-Math.max(a.r.top,b.r.top);
      if(w>1&&h>1)conflicts.push(`${a.el.id||a.el.className}(${a.el.textContent.trim()})[${a.r.x},${a.r.y},${a.r.width},${a.r.height}] <> ${b.el.id||b.el.className}(${b.el.textContent.trim()})[${b.r.x},${b.r.y},${b.r.width},${b.r.height}]`);
    }
    return conflicts;
  });
  if(overlaps.length)throw new Error('Overlapping button hit areas: '+overlaps.join(', '));
  const newPlanBounds=await page.locator('#btnNewPlan').boundingBox();
  await page.mouse.move(newPlanBounds.x+2,newPlanBounds.y+2);
  await page.mouse.down();
  if(!await page.locator('#btnNewPlan').evaluate(el=>el.classList.contains('is-pressing')))throw new Error('Press feedback missing');
  await page.mouse.up();
  if(!await page.locator('#btnNewPlan').evaluate(el=>el.classList.contains('is-rebounding')))throw new Error('Rebound feedback missing');
  await page.locator('#modalNewPlan').waitFor({state:'visible'});
  await page.locator('#newPlanCancel').click();
  const composer=page.locator('#inspiration .insp-composer');
  const text=composer.getByRole('textbox',{name:'攻略文字'});
  const add=composer.getByRole('button',{name:'添加素材',exact:true});
  const picker=composer.getByLabel('选择截图');
  const previews=composer.locator('.insp-previews li');
  if(await add.isEnabled()||await composer.locator('input').count()!==1)throw new Error('Unexpected empty composer fields');
  await page.context().grantPermissions(['clipboard-read','clipboard-write']);
  await page.evaluate(()=>navigator.clipboard.writeText('测试公园适合慢慢散步。'));
  await text.focus();
  await text.press('ControlOrMeta+v');
  await page.waitForFunction(()=>document.querySelector('#inspiration .insp-composer textarea').value==='测试公园适合慢慢散步。');
  const screenshot=path.join(out,'desktop-sources.png');
  const chooser=page.waitForEvent('filechooser');
  await picker.click();
  await (await chooser).setFiles([screenshot,screenshot]);
  if(await previews.count()!==2)throw new Error('File selection did not show both previews');
  await previews.last().getByRole('button').click();
  if(await previews.count()!==1)throw new Error('Preview removal failed');
  const bytes=[...fs.readFileSync(screenshot)];
  for(const type of ['paste','drop']){
    await text.evaluate((element,{type,bytes})=>{
      const transfer=new DataTransfer();
      transfer.items.add(new File([new Uint8Array(bytes)],'copied.png',{type:'image/png'}));
      element.dispatchEvent(type==='paste'
        ?new ClipboardEvent('paste',{clipboardData:transfer,bubbles:true,cancelable:true})
        :new DragEvent('drop',{dataTransfer:transfer,bubbles:true,cancelable:true}));
    },{type,bytes});
  }
  if(await previews.count()!==3)throw new Error('Pasted or dropped screenshot missing');
  await add.click();
  const mixed=page.locator('.insp-card').filter({hasText:'测试公园适合慢慢散步。'});
  await mixed.locator('img').waitFor();
  if(!(await mixed.textContent()).includes('1 张截图')||await text.inputValue()||await previews.count())throw new Error('Mixed import, dedup or draft reset failed');
  await picker.setInputFiles(screenshot);
  await add.click();
  await page.locator('.insp-card').filter({hasText:'截图素材'}).locator('img').waitFor();
  await text.fill('在街区散步。');
  await add.click();
  const textOnly=page.locator('.insp-card').filter({hasText:'在街区散步。'});
  await textOnly.click();
  await page.getByRole('button',{name:'编辑素材',exact:true}).click();
  const editor=page.locator('.insp-dialog .insp-composer');
  if(await editor.locator('input').count()!==1)throw new Error('Unexpected editor fields');
  await editor.getByRole('textbox',{name:'攻略文字'}).fill('在安静的街区散步。');
  await editor.getByRole('button',{name:'保存修改'}).click();
  await page.locator('.insp-dialog').waitFor({state:'detached'});
  await page.locator('.insp-card').filter({hasText:'在安静的街区散步。'}).waitFor();
  await page.getByRole('button',{name:'确认目的地',exact:true}).click();await page.locator('.insp-dialog input').fill('上海');await page.getByRole('button',{name:'查找城市',exact:true}).click();await page.locator('.insp-dialog').getByRole('button',{name:'上海市',exact:true}).click();await page.locator('.insp-dialog').waitFor({state:'detached'});
  await page.getByRole('button',{name:'分析素材',exact:true}).click();await page.waitForFunction(()=>document.querySelector('.insp-message')?.textContent==='处理完成',{timeout:30000});
  if(await page.locator('.insp-theme').count()<1)throw new Error('No themes');
  const themeLayout=await page.locator('.insp-theme').first().evaluate(element=>{
    const style=getComputedStyle(element),range=document.createRange();range.selectNodeContents(element);
    const text=range.getBoundingClientRect(),box=element.getBoundingClientRect();
    return {padding:parseFloat(style.paddingLeft),centerDelta:Math.abs(text.left+text.width/2-box.left-box.width/2)};
  });
  if(themeLayout.padding<10||themeLayout.centerDelta>2)throw new Error('Theme text is cramped or off-center: '+JSON.stringify(themeLayout));
  await page.locator('.insp-theme').first().click();await page.getByRole('button',{name:'确认此主题',exact:true}).click();await page.locator('.insp-dialog').waitFor({state:'detached'});
  const candidateList = page.locator('.insp-summary');
  const boardAdd = page.getByRole('button',{name:'加入画板：测试公园',exact:true});
  const boardMark = page.getByRole('img',{name:'已加入画板',exact:true});
  const closeCandidates = page.locator('.insp-dialog').getByRole('button',{name:'关闭',exact:true});
  await candidateList.click();
  const rightAligned = await boardAdd.evaluate(element =>
    Math.abs(element.getBoundingClientRect().right - element.parentElement.getBoundingClientRect().right) < 2);
  if(!rightAligned)throw new Error('Add to canvas button is not at the right edge of the candidate');
  await page.getByRole('button',{name:'查看依据',exact:true}).first().click();
  const scoreSummary=page.locator('.insp-score-details>summary');await scoreSummary.waitFor();
  const scoreLayout=await scoreSummary.evaluate(element=>{
    const box=element.getBoundingClientRect(),section=element.closest('section').getBoundingClientRect(),range=document.createRange();range.selectNodeContents(element);
    return {width:box.width,sectionWidth:section.width,inset:range.getBoundingClientRect().left-box.left,padding:parseFloat(getComputedStyle(element).paddingLeft)};
  });
  if(scoreLayout.width>=scoreLayout.sectionWidth-40||scoreLayout.inset<10||scoreLayout.padding<12)throw new Error('Score details are too wide or cramped: '+JSON.stringify(scoreLayout));
  await page.screenshot({path:path.join(out,'score-details-compact.png')});
  await scoreSummary.click();await page.locator('.insp-score-details pre').waitFor({state:'visible'});
  await closeCandidates.click();await candidateList.click();await boardAdd.waitFor();
  await boardAdd.click();
  await boardMark.waitFor();
  await closeCandidates.click();
  await page.locator('.fnode').first().waitFor();
  await candidateList.click();
  await boardMark.waitFor();
  await closeCandidates.click();
  await page.locator('#btnUndo').click();
  await page.locator('.fnode').first().waitFor({state:'detached'});
  await candidateList.click();
  await boardAdd.waitFor();
  await closeCandidates.click();
  await page.getByRole('button',{name:'生成行程',exact:true}).click();await page.getByRole('button',{name:'生成预览',exact:true}).click();await page.getByRole('button',{name:'应用到画板',exact:true}).waitFor({timeout:30000});await page.screenshot({path:path.join(out,'desktop-draft.png')});
  await page.getByRole('button',{name:'应用到画板',exact:true}).click();await page.locator('.insp-dialog').waitFor({state:'detached'});await page.locator('.fnode').first().waitFor();await page.screenshot({path:path.join(out,'desktop-applied.png')});
  const canvasCount=await page.locator('.fnode').count();if(canvasCount<1)throw new Error('No canvas nodes');
  const cardImage=page.locator('.fnode .animal-photo img').first();
  await page.waitForFunction(()=>{const image=document.querySelector('.fnode .animal-photo img');return image?.currentSrc.includes('/media/cards/')&&image.complete&&image.naturalWidth>0;});
  if(!await cardImage.getAttribute('src'))throw new Error('POI photo was not assigned to the card');
  // Version B reuses one map instance when moving between preview and canvas.
  await page.locator('#mapPreviewHost .leaflet-container').waitFor();
  const mapControlAlignment=await page.locator('#mapPreviewHost .leaflet-bar a').evaluateAll(elements=>elements.map(element=>{
    const style=getComputedStyle(element),range=document.createRange();range.selectNodeContents(element);
    const text=range.getBoundingClientRect(),box=element.getBoundingClientRect();
    return {display:style.display,align:style.alignItems,justify:style.justifyContent,delta:Math.abs(text.left+text.width/2-box.left-box.width/2)};
  }));
  if(mapControlAlignment.length<3||mapControlAlignment.some(item=>item.display!=='flex'||item.align!=='center'||item.justify!=='center'||item.delta>2))throw new Error('Map symbols are not centered: '+JSON.stringify(mapControlAlignment));
  await page.locator('#btnExpandMap').click();
  await page.waitForFunction(()=>document.querySelector('#mapWrap').parentElement.id==='canvascol');
  if(await page.locator('#canvasWrap').isVisible())throw new Error('Canvas remained visible in map mode');
  if(await page.locator('#btnAddCard').isVisible())throw new Error('Add card remained visible in map mode');
  await page.locator('#btnModeToggle').click();
  if(await page.locator('#btnModeToggle').getAttribute('aria-pressed')!=='true')throw new Error('Map tab toggled off on repeat click');
  await page.locator('#btnCanvasMode').click();
  await page.waitForFunction(()=>document.querySelector('#mapWrap').parentElement.id==='mapPreviewHost');
  if(!await page.locator('#btnAddCard').isVisible())throw new Error('Add card did not reappear in canvas mode');
  if(await page.locator('.fnode').count()!==canvasCount)throw new Error('Map switching lost canvas nodes');
  await page.locator('.travel-settings>summary').click();
  if(!(await page.locator('#budgetSelect').isVisible())||!(await page.locator('#btnPreferences').isVisible()))throw new Error('Travel settings inaccessible');
  await page.locator('.travel-settings>summary').click();
  await page.locator('#tabChat').click();
  if(!(await page.locator('#inputBox').isVisible()))throw new Error('Conversation input inaccessible');
  await page.locator('#tabInspiration').click();
  await page.locator('#workbench').evaluate(el=>el.scrollTop=0);
  await page.screenshot({path:path.join(out,'version-b-desktop.png')});
  for(const [name,width,height] of [['tablet',1024,768],['mobile',390,844]]){
    await page.setViewportSize({width,height});await page.waitForTimeout(350);await page.screenshot({path:path.join(out,name+'.png')});
    const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1);if(overflow)throw new Error(name+' horizontal overflow');
  }
  await page.setViewportSize({width:1440,height:900});await page.locator('.insp-card').first().click();await page.locator('.insp-dialog').waitFor({state:'visible'});await page.keyboard.press('Escape');await page.locator('.insp-dialog').waitFor({state:'detached'});
  await page.setViewportSize({width:390,height:844});
  await page.locator('#tabbar [data-tab=side]').click();
  if(!(await page.locator('#btnNewPlan').isVisible()))throw new Error('Mobile new plan inaccessible');
  await page.locator('#tabbar [data-tab=chat]').click();
  await page.locator('#tabChat').click();
  const inputBox=await page.locator('#chatcol').boundingBox();
  if(!inputBox || await page.locator('#inspirationHost').isVisible())throw new Error('Mobile chat mode is not visible on its own');
  await page.locator('#tabInspiration').click();
  await page.locator('#tabbar [data-tab=canvas]').click();
  if(!(await page.locator('#canvasWrap').isVisible()))throw new Error('Mobile canvas inaccessible');
  await page.locator('#tabbar [data-tab=chat]').click();
  await page.setViewportSize({width:1440,height:900});

  await page.locator('#btnNewPlan').click();
  await page.locator('#newPlanName').fill('空白画板测试');
  await page.locator('#newPlanDest').fill('上海');
  await page.locator('#newPlanOk').click();
  await page.getByRole('button',{name:'确认目的地',exact:true}).click();
  await page.locator('.insp-dialog input').fill('上海');
  await page.getByRole('button',{name:'查找城市',exact:true}).click();
  await page.locator('.insp-dialog').getByRole('button',{name:'上海市',exact:true}).click();
  await page.locator('.insp-dialog').waitFor({state:'detached'});
  if(await page.locator('.fnode').count())throw new Error('The new plan should have a blank canvas');

  const generate=page.getByRole('button',{name:'生成行程',exact:true});
  const generatePreview=page.getByRole('button',{name:'生成预览',exact:true});
  const analyze=page.getByRole('button',{name:'分析素材',exact:true});
  await analyze.click();
  await page.locator('.insp-message').getByText('请先粘贴攻略文字或添加截图。').waitFor();
  await generate.click();
  await generatePreview.click();
  await page.getByRole('heading',{name:'还没有排入地点'}).waitFor();
  if(await page.locator('.insp-dialog .insp-steps').count()||await page.getByRole('button',{name:'应用到画板',exact:true}).count())throw new Error('Empty preview contained a schedule or apply action');
  await page.getByRole('button',{name:'返回补充素材'}).click();
  await text.fill('第一天：测试公园散步。');
  await generate.click();
  await generatePreview.click();
  await page.locator('.insp-dialog .insp-steps').getByText('测试公园',{exact:false}).waitFor();
  if(await text.inputValue())throw new Error('Generation did not save the pending text');
  await page.getByRole('button',{name:'应用到画板',exact:true}).click();
  await page.locator('.insp-dialog').waitFor({state:'detached'});
  const animalNode=page.locator('.fnode').first();
  await page.locator('#btnZoomFit').click();await page.waitForTimeout(200);
  const animalDetailBox=await animalNode.locator('.animal-figure').boundingBox();await page.mouse.move(animalDetailBox.x+animalDetailBox.width/2,animalDetailBox.y+animalDetailBox.height/2);
  await page.locator('.animal-tooltip-portal').getByText('测试公园',{exact:true}).waitFor({state:'visible'});
  await animalNode.locator('.animal-expand').click();
  await animalNode.locator('.child-add').click();
  await page.locator('#childTitle').fill('湖边游船');
  await page.locator('#childDetails').fill('测试游玩项目，约30分钟。');
  await page.locator('#childSave').click();
  await animalNode.locator('.animal-child').first().waitFor();
  const oneChildHeight=await animalNode.locator('.animal-accordion').evaluate(el=>el.scrollHeight);
  await animalNode.locator('.child-add').click();
  await page.locator('#childKind').selectOption('package');
  await page.locator('#childTitle').fill('双人野餐套餐');
  await page.locator('#childDetails').fill('测试套餐，包含两份点心。');
  await page.locator('#childSave').click();
  await animalNode.locator('.animal-child').nth(1).waitFor();
  const twoChildHeight=await animalNode.locator('.animal-accordion').evaluate(el=>el.scrollHeight);
  if(twoChildHeight<=oneChildHeight)throw new Error('Accordion did not grow with child cards');
  await page.screenshot({path:path.join(out,'animal-children-expanded.png')});
  const secondChild=animalNode.locator('.animal-child').nth(1);
  await secondChild.hover();
  await secondChild.locator('.child-edit').click();
  await page.locator('#childDetails').fill('已编辑的套餐详情。');
  await page.locator('#childSave').click();
  await secondChild.hover();
  if(!(await secondChild.locator('.animal-child-tooltip').textContent()).includes('已编辑'))throw new Error('Child edit was not rendered');
  await secondChild.locator('.child-delete').click();
  await page.waitForFunction(()=>document.querySelectorAll('.fnode .animal-child').length===1);
  if(await animalNode.locator('.animal-child').count()!==1)throw new Error('Child deletion failed');
  const firstChild=animalNode.locator('.animal-child').first();
  await firstChild.hover();await firstChild.locator('.child-delete').click();
  await animalNode.locator('.animal-child').waitFor({state:'detached'});
  await page.screenshot({path:path.join(out,'animal-accordion.png')});
  await text.fill('第二篇攻略：在街区散步。');
  await analyze.click();
  const analyzed=page.locator('.insp-card').filter({hasText:'第二篇攻略：在街区散步。'});
  await analyzed.getByText('已完成',{exact:true}).waitFor();
  if(await text.inputValue())throw new Error('Analysis did not save the pending text');

  await page.locator('#btnAddCard').click();
  await page.locator('#newCardType').selectOption('meal');
  await page.locator('#newCardTitle').fill('测试餐厅');
  await page.locator('#newCardManual[open]').waitFor();
  await page.locator('#newCardUrl').fill('https://example.test/restaurant');
  await page.locator('#newCardOk').click();
  await page.waitForFunction(()=>document.querySelectorAll('.fnode').length===2);
  const decorations=await page.locator('.fnode .animal-figure').evaluateAll(elements=>elements.map(element=>{
    const shape=element.querySelector('.paw-print>g');
    return {kind:element.dataset.decoration,markup:shape?.innerHTML||'',toes:shape?.querySelectorAll('ellipse').length||0,pads:shape?.querySelectorAll('path').length||0,strokes:shape?.querySelectorAll('[stroke]').length||0,antlers:element.querySelectorAll('.antler-badge').length};
  }));
  const cats=decorations.filter(item=>item.kind==='猫爪'),deer=decorations.filter(item=>item.kind==='鹿角');
  if(cats.some(paw=>paw.toes!==4||paw.pads!==1||paw.strokes!==0)||new Set(cats.map(paw=>paw.markup)).size>1||deer.some(item=>item.antlers!==2||item.markup)||cats.length+deer.length!==decorations.length)throw new Error('Invalid cat/deer card decoration: '+JSON.stringify(decorations));
  const decorationSamples=await page.evaluate(()=>{
    const result={};
    for(let index=0;index<100&&Object.keys(result).length<2;index++){
      const made=window.AnimalPaper.create({card_id:`decoration-fixture-${index}`,title:'装饰验收',type:'attraction'},[],false),kind=made.root.dataset.decoration;
      if(result[kind])continue;
      const host=document.createElement('div');host.className='fnode';host.style.visibility='hidden';host.append(made.root);document.getElementById('nodeLayer').append(host);
      const photo=made.root.querySelector('.animal-photo'),paw=made.root.querySelector('.paw-print>g'),antlers=[...made.root.querySelectorAll('.antler-print>g')],badges=[...made.root.querySelectorAll('.antler-badge')],photoStyle=getComputedStyle(photo,'::before');
      result[kind]={border:photoStyle.borderTopColor,mask:photoStyle.maskImage,paw:paw?getComputedStyle(paw).fill:null,antlerColors:antlers.map(item=>getComputedStyle(item).stroke),antlers:antlers.length,antlerSizes:badges.map(item=>({width:parseFloat(getComputedStyle(item).width),height:parseFloat(getComputedStyle(item).height)}))};
      host.remove();
    }
    return result;
  });
  if(decorationSamples['猫爪']?.border!=='rgb(255, 255, 255)'||decorationSamples['猫爪']?.paw!=='rgb(246, 180, 195)'||decorationSamples['猫爪']?.mask!=='none')throw new Error('Cat cards do not have a complete white border and lighter pink paws: '+JSON.stringify(decorationSamples));
  if(decorationSamples['鹿角']?.border!=='rgb(47, 93, 72)'||decorationSamples['鹿角']?.antlers!==2||decorationSamples['鹿角'].antlerColors.some(color=>color!=='rgb(138, 90, 54)')||decorationSamples['鹿角'].antlerSizes.some(size=>Math.abs(size.width-43)>.1||Math.abs(size.height-48)>.1))throw new Error('Deer cards do not have the expected green border and smaller brown antlers: '+JSON.stringify(decorationSamples));
  await page.locator('#btnZoomFit').click();
  await page.waitForTimeout(650);
  const firstAnimal=page.locator('.fnode').nth(0),secondAnimal=page.locator('.fnode').nth(1);
  await firstAnimal.locator('.animal-photo').click();
  await firstAnimal.locator('.node-del').waitFor({state:'visible'});
  const removeLayout=await firstAnimal.evaluate(element=>{
    const photo=element.querySelector('.animal-photo').getBoundingClientRect(),remove=element.querySelector('.node-del').getBoundingClientRect(),style=getComputedStyle(element.querySelector('.node-del'));
    return {text:element.querySelector('.node-del').textContent,color:style.color,rightOffset:remove.right-photo.right,bottomOffset:remove.bottom-photo.bottom,centerY:remove.top+remove.height/2,photoBottom:photo.bottom,photoHeight:photo.height};
  });
  if(removeLayout.text!=='✕'||removeLayout.color!=='rgb(200, 62, 70)'||Math.abs(removeLayout.rightOffset-10)>3||Math.abs(removeLayout.bottomOffset-10)>3||removeLayout.centerY<removeLayout.photoBottom-removeLayout.photoHeight*.25)throw new Error('Card removal is not a red cross at the photo bottom-right: '+JSON.stringify(removeLayout));
  await secondAnimal.evaluate(el=>el.dispatchEvent(new PointerEvent('pointerenter')));
  const outBox=await firstAnimal.locator('.handle.out').boundingBox(),targetBox=await secondAnimal.locator('.animal-photo').boundingBox(),inBox=await secondAnimal.locator('.handle.in').boundingBox();
  const snapPoint={x:inBox.x-30,y:inBox.y+inBox.height/2};
  await page.mouse.move(outBox.x+outBox.width/2,outBox.y+outBox.height/2);
  await page.mouse.down();
  await page.mouse.move(snapPoint.x,snapPoint.y,{steps:14});
  if(!await secondAnimal.evaluate(el=>el.classList.contains('connect-target'))||!await page.locator('.connection-draft.is-snapping').count())throw new Error('Near-endpoint connection did not snap or show target feedback');
  await page.mouse.up();
  await secondAnimal.evaluate(el=>el.dispatchEvent(new PointerEvent('pointerleave')));
  try {
    await page.locator('.fedge-label').waitFor({timeout:6000});
  } catch (error) {
    console.error('CONNECT_DEBUG',await page.evaluate(()=>({save:document.getElementById('saveState')?.textContent,nodes:document.querySelectorAll('.fnode').length,edges:document.querySelectorAll('.fedge-label').length,bodyTab:document.body.dataset.tab,visibleCanvas:!!document.getElementById('canvasWrap')?.offsetParent})),{routePosts:routePosts.length,canvasPuts:canvasPuts.length,outBox,targetBox});
    await page.screenshot({path:path.join(out,'connect-debug.png')});
    throw error;
  }
  const initialMidpoint=await edgeMidpointGeometry(page);
  if(initialMidpoint.position!=='absolute'||initialMidpoint.delta>2)throw new Error('Edge label is not at the actual path midpoint: '+JSON.stringify(initialMidpoint));
  await page.locator('.fnode').evaluateAll(elements=>elements.forEach(element=>element.dispatchEvent(new PointerEvent('pointerenter'))));
  const edgeHoverPoint=await page.locator('.fedge-line').first().evaluate(path=>{
    for(const fraction of [.15,.2,.25,.35,.4,.6,.65,.75,.8,.85]){
      const point=path.getPointAtLength(path.getTotalLength()*fraction),screenPoint=path.ownerSVGElement.createSVGPoint();screenPoint.x=point.x;screenPoint.y=point.y;
      const screen=screenPoint.matrixTransform(path.getScreenCTM());
      if(document.elementFromPoint(screen.x,screen.y)?.classList.contains('fedge-hit'))return {x:screen.x,y:screen.y};
    }
    return null;
  });
  if(!edgeHoverPoint)throw new Error('No unobstructed edge hit point found');
  await page.mouse.move(edgeHoverPoint.x,edgeHoverPoint.y);
  await page.waitForTimeout(250);
  const hoverDebug=await page.evaluate(point=>({
    hovered:document.querySelector('.fedge-line')?.classList.contains('is-hovered'),
    stack:document.elementsFromPoint(point.x,point.y).map(element=>({tag:element.tagName,cls:element.getAttribute('class'),pointer:getComputedStyle(element).pointerEvents})),
    hit:document.querySelector('.fedge-hit')?.getBoundingClientRect().toJSON(),
  }),edgeHoverPoint);
  if(!hoverDebug.hovered){await page.screenshot({path:path.join(out,'edge-hover-debug.png')});throw new Error('Edge hover feedback missing: '+JSON.stringify({edgeHoverPoint,hoverDebug}));}
  const orderBeforeDrag=await page.locator('.fnode > .animal-figure > .animal-tooltip > .animal-start-time').allTextContents();
  const routesAfterConnect=routePosts.length;
  const secondBox=await secondAnimal.locator('.animal-photo').boundingBox();
  const putsBeforeDrag=canvasPuts.length;
  await page.mouse.move(secondBox.x+secondBox.width/2,secondBox.y+secondBox.height/2);
  await page.mouse.down();
  await page.mouse.move(secondBox.x+secondBox.width/2+90,secondBox.y+secondBox.height/2-120,{steps:12});
  await page.mouse.up();
  for(let i=0;i<50&&canvasPuts.length<=putsBeforeDrag;i++)await page.waitForTimeout(100);
  if(canvasPuts.length<=putsBeforeDrag)throw new Error('Position drag was not persisted');
  const draggedMidpoint=await edgeMidpointGeometry(page);
  if(draggedMidpoint.delta>2||Math.hypot(draggedMidpoint.x-initialMidpoint.x,draggedMidpoint.y-initialMidpoint.y)<20)throw new Error('Edge label did not follow the dragged path midpoint: '+JSON.stringify({initialMidpoint,draggedMidpoint}));
  if(routePosts.length!==routesAfterConnect)throw new Error('Position drag unexpectedly recalculated routes');
  const orderAfterDrag=await page.locator('.fnode > .animal-figure > .animal-tooltip > .animal-start-time').allTextContents();
  if(JSON.stringify(orderBeforeDrag)!==JSON.stringify(orderAfterDrag))throw new Error('Position drag changed edge-based itinerary order: '+JSON.stringify({orderBeforeDrag,orderAfterDrag}));
  const routesBeforeWander=routePosts.length,putsBeforeWander=canvasPuts.length;
  await page.waitForTimeout(1400);
  if(routePosts.length!==routesBeforeWander||canvasPuts.length!==putsBeforeWander)throw new Error('Ambient wandering caused network persistence');
  await secondAnimal.locator('.animal-expand').click();
  await page.locator('#btnUndo').click();
  await secondAnimal.locator('.animal-expand[aria-expanded="false"]').waitFor();
  await page.locator('#btnRedo').click();
  await secondAnimal.locator('.animal-expand[aria-expanded="true"]').waitFor();
  await secondAnimal.locator('.child-add').click();
  await page.locator('#childTitle').fill('持久化测试菜品');
  await page.locator('#childDetails').fill('刷新后仍应保留。');
  await page.locator('#childSave').click();
  await secondAnimal.locator('.animal-child').waitFor();
  const persistentNodeId=await secondAnimal.getAttribute('data-node-id');
  await page.reload();
  await page.locator(`.fnode[data-node-id="${persistentNodeId}"] .animal-expand[aria-expanded="true"]`).waitFor();
  await page.getByText('持久化测试菜品',{exact:true}).first().waitFor();
  const persistedChild=page.locator(`.fnode[data-node-id="${persistentNodeId}"] .animal-child`);
  const persistedChildBox=await persistedChild.boundingBox();await page.mouse.move(persistedChildBox.x+persistedChildBox.width/2,persistedChildBox.y+persistedChildBox.height/2);await persistedChild.locator('.child-delete').click();
  await persistedChild.waitFor({state:'detached'});

  if(errors.length)throw new Error(errors.join('\n'));
  const result={passed:true,viewports:['1440×900','1024×768','390×844'],canvasCount,jsErrors:errors,workflow:'mixed, text-only and screenshot-only import → edit → city → analyze → theme confirmation → draft → apply → source drawer/Escape',workspaceChecks:['shared map preview/expanded mode','repeat map tab','add card only visible in canvas mode','canvas retained','travel settings','conversation access','mobile plan creation entry','mobile chat layout','mobile canvas','automatic POI photo download, local WebP cache and image display','animal hover details','child CRUD and accordion growth','expanded persistence after reload','edge order survives position drag','edge midpoint and wide-path hover feedback','near-endpoint connection snapping','continuous white border and lighter pink cat paws','20-percent smaller antlers on green deer cards','compact score details disclosure','bottom-right red card removal','compact analysis settings without green selection fill','centered plan name and compact control typography','centered map symbols','zero route/save requests during wandering','button edge hit and press/rebound feedback'],fixtureOnly:true};fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{if(browser)await browser.close();server.kill();fs.writeFileSync(path.join(out,'server.log'),logs);}
})().catch(e=>{console.error(e);process.exitCode=1;});

