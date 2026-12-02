const {chromium}=require(process.env.PLAYWRIGHT_PACKAGE||'playwright');
const {spawn}=require('child_process');const fs=require('fs'),path=require('path');
const root=path.resolve(__dirname,'..'),out=process.env.FEATURE_TEST_OUTPUT||path.join(root,'work','features-ui');fs.mkdirSync(out,{recursive:true});
const python=path.join(root,'.venv',...(process.platform==='win32'?['Scripts','python.exe']:['bin','python']));
const server=spawn(python,[path.join(__dirname,'inspiration_browser_server.py')],{cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
let logs='';server.stderr.on('data',d=>logs+=d);server.stdout.on('data',d=>logs+=d);
const base='http://127.0.0.1:5058';
async function sources(plan){const response=await fetch(`${base}/api/plans/${plan}/inspiration`);return (await response.json()).data.sources;}
async function assertReputationContained(page,panelSelector,bodySelector){
  await page.locator(panelSelector).evaluate(panel=>{panel.style.maxHeight='360px';});
  await page.locator(`${panelSelector} .rep-summary-text`).evaluateAll(spans=>spans.forEach(span=>{span.textContent+='12345678901234567890';}));
  const result=await page.locator(bodySelector).evaluate(body=>{
    body.scrollTop=0;
    const bodyRect=body.getBoundingClientRect(),first=body.querySelector('.rep-starline').getBoundingClientRect();
    const horizontal=[...body.querySelectorAll('*')].filter(element=>{
      const style=getComputedStyle(element);if(style.display==='none'||style.visibility==='hidden')return false;
      const rect=element.getBoundingClientRect();if(!rect.width&&!rect.height)return false;
      return rect.left<bodyRect.left-1||rect.right>bodyRect.right+1;
    }).map(element=>element.className);
    const summaryOverflow=[...body.querySelectorAll('.rep-cred > summary,.rep-sources > summary')].flatMap(summary=>{
      const span=summary.querySelector('.rep-summary-text'),spanRect=span.getBoundingClientRect(),summaryRect=summary.getBoundingClientRect(),range=document.createRange();
      range.selectNodeContents(span);const textRect=range.getBoundingClientRect();
      return textRect.left<spanRect.left-1||textRect.right>spanRect.right+1||spanRect.left<summaryRect.left+7||spanRect.right>summaryRect.right+1?[{text:summary.textContent,textLeft:textRect.left,textRight:textRect.right,spanRight:spanRect.right,summaryLeft:summaryRect.left,summaryRight:summaryRect.right,leftInset:spanRect.left-summaryRect.left}]:[];
    });
    const scrollable=body.scrollHeight>body.clientHeight+1,scrollWidth=body.scrollWidth,clientWidth=body.clientWidth;
    body.scrollTop=body.scrollHeight;
    const footer=body.querySelector('.rep-block > .rep-foot:last-child').getBoundingClientRect(),after=body.getBoundingClientRect();
    return {horizontal,summaryOverflow,scrollable,scrollWidth,clientWidth,firstCovered:first.top<bodyRect.top-1,bottomContained:footer.bottom<=after.bottom+1&&footer.top>=after.top-1};
  });
  if(result.horizontal.length||result.summaryOverflow.length||result.scrollWidth>result.clientWidth+1||result.firstCovered||!result.bottomContained||!result.scrollable)throw new Error('Reputation content escaped its frame: '+JSON.stringify(result));
}
(async()=>{let browser;
try{
  let ready=false;for(let i=0;i<80;i++){try{if((await fetch(base+'/api/status')).ok){ready=true;break;}}catch{}await new Promise(r=>setTimeout(r,250));}
  if(!ready)throw new Error('Server not ready: '+logs);
  browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL||undefined});
  const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[],reputationRequests=[],placeSearches=[];page.on('pageerror',e=>errors.push(e.message));page.on('dialog',dialog=>dialog.accept());page.on('request',request=>{if(request.url().includes('/reputation'))reputationRequests.push({method:request.method(),url:request.url()});if(request.url().includes('/place-search'))placeSearches.push(request.url());});
  await page.goto(base);await page.locator('#btnNewPlan').click();await page.locator('#newPlanName').fill('新增模块浏览器验收');await page.locator('#newPlanDest').fill('杭州');await page.locator('#newPlanOk').click();
  await page.locator('#btnAddCard').click();await page.locator('#newCardTitle').pressSequentially('太子湾',{delay:60});
  await page.locator('#newCardSearchResults .new-card-result').waitFor();
  if(placeSearches.length!==1)throw new Error('Place autocomplete should debounce to one search: '+placeSearches.length);
  if(await page.locator('#newCardSearchResults .new-card-result').count()!==1)throw new Error('Expected one matching place');
  await page.locator('#newCardSearchResults .new-card-result').click();await page.locator('#newCardSelected').waitFor({state:'visible'});
  if(!(await page.locator('#newCardSelected').textContent()).includes('太子湾公园'))throw new Error('Selected place was not shown');
  if(await page.locator('#newCardUrl').inputValue())throw new Error('Automatic place selection should not require a pasted URL');
  await page.locator('#newCardOk').click();await page.locator('.fnode').first().waitFor();
  const autoPlans=await (await fetch(base+'/api/plans')).json(),autoPlan=autoPlans.find(item=>item.name==='新增模块浏览器验收');
  const autoCards=await (await fetch(`${base}/api/plans/${autoPlan.plan_id}/cards`)).json(),autoCard=autoCards.find(item=>item.title==='太子湾公园');
  if(!autoCard||!autoCard.source_urls.length||autoCard.lat==null||autoCard.lng==null||autoCard.stay_minutes!==80)throw new Error('Verified place fields were not persisted: '+JSON.stringify(autoCard));

  await page.locator('#tabPhoto').click();await page.locator('.photo-panel').waitFor();
  await page.getByRole('button',{name:'＋ 添加机位',exact:true}).click();
  const fields=page.locator('.photo-field input');
  await fields.nth(0).fill('测试公园｜水边机位');await fields.nth(1).fill('1');await fields.nth(2).fill('清晨');await fields.nth(3).fill('湖边栏杆');await page.locator('.photo-field textarea').nth(0).fill('水面占三分之二');await page.locator('.photo-field textarea').nth(1).fill('开 HDR');
  await page.getByRole('button',{name:'添加',exact:true}).click();await page.locator('.photo-card').first().waitFor();
  await page.locator('.photo-check').click();await page.getByText('已打卡',{exact:true}).first().waitFor();
  await page.getByRole('button',{name:'编辑',exact:true}).click();await page.locator('.photo-field input').nth(0).fill('测试公园｜水边日落机位');await page.getByRole('button',{name:'保存',exact:true}).click();await page.getByText('测试公园｜水边日落机位',{exact:true}).waitFor();
  await page.getByRole('button',{name:'⚡ 自动找真实机位',exact:true}).click();await page.waitForFunction(()=>document.querySelectorAll('.photo-card').length===2);
  const sourceLabels=await page.locator('.photo-source').allTextContents();if(!sourceLabels.some(text=>text.includes('小红书'))||!sourceLabels.some(text=>text.includes('抖音')))throw new Error('Platform sources missing: '+sourceLabels);

  await page.locator('#tabInspiration').click();await page.getByRole('button',{name:'📎 抖音/小红书链接',exact:true}).click();
  const share='48 【测试公园拍照 - 小红书】 http://xhslink.com/a/abc123 长按复制此条消息，打开【小红书】查看笔记！\n8.53 复制打开抖音，看看【小张】的图文作品#测试公园 https://v.douyin.com/iRNBho6u/ 复制此链接，打开抖音搜索，直接观看视频！';
  await page.locator('.insp-dialog textarea').fill(share);await page.getByRole('button',{name:'识别链接',exact:true}).click();
  await page.waitForFunction(()=>document.querySelectorAll('.insp-share-list li').length===2);
  if(await page.locator('.insp-share-list').first().locator('li').count()!==2)throw new Error('Share parse did not return two links: '+await page.locator('.insp-dialog').textContent());
  await page.getByRole('button',{name:'导入为素材',exact:true}).click();await page.locator('.insp-dialog').waitFor({state:'detached'});
  const plans=await (await fetch(base+'/api/plans')).json(),plan=plans.find(item=>item.name==='新增模块浏览器验收');
  if((await sources(plan.plan_id)).length!==2)throw new Error('Share sources were not persisted');
  await page.getByRole('button',{name:'📎 抖音/小红书链接',exact:true}).click();await page.getByLabel('搜索关键词').fill('测试公园');await page.getByRole('button',{name:'搜索',exact:true}).click();
  await page.waitForFunction(()=>document.querySelectorAll('.insp-share-hit').length===2);
  await page.getByRole('button',{name:'导入选中的链接',exact:true}).click();await page.locator('.insp-dialog').waitFor({state:'detached'});
  if((await sources(plan.plan_id)).length!==4)throw new Error('Search sources were not persisted');

  await page.locator('#sidebar details.grow > summary').click();await page.locator('#cardLib .lib-act.rep').first().waitFor({state:'visible'});
  await page.locator('#cardLib .lib-act.rep').first().click();await page.locator('.rep-run').click();await page.waitForFunction(()=>document.querySelectorAll('.rep-starline').length===2);
  const repText=await page.locator('.rep-block').textContent();if(!repText.includes('综合评分')||!repText.includes('可信度')||!repText.includes('证据量')||!repText.includes('依据')||repText.includes('是怎么算的'))throw new Error('Reputation panel incomplete: '+repText);
  if(await page.locator('.rep-star').count()!==10)throw new Error('Expected two five-star rows');
  await page.locator('.rep-sources summary').click();if(await page.locator('.rep-sources li').count()<2)throw new Error('Reputation sources missing');
  await page.locator('.rep-cred summary').click();await assertReputationContained(page,'.reputation-dialog','.reputation-dialog .rep-host');
  await page.getByRole('button',{name:'关闭',exact:true}).click();
  const beforeHover=reputationRequests.length,animal=page.locator('.fnode .animal-figure').first();
  await page.locator('#btnZoomFit').click();await page.waitForTimeout(400);
  const animalBox=await animal.boundingBox();await page.mouse.move(animalBox.x+animalBox.width/2,animalBox.y+animalBox.height/2);
  const reputationTrigger=page.locator('.animal-tooltip-portal [data-reputation-trigger="true"]');
  await reputationTrigger.waitFor({state:'visible'});
  await reputationTrigger.hover();await page.locator('.rep-hover-panel .rep-starline').first().waitFor({state:'visible'});
  const hoverCalls=reputationRequests.slice(beforeHover);
  if(hoverCalls.filter(call=>call.method==='GET').length!==1||hoverCalls.some(call=>call.method==='POST'))throw new Error('Hover should issue exactly one cache GET and no search POST: '+JSON.stringify(hoverCalls));
  const hoverText=await page.locator('.rep-hover-panel .rep-block').textContent();if(!hoverText.includes('评价主题（聚类）')||!hoverText.includes('好评关键词'))throw new Error('Hover reputation content incomplete: '+hoverText);
  await page.locator('.rep-hover-panel .rep-cred summary').click();await page.locator('.rep-hover-panel .rep-sources summary').click();
  await assertReputationContained(page,'.rep-hover-panel','.rep-hover-panel .rep-hover-body');
  const layers=await page.evaluate(()=>({panel:Number(getComputedStyle(document.querySelector('.rep-hover-panel')).zIndex),tooltip:Number(getComputedStyle(document.querySelector('.animal-tooltip-portal')).zIndex)}));if(layers.panel<=layers.tooltip)throw new Error('Reputation hover is below card details: '+JSON.stringify(layers));
  await page.locator('.rep-hover-panel').hover();await page.waitForTimeout(350);
  if(!await page.locator('.rep-hover-panel').isVisible()||!await page.locator('.animal-tooltip-portal').isVisible())throw new Error('Card details closed while entering reputation panel');
  await reputationTrigger.hover();await page.waitForTimeout(100);if(reputationRequests.length!==beforeHover+1)throw new Error('Repeated hover duplicated reputation requests');
  await page.locator('.rep-hover-panel').hover();await page.screenshot({path:path.join(out,'reputation-hover.png')});
  await page.locator('.rep-hover-close').click();await page.locator('.rep-hover-panel').waitFor({state:'detached'});
  await page.screenshot({path:path.join(out,'features-desktop.png')});
  await page.setViewportSize({width:390,height:844});await page.locator('#tabbar [data-tab="chat"]').click();await page.locator('#tabPhoto').click();await page.locator('.photo-panel').waitFor();await page.screenshot({path:path.join(out,'features-mobile.png')});
  if(errors.length)throw new Error(errors.join('\n'));
  const result={passed:true,fixtureOnly:true,placeSearchRequests:placeSearches.length,verifiedPlaceCard:true,manualUrlRequired:false,photoSpots:2,shareSources:4,reputationStars:10,reputationHover:true,reputationContained:true,summaryTextContained:true,summaryLeftInset:12,hoverCacheGets:1,hoverSearchPosts:0,jsErrors:errors};fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{if(browser)await browser.close();server.kill();fs.writeFileSync(path.join(out,'server.log'),logs);}
})().catch(error=>{console.error(error);process.exitCode=1;});
