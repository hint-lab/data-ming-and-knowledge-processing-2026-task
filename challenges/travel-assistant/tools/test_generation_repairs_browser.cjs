const {chromium}=require(process.env.PLAYWRIGHT_PACKAGE || 'playwright');
const {spawn}=require('child_process');const fs=require('fs');const path=require('path');
const root=path.resolve(__dirname,'..'),out=process.env.PLANNING_TEST_OUTPUT||path.join(root,'work','generation-repairs-ui');fs.mkdirSync(out,{recursive:true});
const python=path.join(root,'.venv',...(process.platform==='win32'?['Scripts','python.exe']:['bin','python']));
const server=spawn(python,[path.join(__dirname,'inspiration_browser_server.py')],{cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
let logs='';server.stderr.on('data',d=>logs+=d);server.stdout.on('data',d=>logs+=d);
const base='http://127.0.0.1:5058';
const REQUEST='去海南玩，3天，第一天只晚上住宿，第3天晚饭后返程。预算1.5万';
const CONTINUE='质量不过关你不是应该在后台继续努力改进，最后给一份过关的吗？你咋就把半成品贴出来了呢。';
async function waitStream(page,count){await page.waitForFunction(expected=>document.querySelectorAll('#messages .msg.assistant').length>=expected&&!document.getElementById('btnSend').disabled&&!document.querySelector('#messages .caret'),count,{timeout:60000});}
async function send(page,text,count){await page.locator('#inputBox').fill(text);await page.locator('#btnSend').click();await waitStream(page,count);}
async function latestText(page){return page.locator('#messages .msg.assistant').last().textContent();}
async function createPlan(page,name){await page.locator('#btnNewPlan').click();await page.locator('#newPlanName').fill(name);await page.locator('#newPlanDest').fill('海南');await page.locator('#newPlanOk').click();await page.locator('#tabChat').click();await page.locator('#inputBox').waitFor({state:'visible'});}
async function setMode(mode){const response=await fetch(base+'/api/test-generation-mode',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode})});if(!response.ok)throw new Error('Could not set fixture mode');}
async function state(name){const plans=await (await fetch(base+'/api/plans')).json();const plan=plans.find(item=>item.name===name);const [cards,canvas,routes]=await Promise.all([fetch(`${base}/api/plans/${plan.plan_id}/cards`).then(r=>r.json()),fetch(`${base}/api/plans/${plan.plan_id}/canvas`).then(r=>r.json()),fetch(`${base}/api/plans/${plan.plan_id}/routes`).then(r=>r.json())]);return {plan,cards,canvas,routes};}
(async()=>{let browser;
try{
  let ready=false;for(let i=0;i<80;i++){try{if((await fetch(base+'/api/status')).ok){ready=true;break;}}catch{}await new Promise(r=>setTimeout(r,250));}
  if(!ready)throw new Error('Server not ready: '+logs);
  browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL||undefined});
  const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];page.on('pageerror',error=>errors.push(error.message));
  await page.goto(base);
  const successName='海南自动修复验收';await createPlan(page,successName);await setMode('nearby');
  await send(page,REQUEST,1);await page.locator('.intake-confirm').click();await waitStream(page,2);
  await page.waitForFunction(()=>document.querySelectorAll('.fnode').length===9,{},{timeout:60000});
  let current=await state(successName),text=await latestText(page);
  if(current.cards.length!==9||current.canvas.nodes.length!==9)throw new Error('Repair did not create complete itinerary: '+JSON.stringify(current));
  if(current.cards.some(card=>card.city!=='海口'||card.title.includes('三亚')))throw new Error('Cross-city candidate leaked into itinerary');
  if(current.cards.filter(card=>card.day===1).some(card=>card.type!=='hotel'))throw new Error('First day is not lodging only');
  if(!current.cards.some(card=>card.day===3&&card.type==='meal'&&card.slot_index===3))throw new Error('Final dinner is missing');
  if(text.includes('候选池')||text.includes('模型提供')||text.includes('没有展示半成品'))throw new Error('Internal or failed attempt leaked into success: '+text);
  if(await page.locator('.itinerary-preview').count())throw new Error('Initial successful generation showed an unnecessary preview');

  const failureName='海南最终失败验收';await createPlan(page,failureName);await setMode('unresolved');
  await send(page,REQUEST,1);await page.locator('.intake-confirm').click();await waitStream(page,2);
  text=await latestText(page);
  if(!text.includes('没有展示半成品'))throw new Error('Final failure was not explained: '+text);
  if(await page.locator('.itinerary-preview').count()||await page.locator('.cards-strip').count())throw new Error('Failed cards were rendered');
  current=await state(failureName);if(current.cards.length||current.canvas.nodes.length)throw new Error('Failed itinerary was persisted');
  await send(page,CONTINUE,3);text=await latestText(page);
  if(!text.includes('后台已完成')||text.includes('几位')||text.includes('天数按')||text.includes('3 天，对吧'))throw new Error('Continuation did not reuse original requirements: '+text);
  if(await page.locator('.itinerary-preview').count()||await page.locator('.cards-strip').count())throw new Error('Continuation rendered failed cards');
  current=await state(failureName);if(current.cards.length||current.canvas.nodes.length)throw new Error('Continuation persisted failed itinerary');
  await page.screenshot({path:path.join(out,'generation-repairs.png')});
  if(errors.length)throw new Error(errors.join('\n'));
  const result={passed:true,fixtureOnly:true,baseCityTopUp:true,nearbyRepair:true,successCards:9,crossCityCards:0,failedPreviewCards:0,continueUsesOriginalRequirements:true,jsErrors:errors};
  fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{if(browser)await browser.close();server.kill();fs.writeFileSync(path.join(out,'server.log'),logs);}
})().catch(error=>{console.error(error);process.exitCode=1;});
