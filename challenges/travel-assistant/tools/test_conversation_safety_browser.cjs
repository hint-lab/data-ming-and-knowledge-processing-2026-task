const {chromium}=require(process.env.PLAYWRIGHT_PACKAGE || 'playwright');
const {spawn}=require('child_process');const fs=require('fs');const path=require('path');
const root=path.resolve(__dirname,'..'),out=process.env.PLANNING_TEST_OUTPUT||path.join(root,'work','conversation-safety-ui');fs.mkdirSync(out,{recursive:true});
const python=path.join(root,'.venv',...(process.platform==='win32'?['Scripts','python.exe']:['bin','python']));
const server=spawn(python,[path.join(__dirname,'inspiration_browser_server.py')],{cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
let logs='';server.stderr.on('data',d=>logs+=d);server.stdout.on('data',d=>logs+=d);
const base='http://127.0.0.1:5058';
async function planState(name){
  const plans=await (await fetch(base+'/api/plans')).json();const plan=plans.find(item=>item.name===name);
  if(!plan)throw new Error('Plan not found: '+name);
  const [cards,canvas]=await Promise.all([
    (await fetch(`${base}/api/plans/${plan.plan_id}/cards`)).json(),
    (await fetch(`${base}/api/plans/${plan.plan_id}/canvas`)).json(),
  ]);
  return {plan,cards,canvas};
}
async function waitStream(page,count){
  await page.waitForFunction(expected=>{
    const assistants=document.querySelectorAll('#messages .msg.assistant');
    return assistants.length>=expected&&!document.getElementById('btnSend').disabled&&!document.querySelector('#messages .caret');
  },count,{timeout:60000});
}
async function send(page,text,count){
  await page.locator('#inputBox').fill(text);await page.locator('#btnSend').click();await waitStream(page,count);
}
(async()=>{let browser;
try{
  let ready=false;
  for(let i=0;i<80;i++){try{if((await fetch(base+'/api/status')).ok){ready=true;break;}}catch{}await new Promise(r=>setTimeout(r,250));}
  if(!ready)throw new Error('Server not ready: '+logs);
  browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL||undefined});
  const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];page.on('pageerror',error=>errors.push(error.message));
  await page.goto(base);await page.locator('#btnNewPlan').click();
  const name='海南对话安全验收';
  await page.locator('#newPlanName').fill(name);await page.locator('#newPlanDest').fill('海南');await page.locator('#newPlanOk').click();
  await page.locator('#tabChat').click();await page.locator('#inputBox').waitFor({state:'visible'});
  const first='去海南玩，2天，第一天只晚上住宿，第二天晚饭后返程。预算1.5万';
  await send(page,first,1);
  const intake=await page.locator('#messages .msg.assistant').last().textContent();
  if(!intake.includes('第1天只住宿')||!intake.includes('第2天晚饭后返程')||!intake.includes('餐饮想按什么标准'))throw new Error('Missing aliases or preference intake: '+intake);
  if(await page.locator('.intake-confirm').count()!==1||await page.locator('.intake-supplement').count()!==1)throw new Error('Intake buttons missing');
  if(await page.locator('.fnode').count()!==0)throw new Error('Unconfirmed intake created cards');
  await page.locator('.intake-supplement').click();
  if(!(await page.locator('#inputBox').evaluate(el=>el===document.activeElement)))throw new Error('Supplement did not focus input');
  await send(page,'两人',2);
  const preferenceIntake=await page.locator('#messages .msg.assistant').last().textContent();
  if(!preferenceIntake.includes('住宿更看重什么')||!preferenceIntake.includes('玩法更偏游乐体验'))throw new Error('Preference questions missing: '+preferenceIntake);
  await page.locator('.intake-confirm').click();await waitStream(page,3);
  await page.waitForFunction(()=>document.querySelectorAll('.fnode').length>0,{},{timeout:60000});
  let state=await planState(name);
  if(state.plan.party_size!==2||state.plan.budget_amount!==15000||state.plan.day_windows.length!==2)throw new Error('Core fields drifted after confirmation');
  if(!state.plan.day_windows[0].lodging_only||!state.plan.day_windows[1].end_after_dinner)throw new Error('Day aliases not persisted');
  const originalFirst=state.cards.filter(card=>card.day===1),originalSecond=state.cards.filter(card=>card.day===2);
  if(originalFirst.length!==1||originalFirst[0].type!=='hotel')throw new Error('First day is not lodging only');
  if(originalSecond.length!==4||originalSecond.filter(card=>card.type==='meal').length!==2)throw new Error('Second day does not end after dinner');
  const originalTitles=state.canvas.nodes.map(node=>{const card=state.cards.find(item=>item.card_id===node.card_id);return card&&card.title;}).sort();
  const originalCount=state.canvas.nodes.length;

  const preferences='你应该第一次出预览之前就把所有问清楚呀。1 人均每餐50~300吧，想吃本地菜。2 晚上住连锁酒店，大牌的，四星级或者五星级，住的地方根据行程顺路就行。玩更喜欢游乐体验，占7成吧';
  await send(page,preferences,4);
  state=await planState(name);
  if(state.plan.party_size!==2||state.plan.budget_amount!==15000||state.plan.day_windows.length!==2)throw new Error('Preference message drifted core fields');
  const quality=state.plan.quality_preferences;
  if(quality.meal_per_person_min!==50||quality.meal_per_person_max!==300||quality.hotel_star_min!==4||quality.hotel_star_max!==5||quality.activity_ratio!==0.7)throw new Error('Structured preferences missing: '+JSON.stringify(quality));
  if(state.canvas.nodes.length!==originalCount)throw new Error('Preference update changed canvas');

  await send(page,'你这价格差太多了，你应该问清楚我想吃得咋样，住得咋样，喜欢玩儿景点还是看风景之类的。而且我说第一天只住宿，你还给我找了玩的',5);
  state=await planState(name);
  if(state.canvas.nodes.length!==originalCount||state.plan.day_windows.length!==2)throw new Error('Complaint rebuilt itinerary');
  if(await page.locator('.itinerary-preview').count()!==0)throw new Error('Complaint produced a write preview');

  await send(page,'重新规划海南2天',6);
  await page.locator('.itinerary-preview .confirm-itinerary').last().waitFor({state:'visible'});
  const applyResponse=page.waitForResponse(response=>response.url().includes('/itinerary-previews/')&&response.url().endsWith('/apply')&&response.request().method()==='POST');
  await page.locator('.itinerary-preview .confirm-itinerary').last().click();
  if(!(await applyResponse).ok())throw new Error('Could not apply second version');
  await page.waitForFunction(()=>document.querySelectorAll('.restore-version').length>0,{},{timeout:30000});
  state=await planState(name);const beforeRestore=state.canvas;
  const restoreResponse=page.waitForResponse(response=>response.url().includes('/itinerary-versions/')&&response.url().endsWith('/restore-preview')&&response.request().method()==='POST');
  await page.locator('.restore-version').last().click();
  if(!(await restoreResponse).ok())throw new Error('Could not create restore preview');
  await page.locator('.itinerary-preview .confirm-itinerary').last().waitFor({state:'visible'});
  let current=await planState(name);
  if(JSON.stringify(current.canvas)!==JSON.stringify(beforeRestore))throw new Error('Restore preview changed canvas before confirmation');
  const restoreApply=page.waitForResponse(response=>response.url().includes('/itinerary-previews/')&&response.url().endsWith('/apply')&&response.request().method()==='POST');
  await page.locator('.itinerary-preview .confirm-itinerary').last().click();
  if(!(await restoreApply).ok())throw new Error('Could not apply restore preview');
  await page.waitForFunction(()=>!document.getElementById('btnSend').disabled,{},{timeout:30000});
  state=await planState(name);
  const restoredTitles=state.canvas.nodes.map(node=>{const card=state.cards.find(item=>item.card_id===node.card_id);return card&&card.title;}).sort();
  if(JSON.stringify(restoredTitles)!==JSON.stringify(originalTitles))throw new Error('Restored titles differ: '+JSON.stringify({originalTitles,restoredTitles}));
  if(state.plan.day_windows.length!==2||state.plan.party_size!==2||state.plan.budget_amount!==15000)throw new Error('Restore changed confirmed fields');
  await page.screenshot({path:path.join(out,'conversation-safety.png')});
  if(errors.length)throw new Error(errors.join('\n'));
  const result={passed:true,fixtureOnly:true,intakeButtons:true,dayAliases:true,preferenceFieldsStable:true,complaintReadOnly:true,restorePreviewConfirmed:true,restoredCards:restoredTitles.length,jsErrors:errors};
  fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{if(browser)await browser.close();server.kill();fs.writeFileSync(path.join(out,'server.log'),logs);}
})().catch(error=>{console.error(error);process.exitCode=1;});
