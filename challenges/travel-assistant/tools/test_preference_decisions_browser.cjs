const {chromium}=require(process.env.PLAYWRIGHT_PACKAGE || 'playwright');
const {spawn}=require('child_process');const fs=require('fs');const path=require('path');
const root=path.resolve(__dirname,'..'),out=process.env.PLANNING_TEST_OUTPUT||path.join(root,'work','preference-decisions-ui');fs.mkdirSync(out,{recursive:true});
const python=path.join(root,'.venv',...(process.platform==='win32'?['Scripts','python.exe']:['bin','python']));
const server=spawn(python,[path.join(__dirname,'inspiration_browser_server.py')],{cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
let logs='';server.stderr.on('data',d=>logs+=d);server.stdout.on('data',d=>logs+=d);
const base='http://127.0.0.1:5058';
async function waitStream(page,count){await page.waitForFunction(expected=>document.querySelectorAll('#messages .msg.assistant').length>=expected&&!document.getElementById('btnSend').disabled&&!document.querySelector('#messages .caret'),count,{timeout:60000});}
async function send(page,text,count){await page.locator('#inputBox').fill(text);await page.locator('#btnSend').click();await waitStream(page,count);}
async function latestText(page){return page.locator('#messages .msg.assistant').last().textContent();}
async function state(name){const plans=await (await fetch(base+'/api/plans')).json();const plan=plans.find(item=>item.name===name);const cards=await (await fetch(`${base}/api/plans/${plan.plan_id}/cards`)).json();return {plan,cards};}
(async()=>{let browser;
try{
  let ready=false;for(let i=0;i<80;i++){try{if((await fetch(base+'/api/status')).ok){ready=true;break;}}catch{}await new Promise(r=>setTimeout(r,250));}
  if(!ready)throw new Error('Server not ready: '+logs);
  browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL||undefined});
  const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];page.on('pageerror',error=>errors.push(error.message));
  await page.goto(base);await page.locator('#btnNewPlan').click();
  const name='DeepSeek偏好决策验收';await page.locator('#newPlanName').fill(name);await page.locator('#newPlanDest').fill('海南');await page.locator('#newPlanOk').click();
  await page.locator('#tabChat').click();await page.locator('#inputBox').waitFor({state:'visible'});
  await send(page,'去海南玩，2天，第一天只晚上住宿，第2天晚饭后返程。预算1万',1);
  await send(page,'情侣2人。每人每餐50~300元，想吃的类型你应该列出类型让我选而不是让我自己想。住宿每天300~2000预算，要连锁大牌、或四星级、五星级酒店',2);
  let text=await latestText(page);if(!text.includes('餐饮类型想选哪些'))throw new Error('Food choices were not presented: '+text);
  await send(page,'玩法按照你说的',3);
  text=await latestText(page);
  if(!text.includes('助手建议')||!text.includes('餐饮类型想选哪些'))throw new Error('Field delegation was not kept scoped: '+text);
  if(!(await page.locator('.intake-confirm').isDisabled()))throw new Error('Pending food choice did not disable generation');
  let current=await state(name);if(current.cards.length!==0)throw new Error('Delegated play choice generated cards before food selection');
  await send(page,'餐饮选海鲜和本地特色',4);
  if(await page.locator('.intake-confirm').isDisabled())throw new Error('Resolved food choice did not enable confirmation');
  await page.locator('.intake-confirm').click();await waitStream(page,5);
  await page.waitForFunction(()=>document.querySelectorAll('.fnode').length===5,{},{timeout:60000});
  current=await state(name);
  if(current.cards.length!==5)throw new Error('Unexpected generated card count: '+current.cards.length);
  const hotel=current.cards.find(card=>card.type==='hotel');
  if(!hotel||!hotel.facts.some(fact=>fact.k==='品牌线索'||fact.k==='星级线索'))throw new Error('Generated hotel has no verifiable brand/star clue: '+JSON.stringify(hotel));
  if(!current.cards.some(card=>card.type==='attraction'&&/水上|游乐|乐园|体验/.test(card.title)))throw new Error('No entertainment attraction was generated');
  if(current.plan.quality_preferences.activity_ratio_source!=='assistant_default')throw new Error('Assistant default source was lost');
  if((current.plan.quality_preferences.food_preferences||[]).length<2)throw new Error('Selected food preferences were lost');
  await send(page,'你这酒店靠谱吗？而且我喜欢玩的，你居然给我推荐博物馆和公园',6);
  const after=await state(name);
  if(after.cards.length!==5)throw new Error('Read-only complaint changed the canvas');
  if((after.plan.quality_preferences.interests||[]).includes('历史文化'))throw new Error('Complaint was learned as positive history interest');
  await page.screenshot({path:path.join(out,'preference-decisions.png')});
  if(errors.length)throw new Error(errors.join('\n'));
  const result={passed:true,fixtureOnly:true,pendingChoiceBlocked:true,fieldDefaultScoped:true,verifiedHotel:true,entertainmentIncluded:true,negativeComplaintSafe:true,cards:after.cards.length,jsErrors:errors};
  fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{if(browser)await browser.close();server.kill();fs.writeFileSync(path.join(out,'server.log'),logs);}
})().catch(error=>{console.error(error);process.exitCode=1;});
