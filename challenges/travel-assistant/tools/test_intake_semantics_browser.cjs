const {chromium}=require(process.env.PLAYWRIGHT_PACKAGE || 'playwright');
const {spawn}=require('child_process');const fs=require('fs');const path=require('path');
const root=path.resolve(__dirname,'..'),out=process.env.PLANNING_TEST_OUTPUT||path.join(root,'work','intake-semantics-ui');fs.mkdirSync(out,{recursive:true});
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
  const name='DeepSeek语义录入验收';await page.locator('#newPlanName').fill(name);await page.locator('#newPlanDest').fill('海南');await page.locator('#newPlanOk').click();
  await page.locator('#tabChat').click();await page.locator('#inputBox').waitFor({state:'visible'});
  await send(page,'去海南玩，2天，第一天只晚上住宿，第二天晚饭后返程。预算1.5万',1);
  let text=await latestText(page);if(!text.includes('总预算：约 ¥15000'))throw new Error('Initial budget missing: '+text);
  await send(page,'两人出行，每餐50~300元每人。住宿要大牌连锁，靠谱的，或者是4星、五星级酒店。每晚预算300~2000。',2);
  text=await latestText(page);
  if(!text.includes('总预算：约 ¥15000')||text.includes('人均预算：约 ¥300'))throw new Error('Nightly budget polluted total: '+text);
  if(!text.includes('每晚 ¥300～2000')||!text.includes('每人每餐 ¥50～300'))throw new Error('Ranges missing: '+text);
  const questions=(text.match(/^\d+\./gm)||[]).length;if(questions>3)throw new Error('Too many questions: '+questions);
  await send(page,'我啥时候和你说人均预算三百块了？游玩更多游乐，更少看风景。还有你这些要确认的事情一次性和我问完，不要挤牙膏',3);
  text=await latestText(page);if(!text.includes('游乐体验约 70%')||!text.includes('定性表达估算'))throw new Error('Qualitative preference missing: '+text);
  await send(page,'谁和你说人均300了，我不是一开始就和你说总预算600吗？这个人均预算和总预算，你应该只要知道其中一项就行了，你为啥两个要分这么清呢？',4);
  text=await latestText(page);
  if(!text.includes('预算记录存在冲突')||!text.includes('15000')||!text.includes('600'))throw new Error('Budget conflict missing: '+text);
  if(!(await page.locator('.intake-confirm').isDisabled()))throw new Error('Conflict did not disable generation');
  let current=await state(name);if(current.cards.length!==0)throw new Error('Conflict generated cards');
  await send(page,'把总预算明确更正为1.5万',5);
  if(await page.locator('.intake-confirm').isDisabled())throw new Error('Resolved budget did not enable generation');
  await page.locator('.intake-confirm').click();await waitStream(page,6);
  await page.waitForFunction(()=>document.querySelectorAll('.fnode').length>0,{},{timeout:60000});
  current=await state(name);
  if(current.plan.budget_amount!==15000||current.plan.party_size!==2||current.plan.day_windows.length!==2)throw new Error('Resolved core fields incorrect');
  const quality=current.plan.quality_preferences;
  if(quality.hotel_per_night_min!==300||quality.hotel_per_night_max!==2000||quality.activity_ratio!==0.7||quality.activity_ratio_source!=='qualitative')throw new Error('Preferences lost after resolution: '+JSON.stringify(quality));
  if(current.cards.length!==5)throw new Error('Unexpected generated card count: '+current.cards.length);
  await page.screenshot({path:path.join(out,'intake-semantics.png')});
  if(errors.length)throw new Error(errors.join('\n'));
  const result={passed:true,fixtureOnly:true,semanticOnly:true,nightlySeparated:true,qualitativeAccepted:true,conflictBlocked:true,resolutionWithoutRefill:true,cards:current.cards.length,jsErrors:errors};
  fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{if(browser)await browser.close();server.kill();fs.writeFileSync(path.join(out,'server.log'),logs);}
})().catch(error=>{console.error(error);process.exitCode=1;});
