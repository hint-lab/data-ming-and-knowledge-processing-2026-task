const {chromium}=require(process.env.PLAYWRIGHT_PACKAGE || 'playwright');
const {spawn}=require('child_process');const fs=require('fs');const path=require('path');
const root=path.resolve(__dirname,'..'),out=process.env.PLANNING_TEST_OUTPUT||path.join(root,'work','planning-ui');fs.mkdirSync(out,{recursive:true});
const python=path.join(root,'.venv',...(process.platform==='win32'?['Scripts','python.exe']:['bin','python']));
const server=spawn(python,[path.join(__dirname,'inspiration_browser_server.py')],{cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
let logs='';server.stderr.on('data',d=>logs+=d);server.stdout.on('data',d=>logs+=d);
const base='http://127.0.0.1:5058';
async function planState(name){
  const plans=await (await fetch(base+'/api/plans')).json();const plan=plans.find(item=>item.name===name);
  if(!plan)throw new Error('Plan not found: '+name);
  const cards=await (await fetch(`${base}/api/plans/${plan.plan_id}/cards`)).json();
  const conversations=await (await fetch(`${base}/api/plans/${plan.plan_id}/conversations`)).json();
  return {plan,cards,conversations};
}
async function waitStream(page,count){
  await page.waitForFunction(expected=>{
    const assistants=document.querySelectorAll('#messages .msg.assistant');
    return assistants.length>=expected&&!document.getElementById('btnSend').disabled&&!document.querySelector('#messages .caret');
  },count,{timeout:60000});
}
(async()=>{let browser;
try{
  let ready=false;
  for(let i=0;i<80;i++){try{if((await fetch(base+'/api/status')).ok){ready=true;break;}}catch{}await new Promise(r=>setTimeout(r,250));}
  if(!ready)throw new Error('Server not ready: '+logs);
  browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL||undefined});
  const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];page.on('pageerror',error=>errors.push(error.message));
  await page.goto(base);await page.locator('#btnNewPlan').click();
  const name='海南需求确认验收';
  await page.locator('#newPlanName').fill(name);await page.locator('#newPlanDest').fill('海南');await page.locator('#newPlanOk').click();
  await page.locator('#tabChat').click();await page.locator('#inputBox').waitFor({state:'visible'});
  if(await page.locator('#matesSelect').inputValue()!=='')throw new Error('New plan inferred a travel relationship');
  const request='去海南玩，4天，第一天只住宿，第四天午饭后返程。预算1.5万';
  await page.locator('#inputBox').fill(request);await page.locator('#btnSend').click();await waitStream(page,1);
  const intake=await page.locator('#messages .msg.assistant').last().textContent();
  if(!intake.includes('我先和你确认需求')||!intake.includes('人数：未知')||!intake.includes('第1天只住宿')||!intake.includes('第4天午饭后返程'))throw new Error('Invalid intake reply: '+intake);
  if(await page.locator('.fnode').count()!==0)throw new Error('Unconfirmed intake created canvas cards');
  let state=await planState(name);
  if(state.cards.length!==0)throw new Error('Unconfirmed intake persisted cards');
  if(state.plan.party_size!==null||state.plan.travel_mates!==null)throw new Error('Unknown party was replaced by defaults');
  await page.screenshot({path:path.join(out,'hainan-intake.png')});

  await page.locator('#inputBox').fill('确认需求');await page.locator('#btnSend').click();await waitStream(page,2);
  await page.waitForFunction(()=>document.querySelectorAll('.fnode').length>0,{},{timeout:60000});
  const generated=await page.locator('#messages .msg.assistant').last().textContent();
  if(!generated.includes('人数未知')||!generated.includes('首尾日要求已按实际卡片逐项执行'))throw new Error('Generated summary is not deterministic: '+generated);
  state=await planState(name);
  const ordered=state.cards.slice().sort((a,b)=>(a.day-b.day)||(a.slot_index-b.slot_index));
  const first=ordered.filter(card=>card.day===1),last=ordered.filter(card=>card.day===4);
  if(first.length!==1||first[0].type!=='hotel')throw new Error('First day is not lodging only: '+JSON.stringify(first));
  if(last.length!==2||last[0].type!=='attraction'||last[1].type!=='meal')throw new Error('Last day does not end after lunch: '+JSON.stringify(last));
  if(state.cards.some(card=>card.type==='hotel'&&/大堂|前台|接待中心|礼宾部/.test(card.title)))throw new Error('Lodging facility was selected');
  if(state.plan.party_size!==null||state.plan.travel_mates!==null)throw new Error('Generation invented party details');
  if(!state.plan.day_windows[0].lodging_only||!state.plan.day_windows[3].end_after_lunch)throw new Error('Day constraints were not persisted');
  if(await page.locator('.fnode').count()!==state.cards.length)throw new Error('Canvas and API card counts differ');

  await page.locator('.travel-settings>summary').click();await page.locator('#btnWindows').click();
  await page.locator('#windowsList .ws').first().fill('08:30');
  const saved=page.waitForResponse(response=>response.url().endsWith(`/api/plans/${state.plan.plan_id}`)&&response.request().method()==='PATCH');
  await page.locator('#windowsSave').click();
  if(!(await saved).ok())throw new Error('Window save failed');
  state=await planState(name);
  if(state.plan.day_windows[0].start!=='08:30'||!state.plan.day_windows[0].lodging_only||!state.plan.day_windows[3].end_after_lunch)throw new Error('Manual window edit dropped constraints: '+JSON.stringify(state.plan.day_windows));
  await page.screenshot({path:path.join(out,'hainan-confirmed.png')});
  if(errors.length)throw new Error(errors.join('\n'));
  const result={passed:true,fixtureOnly:true,unconfirmedCards:0,confirmedCards:state.cards.length,firstDay:first.map(card=>card.type),lastDay:last.map(card=>card.type),partySize:state.plan.party_size,travelMates:state.plan.travel_mates,windowConstraintsPreserved:true,jsErrors:errors};
  fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{if(browser)await browser.close();server.kill();fs.writeFileSync(path.join(out,'server.log'),logs);}
})().catch(error=>{console.error(error);process.exitCode=1;});
