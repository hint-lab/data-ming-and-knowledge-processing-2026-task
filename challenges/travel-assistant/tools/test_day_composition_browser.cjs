/* Isolated acceptance for the real three-unordered-cards conversation. */
const {chromium}=require(process.env.PLAYWRIGHT_PACKAGE||'playwright');
const {spawn}=require('child_process');const fs=require('fs'),path=require('path');
const root=path.resolve(__dirname,'..'),out=process.env.COMPOSE_TEST_OUTPUT||path.join(root,'work','day-composition-ui');fs.mkdirSync(out,{recursive:true});
const python=path.join(root,'.venv',...(process.platform==='win32'?['Scripts','python.exe']:['bin','python']));
const server=spawn(python,[path.join(__dirname,'inspiration_browser_server.py')],{cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
let logs='';server.stderr.on('data',d=>logs+=d);server.stdout.on('data',d=>logs+=d);
const base='http://127.0.0.1:5058';
const request='杭州一日游，早上去从杭州站出，玩一个景点，吃完中饭玩两个景点，再吃晚饭，然后返程回到杭州站。你帮我顺路找两家靠谱的餐厅，再按照顺路把这三个景点和两个餐厅串起来';
async function json(url,options={}){const response=await fetch(url,{headers:{'Content-Type':'application/json'},...options,body:options.body?JSON.stringify(options.body):undefined});if(!response.ok)throw new Error(`${response.status}: ${await response.text()}`);return response.json();}
async function waitStream(page,count){await page.waitForFunction(expected=>document.querySelectorAll('#messages .msg.assistant').length>=expected&&!document.getElementById('btnSend').disabled&&!document.querySelector('#messages .caret'),count,{timeout:90000});}
async function send(page,text,count){await page.locator('#inputBox').fill(text);await page.locator('#btnSend').click();await waitStream(page,count);}
(async()=>{let browser;
try{
  let ready=false;for(let i=0;i<80;i++){try{if((await fetch(base+'/api/status')).ok){ready=true;break;}}catch{}await new Promise(r=>setTimeout(r,250));}
  if(!ready)throw new Error('Server not ready: '+logs);
  browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL||undefined});
  const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];page.on('pageerror',error=>errors.push(error.message));page.on('dialog',dialog=>dialog.accept());
  await page.goto(base);await page.locator('#btnNewPlan').click();await page.locator('#newPlanName').fill('杭州组合编排验收');await page.locator('#newPlanDest').fill('杭州');await page.locator('#newPlanOk').click();
  const plans=await json(base+'/api/plans'),plan=plans.find(item=>item.name==='杭州组合编排验收');
  const cards=[
    {title:'太子湾公园',lat:30.225470,lng:120.142177,stay:45},
    {title:'西溪国家湿地公园',lat:30.255079,lng:120.061159,stay:45},
    {title:'南宋御街',lat:30.240775,lng:120.171025,stay:45},
  ];
  const created=[];
  for(const item of cards){created.push(await json(`${base}/api/plans/${plan.plan_id}/cards`,{method:'POST',body:{type:'attraction',title:item.title,city:'杭州市',lat:item.lat,lng:item.lng,stay_minutes:item.stay,source_urls:[`https://example.test/${encodeURIComponent(item.title)}`]}}));}
  await json(`${base}/api/plans/${plan.plan_id}/canvas`,{method:'PUT',body:{source:'canvas',nodes:created.map((card,index)=>({node_id:`compose-node-${index}`,card_id:card.card_id,x:index*300,y:100})),edges:[]}});
  await page.locator('#tabChat').click();await send(page,request,1);
  await page.locator('.itinerary-preview').waitFor({timeout:90000});
  if(await page.locator('.itinerary-preview .tcard').count()!==5)throw new Error('Preview should show only three attractions and two meals');
  const previewText=await page.locator('#messages').textContent();if(!previewText.includes('杭州站')||!previewText.includes('6 段路线'))throw new Error('Anchor or six route legs missing from preview: '+previewText);
  let state=await json(`${base}/api/plans/${plan.plan_id}/canvas`);if(state.nodes.length!==3||state.edges.length!==0)throw new Error('Preview changed the original canvas');
  let messages=await json(`${base}/api/plans/${plan.plan_id}/conversations`),conversation=messages[0];
  let history=await json(`${base}/api/conversations/${conversation.conversation_id}/messages`);
  const previewMessage=history.find(item=>item.content&&item.content.itinerary_preview),preview=previewMessage.content.itinerary_preview;
  if(!preview.quality.can_apply)throw new Error('Preview quality blocked: '+JSON.stringify(preview.quality));
  const regular=preview.cards.filter(card=>!card.is_anchor),anchors=preview.cards.filter(card=>card.is_anchor);
  if(regular.map(card=>card.type).join(',')!=='attraction,meal,attraction,attraction,meal'||anchors.length!==1||preview.routes.length!==6)throw new Error('Invalid composed preview');
  await page.screenshot({path:path.join(out,'compose-preview.png')});
  await send(page,'确认',2);
  await page.waitForFunction(()=>document.querySelectorAll('.fnode').length===5,null,{timeout:30000});
  if(await page.locator('.itinerary-preview').count())throw new Error('Applied preview still shows an active confirmation button');
  state=await json(`${base}/api/plans/${plan.plan_id}/canvas`);const savedCards=await json(`${base}/api/plans/${plan.plan_id}/cards`);
  history=await json(`${base}/api/conversations/${conversation.conversation_id}/messages`);const applied=history.find(item=>item.message_id===previewMessage.message_id);if(!applied.content.applied)throw new Error('Preview was not marked applied');
  const routes=await Promise.all(applied.content.route_ids.map(id=>json(`${base}/api/routes/${id}`)));
  if(state.nodes.length!==5||state.edges.length!==4||savedCards.length!==6||routes.length!==6)throw new Error('Unexpected applied state: '+JSON.stringify({state,cards:savedCards.length,routes:routes.length}));
  if(state.nodes.some(node=>savedCards.find(card=>card.card_id===node.card_id&&card.is_anchor)))throw new Error('Anchor was incorrectly added to canvas');
  const map=await json(`${base}/api/plans/${plan.plan_id}/map`);if(map.points.length!==7||map.points[0].title!=='杭州站'||map.points.at(-1).title!=='杭州站')throw new Error('Map anchors missing');
  await page.screenshot({path:path.join(out,'compose-applied.png')});
  if(errors.length)throw new Error(errors.join('\n'));
  const result={passed:true,fixtureOnly:true,previewCards:5,anchors:1,previewRoutes:6,appliedNodes:5,appliedEdges:4,savedRoutes:6,mapPoints:7,confirmation:'chat',jsErrors:errors};fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{if(browser)await browser.close();server.kill();fs.writeFileSync(path.join(out,'server.log'),logs);}
})().catch(error=>{console.error(error);process.exitCode=1;});
