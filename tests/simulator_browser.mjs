// Browser acceptance against a running 8773; owns its headless browser profile.
// node tests/simulator_browser.mjs <Edge or Chrome executable> [optional screenshot.png]
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";

const browser = process.argv[2], folder = await mkdtemp(join(tmpdir(),"sts-watch-"));
const base = process.env.STS_SIMULATOR_URL || "http://127.0.0.1:8773";
const child = spawn(browser,["--headless=new","--disable-gpu","--no-first-run","--disable-extensions",
  "--remote-debugging-port=0","--user-data-dir="+folder,"--window-size=1450,1000","about:blank"],
  {stdio:"ignore",windowsHide:true});
let ws, next=0;
const pending = new Map(), errors=[];
async function waitFor(fn, timeout=120000) {
  const until=Date.now()+timeout;
  while(Date.now()<until){const value=await fn();if(value)return value;await sleep(120);}
  throw Error("Timed out waiting for "+fn.toString());
}
function send(method,params={}){
  const id=++next;
  return new Promise((resolve,reject)=>{
    pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}));
  });
}
async function evaluate(expression){
  const r=await send("Runtime.evaluate",{expression,returnByValue:true,awaitPromise:true});
  if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
try {
  const port=await waitFor(async()=>{try{return Number((await readFile(join(folder,"DevToolsActivePort"),"utf8")).split("\n")[0]);}catch{return 0;}},20000);
  const tabs=await (await fetch("http://127.0.0.1:"+port+"/json/list")).json();
  ws=new WebSocket(tabs.find(t=>t.type==="page").webSocketDebuggerUrl);
  await new Promise((yes,no)=>{ws.onopen=yes; ws.onerror=no;});
  ws.onmessage=({data})=>{const r=JSON.parse(data);if(r.method==="Runtime.exceptionThrown")errors.push(r.params.exceptionDetails.text);
    if(r.id){const p=pending.get(r.id);pending.delete(r.id);if(r.error)p.reject(Error(r.error.message));else p.resolve(r.result);}};
  await send("Page.enable");await send("Runtime.enable");
  const home=await (await fetch(base)).text();assert.match(home,/href="\/simulator"/);
  await send("Page.navigate",{url:base+"/simulator"});
  await waitFor(()=>evaluate("document.querySelector('#new') && !document.querySelector('#new').disabled"));
  await evaluate("document.querySelector('#seed').value='43';document.querySelector('#new').click()");
  await waitFor(()=>evaluate("typeof data!=='undefined' && data && !busy"));
  while(!await evaluate("data.state.decision.worlds")){
    assert.ok(await evaluate("data.tip<30"));const before=await evaluate("data.tip");
    await evaluate("document.querySelector('#step').click()");
    await waitFor(()=>evaluate("data.tip>"+before+" && !busy"));
  }
  await waitFor(()=>evaluate("document.querySelectorAll('.node.branch').length>1"));
  assert.ok(await evaluate("document.querySelector('.energy-orb') && document.querySelector('.monsters .monster') && document.querySelector('.battle-hand .game-card')"));
  const actual=await evaluate("({round:data.round,step:data.tip,worlds:data.state.decision.worlds,leaves:data.state.decision.visits,paths:paths.length})");
  for(const selector of [".node.current",".node.branch"]){
    const where=await evaluate("(()=>{const e=document.querySelector('"+selector+"');e.scrollIntoView({block:'nearest',inline:'nearest'});const r=e.getBoundingClientRect();return{x:r.x+r.width/2,y:r.y+r.height/2}})()");
    await send("Input.dispatchMouseEvent",{type:"mouseMoved",...where});
    const tt=await waitFor(()=>evaluate("!document.querySelector('#tooltip').hidden && document.querySelector('#tooltip').textContent"));
    for(const field of ["层","生命","金币","房间"])assert.ok(tt.includes(field));
  }
  await evaluate("document.querySelector('.node.branch').click()");
  assert.ok(await evaluate("branch.step===0 && document.querySelector('#location').textContent.includes('链内第 1 步')"));
  await evaluate("document.querySelector('#step').click()");
  assert.ok(await evaluate("branch.step===1"));
  await evaluate("document.querySelector('#live').click()");
  assert.ok(await evaluate("!branch && data.state.index===data.tip"));
  if(process.argv[3]){
    await send("Input.dispatchMouseEvent",{type:"mouseMoved",x:0,y:0});
    await evaluate("document.querySelector('#tooltip').hidden=true;window.scrollTo(0,0)");
    const shot=await send("Page.captureScreenshot",{format:"png",fromSurface:true});
    await writeFile(process.argv[3],Buffer.from(shot.data,"base64"));
  }
  const targeted=await evaluate("data.state.decision.actions.find(a=>a.label[0]==='play' && a.label[2]!=null && data.state.decision.actions.filter(b=>b.label[0]==='play'&&b.label[1]===a.label[1]).length>1)");
  if(targeted){
    const before=await evaluate("data.tip");
    await evaluate("document.querySelector('.battle-hand [data-slot=\""+targeted.label[1]+"\"]').click()");
    await evaluate("document.querySelector('.monster.target[data-slot=\""+targeted.label[2]+"\"]').click()");
    await waitFor(()=>evaluate("data.tip>"+before+" && !busy"));
    const taken=await evaluate("(async()=>{const r=await api({op:'view',game:data.game,index:"+before+"});return r.taken})()");
    assert.equal(taken,targeted.id);
  }
  await send("Emulation.setDeviceMetricsOverride",{width:390,height:844,deviceScaleFactor:1,mobile:true});
  assert.ok(await evaluate("document.documentElement.scrollWidth<=innerWidth+1"));
  assert.deepEqual(errors,[]);console.log(JSON.stringify(actual));
} finally {
  if(ws?.readyState===WebSocket.OPEN){ws.close();}
  child.kill();
  await sleep(450);
  const target=resolve(folder);
  assert.equal(dirname(target),resolve(tmpdir()));
  assert.match(basename(target),/^sts-watch-[A-Za-z0-9]+$/);
  await rm(target,{recursive:true,force:true,maxRetries:4,retryDelay:400});
}
