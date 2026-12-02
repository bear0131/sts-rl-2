// node tests/monitor_workspace_browser.mjs <Chrome or Edge> [screenshot directory]
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';

const base = process.env.STS_MONITOR_URL || 'http://127.0.0.1:8773';
const profile = await mkdtemp(join(tmpdir(),'sts-workspace-'));
const child = spawn(process.argv[2],['--headless=new','--disable-gpu','--disable-extensions',
  '--no-first-run','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{windowsHide:true,stdio:'ignore'});
const closed=once(child,'exit');
let ws,seq=0;
const calls=new Map(), errors=[];
async function until(fn) {
  const end=Date.now()+90000;
  let error;
  while(Date.now()<end){try{const value=await fn();if(value)return value;}catch(e){error=e;}await sleep(180);}
  throw error || Error('Timeout: '+fn);
}
function send(method,params={}) {
  const id=++seq;
  return new Promise((resolve,reject)=>{calls.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}));});
}
async function js(expression) {
  const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
  if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
const check=(expr)=>until(()=>js(expr));
const ready=()=>check("typeof state==='object' && state?.rows?.length && document.querySelector('#panel-count')?.textContent");
async function verifyRelics() {
  const result=await js(`(async()=>{
    const ids=new Set(data.rows.flatMap(row=>row.relics));
    const bad=[];
    for(const id of ids){
      const entry=data.catalog.relics[id];
      if(!entry?.image||!/[\\u3400-\\u9fff]/.test(entry.name)){bad.push(id);continue;}
      const image=new Image();image.src=entry.image;
      try{await image.decode();if(!image.naturalWidth)bad.push(id);}catch{bad.push(id);}
    }
    return {count:ids.size,bad};
  })()`);
  assert.ok(result.count>0);assert.deepEqual(result.bad,[]);
  return result.count;
}
async function verifyEdgeTooltip(){
  const rect=await js(`(()=>{
    const i=specs.findIndex(s=>s[1][0]==='v2/round_wall_sec'), svg=$('chart'+i);
    svg.scrollIntoView({block:'center'});const r=svg.getBoundingClientRect();
    $('tooltip').style.left=(innerWidth-35)+'px';
    svg.dispatchEvent(new PointerEvent('pointermove',{clientX:r.right-18,clientY:r.top+35}));
    const tip=$('tooltip').getBoundingClientRect();
    return {width:tip.width,left:tip.left,right:tip.right,viewport:innerWidth};
  })()`);
  assert.ok(rect.width>=220 && rect.left>=0 && rect.right<=rect.viewport,JSON.stringify(rect));
}
async function screenshot(name){
  if(!process.argv[3])return;
  const r=await send('Page.captureScreenshot',{format:'png'});
  await writeFile(join(process.argv[3],name+'.png'),Buffer.from(r.data,'base64'));
}
try {
  const port=await until(async()=>Number((await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0]));
  const pages=await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
  ws=new WebSocket(pages.find(p=>p.type==='page').webSocketDebuggerUrl);await once(ws,'open');
  ws.onmessage=({data})=>{
    const msg=JSON.parse(data);
    if(msg.method==='Runtime.exceptionThrown')errors.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
    const call=calls.get(msg.id);
    if(call){calls.delete(msg.id);if(msg.error)call.reject(Error(msg.error.message));else call.resolve(msg.result);}
  };
  await send('Runtime.enable');await send('Page.enable');
  const viewport=(width,height)=>send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false});
  await viewport(1390,900);
  await send('Page.navigate',{url:base+'/'});await ready();
  assert.deepEqual(await js("specs.filter(s=>s[1].some(k=>['game/act_3_won_mean','v2/act3_clear_rate','v2/act4_entry_rate'].includes(k))).map(s=>s[1])"),
    [['game/act_1_won_mean','game/act_2_won_mean','game/act_3_won_mean']]);
  assert.ok(await js("specs[0][1].includes('display/game_win_rate') && $('win-label').textContent.includes('心脏')"));
  await js("document.querySelector('#group-list button[value=all]').click();$('raw-panel').open=true;renderCurves()");
  assert.ok(await js("[...$('raw-metric').options].some(o=>o.value==='v2/act3_clears') && ![...$('raw-metric').options].some(o=>['v2/act4_entry_rate','v2/act4_entries'].includes(o.value))"));
  await js("$('raw-panel').open=false;document.querySelector('#group-list button[value=overview]').click()");
  const readTotals=()=>js("({run:state.run_id, rounds:state.rows.length, total:state.rows.reduce((n,r)=>n+r.training_games,0), kpi:$('games').textContent, roundGames:state.rows.at(-1).training_games})");
  const totals=await readTotals();
  assert.equal(totals.kpi,totals.total.toLocaleString('zh-CN'));
  await screenshot('workspace-desktop');
  await js("document.querySelector('#group-list button[value=system]').click()");
  await verifyEdgeTooltip();
  const legacy=await js("monitorPayload.run_id");
  await js("$('monitor-run').value="+JSON.stringify(legacy)+";$('monitor-run').dispatchEvent(new Event('change'))");
  assert.equal(await js("$('games').textContent"),await js("state.rows.at(-1).completed_full_games_global.toLocaleString('zh-CN')"));
  const archive=await js("[...$('monitor-run').options].find(o=>o.value!==monitorPayload.default_monitor_run && o.value.includes('v2'))?.value");
  assert.ok(archive);
  await js("$('monitor-run').value="+JSON.stringify(archive)+";$('monitor-run').dispatchEvent(new Event('change'))");
  const saved=await readTotals();assert.equal(saved.run,archive);
  assert.equal(saved.kpi,saved.total.toLocaleString('zh-CN'));
  const choose=(id,value)=>js("$('"+id+"').value="+JSON.stringify(value)+";$('"+id+"').dispatchEvent(new Event('change'))");
  await choose('range','30');await choose('axis','relative');
  await js("document.querySelector('#group-list button[value=learning]').click();window.scrollTo(0,450)");
  const oldY=await js('scrollY');assert.ok(oldY>100);
  const dashboardUrl=await js('location.href');
  await js("document.querySelector('header a[href^=\"/trajectories\"]').click()");
  await check("document.querySelector('#list .trajectory') && document.querySelector('#back-curves')");
  assert.equal(await js("new URL(location.href).searchParams.get('run')"),archive);
  const archivedRelics=await verifyRelics();
  await js("document.querySelector('#back-curves').click()");
  await ready();
  assert.equal(await js("location.href"),dashboardUrl);
  await check("Math.abs(scrollY-"+oldY+")<5");
  assert.equal(await js("$('range').value+' '+$('axis').value+' '+$('section-title').textContent"),'30 relative 策略与价值');
  await js("history.forward()");await check("document.querySelector('#list .trajectory')");
  await choose('sort','deck');
  await js("history.back()");await ready();
  await js("history.forward()");await check("document.querySelector('#list .trajectory') && $('sort').value==='deck'");
  await viewport(390,844);
  await send('Page.navigate',{url:base+'/trajectories?run='+encodeURIComponent(totals.run)+'&group=system&range=60&coverage=complete'});
  await check("document.querySelector('#list .trajectory')");await screenshot('workspace-inventory-mobile');
  const liveRelics=await verifyRelics();
  assert.ok(await js('document.documentElement.scrollWidth<=innerWidth'));
  await js("$('back-curves').click()");await ready();
  assert.equal(await js("$('range').value+' '+$('section-title').textContent"),'60 速度与资源');
  await verifyEdgeTooltip();
  await js("scrollTo(0,0)");
  await choose('group-mobile','overview');
  await screenshot('workspace-mobile');
  assert.ok(await js('document.documentElement.scrollWidth<=innerWidth'));
  assert.ok(await js("document.querySelector('#chart0').clientWidth>250 && document.querySelector('#chart0 path[d]')!==null"));
  await js("$('panel-query').value='entropy';$('panel-query').dispatchEvent(new Event('input'))");
  assert.ok(await js("[...$('charts').children].some(c=>c.getBoundingClientRect().width && c.textContent.includes('熵'))"));
  await js("$('panel-query').value='no-such-metric-123';$('panel-query').dispatchEvent(new Event('input'))");
  assert.equal(await js("$('panel-empty').hidden"),false);
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({live:totals,archive:saved,liveRelics,archivedRelics,restoredScroll:oldY,desktopAndMobile:true}));
} finally {
  ws?.close();child.kill();await Promise.race([closed,sleep(2500)]);
  await rm(profile,{recursive:true,force:true,maxRetries:3,retryDelay:150}).catch(()=>{});
}
