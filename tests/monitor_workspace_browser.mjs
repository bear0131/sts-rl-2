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
async function screenshot(name,selector){
  if(!process.argv[3])return;
  const clip=selector && await js(`(()=>{const box=document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
    return {x:box.x+scrollX-5,y:box.y+scrollY-5,width:box.width+10,height:box.height+10,scale:1.5};})()`);
  const r=await send('Page.captureScreenshot',{format:'png',...(clip && {clip})});
  await writeFile(join(process.argv[3],name+'.png'),Buffer.from(r.data,'base64'));
}
async function verifyTimeline(){
  const actual=await js(`(() => {
    const rail=$('training-timeline');
    const nodes=[...rail.querySelectorAll('button')], latest=rail.querySelector('.ws-latest-start');
    const older=nodes.at(-2);
    older.click();
    const selectionAfterClick=orderedComparisonRuns(displayRuns()).filter(isSelected).map(r=>r.run_id);
    focusMonitor(monitorPayload);
    const kept=state.run_id===older.dataset.run && older.matches('[aria-pressed=true]') &&
      latest===rail.lastElementChild && !latest.matches('[aria-pressed=true]');
    latest.click();
    const shown=orderedComparisonRuns(displayRuns()).filter(isSelected).map(r=>r.run_id);
    const source=[monitorPayload,...monitorPayload.comparisons].filter(r=>r.training_start_bjt)
      .sort((a,b)=>a.training_start_bjt.localeCompare(b.training_start_bjt)).slice(-5);
    return {names:nodes.map(b=>b.querySelector('strong').textContent), expected:source.map(r=>r.training_short_name||ascensionLabel(r)), kept,
      selects:shown[0]===latest.dataset.run && selectionAfterClick.every(id=>shown.includes(id)),
      latest:latest.querySelector('.ws-newest').textContent, dropdown:$('monitor-run').options[0].value===latest.dataset.run};
  })()`);
  assert.ok(actual.names.length>=2);
  assert.deepEqual(actual.names,actual.expected);
  assert.ok(actual.kept && actual.selects && actual.dropdown);
  assert.equal(actual.latest,'最新');
  const states=await js(`(() => {
    const original=monitorPayload, node=document.querySelector('#training-timeline .ws-latest-start');
    const id=node.dataset.run, now=Date.now()/1000;
    try {
      return [
        {source:'slurm',state:'running',checked_at:now}, {source:'slurm',state:'running',checked_at:now-600},
        {source:'slurm',state:'pending',checked_at:now}, {source:'archive',state:'stopped'}
      ].map(training_activity=>{
        focusMonitor({...original, comparisons:original.comparisons.map(r=>r.run_id===id ? {...r,training_activity} : r),
          ...(id===original.run_id && {training_activity})});
        return [node.dataset.activity,node.querySelector('.ws-node-status span').textContent];
      });
    } finally { focusMonitor(original); }
  })()`);
  assert.deepEqual(states,[['running','运行中'],['unknown','待确认'],['pending','排队中'],['stopped','已停']]);
  await screenshot('workspace-timeline','#training-timeline');
}
async function verifyRunOrder(){
  await js(`(() => {
    const picker=$('monitor-run');
    if([...picker.options].some(o=>o.value==='stage2_ddp2_v2aligned_pure_ppo_gmac128')){
      picker.value='stage2_ddp2_v2aligned_pure_ppo_gmac128';picker.dispatchEvent(new Event('change'));
    }
    $('only-current').click();
    $('compare-panel').open=true;
    const others=displayRuns().filter(r=>!r.active && r.rows.length>0 && r.rows.at(-1).rollout_round!==state.rows.at(-1).rollout_round);
    const peer=others.find(r=>r.run_id==='stage2_ddp4_v2aligned_pure_ppo_24h') || others[0];
    checkboxes.get(peer.curveKey).click();
    $('range').value='60';$('range').dispatchEvent(new Event('change'));
    document.querySelector('#run-options button[data-move="-1"]:not(:disabled)').click();
  })()`);
  const inspect=()=>js(`(() => {
    const ordered=orderedComparisonRuns(displayRuns()).filter(isSelected), sets=datasets();
    const relative=$('axis').value==='relative', lead=ordered[0], end=chartRound(lead,lead.rows.at(-1),relative);
    const start=Math.max(relative?0:1,end-59), last=lead.rows.at(-1);
    return {lead:lead.curveKey,active:lead.active,reference:document.querySelector('.ws-run-controls small')?.textContent,
      shared:sets.length===2&&sets.every(set=>set.roundWindow[0]===start && set.roundWindow[1]===end &&
        set.rows.every(row=>set.x(row)>=start && set.x(row)<=end)),
      summary:$('workspace-title').textContent===(lead.label||lead.run_id) && $('run').textContent===lead.run_id &&
        Number($('round').textContent)===last.rollout_round && $('win').textContent===fmt(last.training_win_rate,true) &&
        $('games').textContent===completedV2Games(lead.rows).toLocaleString('zh-CN') && $('floor').textContent===fmt(last['game/floor_mean']) &&
        new URL(location.href).searchParams.get('run')===lead.run_id,
      window:[start,end], count:sets[0].rows.length};
  })()`);
  const changed=await inspect();
  assert.ok(changed.shared && changed.summary && !changed.active && changed.count>0 && changed.reference.includes('范围基准'));
  await send('Page.reload');await ready();
  const restored=await inspect();
  assert.ok(restored.shared && restored.summary && restored.lead===changed.lead);
  await js("$('axis').value='relative';$('axis').dispatchEvent(new Event('change'))");
  assert.ok((await inspect()).shared);
  await js("document.querySelector('#run-options button[data-move=\"1\"]:not(:disabled)').click()");
  const reversed=await inspect();assert.ok(reversed.active && reversed.shared);
  await js("$('axis').value='absolute';$('axis').dispatchEvent(new Event('change'))");
  const absolute=await inspect();assert.ok(absolute.active && absolute.shared && absolute.summary);
  console.log('absolute comparison windows', JSON.stringify([changed.window,absolute.window]));
  await js("$('only-current').click();$('axis').value='absolute';$('range').value='0';$('range').dispatchEvent(new Event('change'));$('compare-panel').open=false");
}

async function verifyArchivedLeader(){
  const result=await js(`(() => {
    const picker=$('monitor-run'), beijing='stage2_ddp4_v2aligned_pure_ppo_24h', archive='stage2_ddp2_v2aligned_pure_ppo_gmac';
    picker.value=beijing;picker.dispatchEvent(new Event('change'));$('only-current').click();
    const runs=displayRuns(), archived=runs.find(r=>r.run_id===archive), r2=runs.find(r=>r.run_id==='a20heart-v2-r2');
    checkboxes.get(r2.curveKey).click();checkboxes.get(archived.curveKey).click();
    const up=()=>[...$('run-options').querySelectorAll('[data-move="-1"]')].find(b=>b.dataset.key===archived.curveKey).click();
    up();up();
    return {round:$('round').textContent, title:$('workspace-title').textContent, run:$('run').textContent,
      games:$('games').textContent, expected:completedV2Games(archived.rows).toLocaleString('zh-CN'),
      scope:picker.value, count:datasets().length, saved:new URL(location.href).searchParams.get('compare')};
  })()`);
  assert.equal(result.run,'stage2_ddp2_v2aligned_pure_ppo_gmac');assert.equal(result.round,'21');
  assert.ok(result.title.includes('64 档'));assert.equal(result.games,result.expected);
  assert.equal(result.scope,result.saved);assert.equal(result.count,3);
  await js('focusMonitor(monitorPayload)');assert.equal(await js("$('round').textContent"),'21');
  await js("for(const r of orderedComparisonRuns(displayRuns()).filter(isSelected))checkboxes.get(r.curveKey).click()");
  assert.ok(await js("$('cards').hidden && $('workspace-title').textContent.includes('请选择') && !datasets().length"));
  await js("$('only-current').click()");
  assert.ok(await js("!$('cards').hidden && state.run_id===$('monitor-run').value"));
  console.log('archived leader', JSON.stringify(result));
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
  const primary=await js("monitorPayload.default_monitor_run");
  if(primary.startsWith('stage2_ddp4_v23_pure_ppo_24h') && await js("state.ranks.every(r=>r.saved_round>=10)")){
    assert.ok(await js(`state.run_id===monitorPayload.default_monitor_run &&
      document.querySelector('#training-timeline .ws-latest-start').dataset.run===state.run_id &&
      ['v2/stage2_shaping_scale','v2/eval_hw_ema'].every(key=>specs.some(spec=>spec[1].includes(key)) &&
        state.rows.some(row=>Number.isFinite(row[key])))`));
    if (await js("state.rows.some(r=>r['v2/inventory_slots']>0)")) {
      await js("document.querySelector('#group-list button[value=inventory]').click()");
      assert.ok(await js("$('section-note').textContent.includes('局在途') && [...document.querySelectorAll('.ws-reading')].some(e=>e.offsetWidth && e.title.includes('轮'))"));
      await js("document.querySelector('#group-list button[value=eval]').click()");
      assert.ok(await js("$('section-note').textContent.includes('局零搜索评测')"));
      await js("document.querySelector('#group-list button[value=overview]').click()");
    }
    await js("document.querySelector('header a[href^=\"/trajectories\"]').click()");
    await check("document.querySelector('#list .trajectory')");
    assert.ok(await js(`data.run_id===${JSON.stringify(primary)} && data.complete && data.present_ranks.length===4`));
    await verifyRelics();
    await js("$('back-curves').click()");await ready();
  }
  await verifyTimeline();
  await verifyRunOrder();
  await verifyArchivedLeader();
  await js(`if([...$('monitor-run').options].some(o=>o.value==='a20heart-v2-r2')){
    $('monitor-run').value='a20heart-v2-r2';$('monitor-run').dispatchEvent(new Event('change'));
  }`);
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
  const archive=await js("[...$('monitor-run').options].find(o=>o.value==='a20heart-v2-r1')?.value");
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
  assert.ok(await js("[...$('training-timeline').children].every(n=>{const r=n.getBoundingClientRect();return r.left>=0 && r.right<=innerWidth})"));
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
