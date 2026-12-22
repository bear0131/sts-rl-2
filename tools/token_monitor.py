"""8773 lineage provider for fresh token-policy checkpoints and their real per-rank reports."""

from collections import Counter
import gzip
import inspect
import json
import math
from pathlib import Path
import runpy
import shlex

chart_snapshot = runpy.run_path(str(Path(__file__).with_name("monitor_lineage.py")))[
    "chart_snapshot"
]


def simulator_page(monitor):
    module = runpy.run_path(str(Path(__file__).with_name("simulator_monitor.py")))
    return module["Simulator"](monitor)


def v2_dashboard_html(html):
    """Install the run selector and level labels on the existing training page."""
    if 'id="axis"' not in html:
        return html
    gmac_detail_snippet = (
        " if(key.startsWith('v2/stage2_dist_cal_hw_row_')&&finite(row?.[key])){\n"
        "  const p=[];\n"
        "  if(finite(row['v2/stage2_dist_cal_hw_row_cnt'])&&finite(row['v2/stage2_dist_cal_rows']))\n"
        "   p.push('已校准入选 '+fmt(row['v2/stage2_dist_cal_hw_row_cnt'])+'/'+fmt(row['v2/stage2_dist_cal_rows'])+' 行');\n"
        "  if(finite(row['v2/stage2_dist_cal_hw_thr_mean']))\n"
        "   p.push('均值阈值高区≥'+Number(row['v2/stage2_dist_cal_hw_thr_mean']).toFixed(3)"
        "+(finite(row['v2/stage2_dist_cal_mid_lo_mean'])?' / 中间区≥'+Number(row['v2/stage2_dist_cal_mid_lo_mean']).toFixed(3):''));\n"
        "  return p.length?'（'+p.join(' · ')+'）':'';\n"
        " }\n"
        " if(key.startsWith('v2/stage2_hw_row_')&&finite(row?.[key])){\n"
        "  const p=[];\n"
        "  if(finite(row['v2/stage2_hw_row_cnt'])&&finite(row['v2/stage2_dist_rows']))\n"
        "   p.push('旧口径入选 '+fmt(row['v2/stage2_hw_row_cnt'])+'/'+fmt(row['v2/stage2_dist_rows'])+' 行');\n"
        "  if(finite(row['v2/stage2_legacy_hw_thr']))\n"
        "   p.push('旧全局阈值高区≥'+Number(row['v2/stage2_legacy_hw_thr']).toFixed(3)"
        "+(finite(row['v2/stage2_legacy_mid_lo'])?' / 中间区≥'+Number(row['v2/stage2_legacy_mid_lo']).toFixed(3):''));\n"
        "  return p.length?'（'+p.join(' · ')+'）':'';\n"
        " }\n"
    )
    if 'id="monitor-run"' in html:
        start = html.index("// Injected into the 8773 chart template")
        end = html.index("\nlet state=null;", start)
        dashboard = Path(__file__).with_name("v2_monitor_dashboard.js").read_text(encoding="utf8")
        html = html[:start] + dashboard + html[end:]
        if "旧口径入选 " not in html and "function rewardDetail(key,row){" in html:
            html = html.replace(
                "function rewardDetail(key,row){",
                "function rewardDetail(key,row){\n" + gmac_detail_snippet,
                1,
            )
        return workspace_html(html)
    marker = '<label class="label">横轴'
    changes = {
        marker: '<label class="label" hidden>查看训练 <select id="monitor-run"></select></label> ' + marker,
        'let state=null;': Path(__file__).with_name("v2_monitor_dashboard.js").read_text(encoding="utf8")
            + '\nlet state=null;',
        "state=await r.json();render()": "focusMonitor(await r.json())",
        "renderCurves();renderBudget();}": "renderCurves();renderBudget();renderV2Summary();}",
        "return {label:run.label||run.run_id,mainline:":
            "return {label:run.label||run.run_id,monitorKind:run.monitor_kind??"
            "(run.rows.at(-1)?.training_win_scope==='v2_heart_completed'?'v2':undefined),winGoal:run.training_win_goal,"
            "scopes:run.training_curve_scopes,mainline:",
        "function gameScope(run,i,j,row){":
            "function gameScope(run,i,j,row){\n"
            " if(run.monitorKind==='v2')return i===0?'击败心脏 · 本轮全部结束局':'本轮全部结束局';\n"
            " const description=legacyGameScope(run,i,j,row);\n"
            " return i===0&&run.winGoal?run.winGoal+' · '+description:description;\n}\n"
            "function legacyGameScope(run,i,j,row){",
        "return state.training_curve_scopes?.[scope]||run.gameScope;":
            "return run.scopes?.[scope]||monitorPayload?.training_curve_scopes?.[scope]||run.gameScope;",
        "state?.original_mainline||nativeOnly||":
            "state?.original_mainline||state?.monitor_kind==='v2'||keys[0].startsWith('v2/')||nativeOnly||",
        "panel.hidden=!state.original_mainline;":
            "panel.hidden=!state.original_mainline&&state.monitor_kind!=='v2';",
        "const seriesColor=(run,j)=>visible.length===1&&":
            "const seriesColor=(run,j)=>visible.length===1&&run.monitorKind==='v2'&&keys.length>1?"
            "v2MetricColors[j%v2MetricColors.length]:visible.length===1&&",
        "return run.label+'\\n'+keys.map":
            "return run.label+(run.label.includes(' → ')&&row?' · 本轮进阶 '+"
            "(Number.isInteger(row.ascension)?'A'+row.ascension:'未记录'):'')+'\\n'+keys.map",
        "function rewardDetail(key,row){":
            "function rewardDetail(key,row){\n"
            " const count={'game/act_1_won_mean':'v2/act1_clears','game/act_2_won_mean':'v2/act2_clears',"
            "'game/act_3_won_mean':'v2/act3_clears','v2/act3_clear_rate':'v2/act3_clears','v2/act4_entry_rate':'v2/act4_entries',"
            "'v2/heart_win_rate':'training_wins'}[key];\n"
            " if(count&&finite(row?.[count]))return '（'+fmt(row[count])+'/'+fmt(row.training_games)+'）';\n"
            " const action=/^v2\\/(.+)_(taken|skipped|smith)_rate$/.exec(key);\n"
            " if(action&&finite(row?.[key]))return '（'+fmt(row['v2/'+action[1]+'_'+action[2]])+'/ '+"
            "fmt(row['v2/'+action[1]+'_opportunities'])+'）';\n"
            " if(key.startsWith('v2/stage2_dist_cal_hw_row_')&&finite(row?.[key])){\n"
            "  const p=[];\n"
            "  if(finite(row['v2/stage2_dist_cal_hw_row_cnt'])&&finite(row['v2/stage2_dist_cal_rows']))\n"
            "   p.push('已校准入选 '+fmt(row['v2/stage2_dist_cal_hw_row_cnt'])+'/'+fmt(row['v2/stage2_dist_cal_rows'])+' 行');\n"
            "  if(finite(row['v2/stage2_dist_cal_hw_thr_mean']))\n"
            "   p.push('均值阈值高区≥'+Number(row['v2/stage2_dist_cal_hw_thr_mean']).toFixed(3)"
            "+(finite(row['v2/stage2_dist_cal_mid_lo_mean'])?' / 中间区≥'+Number(row['v2/stage2_dist_cal_mid_lo_mean']).toFixed(3):''));\n"
            "  return p.length?'（'+p.join(' · ')+'）':'';\n"
            " }\n"
            " if(key.startsWith('v2/stage2_hw_row_')&&finite(row?.[key])){\n"
            "  const p=[];\n"
            "  if(finite(row['v2/stage2_hw_row_cnt'])&&finite(row['v2/stage2_dist_rows']))\n"
            "   p.push('旧口径入选 '+fmt(row['v2/stage2_hw_row_cnt'])+'/'+fmt(row['v2/stage2_dist_rows'])+' 行');\n"
            "  if(finite(row['v2/stage2_legacy_hw_thr']))\n"
            "   p.push('旧全局阈值高区≥'+Number(row['v2/stage2_legacy_hw_thr']).toFixed(3)"
            "+(finite(row['v2/stage2_legacy_mid_lo'])?' / 中间区≥'+Number(row['v2/stage2_legacy_mid_lo']).toFixed(3):''));\n"
            "  return p.length?'（'+p.join(' · ')+'）':'';\n"
            " }",
    }
    for before, after in changes.items():
        if html.count(before) != 1:
            raise ValueError("unsupported training page fragment: " + before)
        html = html.replace(before, after)
    return workspace_html(html)


def workspace_html(html):
    # Upgrade both the original template and previously materialized pages.
    html = html.replace("workspace.legendSeries(legend,run.label,span)", "legend.append(span)")
    legend = """const lastReading=measured.at(-1), reading=document.createElement('b');
 reading.className='ws-reading';reading.textContent=workspace.reading(lastReading[key],pct);
 reading.title='第 '+lastReading.rollout_round+' 轮';span.append(' ',reading);
 workspace.legendSeries(legend,run.label,span,visible.length===1,lastReading.rollout_round)"""
    if "const lastReading=" not in html:
        html = html.replace("legend.append(span)}));", legend + "}));")
    else:
        html = html.replace("reading.textContent=fmt(lastReading[key],pct)", "reading.textContent=workspace.reading(lastReading[key],pct)")
        html = html.replace("workspace.legendSeries(legend,run.label,span,visible.length===1)",
                            "workspace.legendSeries(legend,run.label,span,visible.length===1,lastReading.rollout_round)")
    html = html.replace("},showValue(v,pct))}", "},workspace.axisTick(v,pct,ymax-ymin))}")
    html = html.replace("ymin-=pad;ymax+=pad;if(pct)", "ymin-=pad;ymax+=pad;if(vals.every(v=>v>=0))ymin=Math.max(0,ymin);if(pct)")
    html = html.replace("  }\n  const previous=select.value;", "  }\n"
                        "  metrics.delete('v2/act4_entry_rate');\n"
                        "  metrics.delete('v2/act4_entries');\n  const previous=select.value;")
    assets = Path(__file__).with_name("monitor_web")
    style = '<style id="monitor-workspace-style">' + (assets / "workspace.css").read_text(encoding="utf8") + "</style>"
    workspace = (assets / "workspace.js").read_text(encoding="utf8")
    selector = (assets / "run_order.js").read_text(encoding="utf8")
    start = html.find("// Ordered comparison runs for the 8773 selector")
    if start < 0:
        start = html.index("function renderSelector(runs){")
    end = html.index("$('only-current').onclick=", start)
    html = html[:start] + selector + "\n" + html[end:]
    html = html.replace("function displayRuns(){", "function displayRuns(state=comparisonContext){")
    html = html.replace("for(const run of [...(state.comparisons||[]),state]){",
                        "for(const run of [...comparisonContext.comparisons,comparisonContext]){")
    start = html.index("$('only-current').onclick=")
    end = html.index("function chartRound(", start)
    html = html[:start] + html[start:end].replace("saveSelection();renderCurves()", "saveSelection();renderSelectedRuns()") + html[end:]
    html = html.replace(":state.training_curve_scopes[latest.training_win_scope]",
                        ":(state.training_curve_scopes?.[latest.training_win_scope]??'暂无本轮胜负统计')")
    if '<option value="steps">' not in html:
        html = html.replace(
            '<option value="relative">分支后轮次</option></select>',
            '<option value="relative">分支后轮次</option><option value="steps">总训练环境步</option></select>',
        )
    if "const selectedRuns = orderedComparisonRuns(runs)" not in html:
        old_range = html.index(" const last=state.rows?.at(-1);", html.index("function datasets("))
        end_range = html.index("  const x=row=>chartRound", old_range)
        html = (html[:old_range] + " const selectedRuns = orderedComparisonRuns(runs).filter(isSelected);\n"
                " const roundWindow = comparisonWindow(selectedRuns[0], relative, n);\n"
                " return selectedRuns.map(run=>{\n" + html[end_range:])
        html = html.replace("const limit=+$('range').value,visible=limit?rows.filter(r=>r.rollout_round>rows.at(-1).rollout_round-limit):rows;",
                            "const limit=+$('range').value, relative=$('axis').value==='relative';\n"
                            " const bounds=comparisonWindow(orderedComparisonRuns(displayRuns()).find(isSelected),relative,limit);\n"
                            " const offset=relative?(state.branch_round||0):0;\n"
                            " const visible=limit?rows.filter(r=>bounds&&r.rollout_round>=bounds[0]+offset&&r.rollout_round<=bounds[1]+offset):rows;")
        html = html.replace("const first=visible[0].rollout_round,last=visible.at(-1).rollout_round,span=",
                            "const first=bounds?bounds[0]+offset:visible[0].rollout_round,last=bounds?bounds[1]+offset:visible.at(-1).rollout_round,span=")
    # Support plotting total environment steps (global_timesteps) on the X axis alongside round axes.
    if "const axisMode=chartAxisMode()" not in html:
        ds_old = (
            " const relative=$('axis').value==='relative', n=Number($('range').value);\n"
            " const selectedRuns = orderedComparisonRuns(runs).filter(isSelected);\n"
            " const roundWindow = comparisonWindow(selectedRuns[0], relative, n);\n"
            " return selectedRuns.map(run=>{\n"
            "  const x=row=>chartRound(run,row,relative);\n"
            "  let rows=run.rows||[];if(relative)rows=rows.filter(r=>r.global_timesteps>=run.branch_step);"
        )
        ds_new = (
            " const axisMode=chartAxisMode(), relative=axisMode==='relative', bySteps=axisMode==='steps', n=Number($('range').value);\n"
            " const selectedRuns = orderedComparisonRuns(runs).filter(isSelected);\n"
            " const roundWindow = comparisonWindow(selectedRuns[0], axisMode, n);\n"
            " return selectedRuns.map(run=>{\n"
            "  const x=row=>chartXValue(run,row,axisMode);\n"
            "  let rows=run.rows||[];if(relative)rows=rows.filter(r=>r.global_timesteps>=run.branch_step);if(bySteps)rows=rows.filter(r=>finite(x(r)));"
        )
        step_rewrites = [
            (ds_old, ds_new),
            (
                "branch:(relative?0:roundAt(run,run.branch_step||0))}}",
                "branch:(bySteps?(run.branch_step||0):relative?0:roundAt(run,run.branch_step||0))}}",
            ),
            (
                "for(let t=0;t<=4;t++){let v=xmin+(xmax-xmin)*t/4;add('text',{x:x(v),y:h-13,'text-anchor':'middle',fill:'#96a7bf','font-size':11},Math.round(v))}",
                "const axisMode=chartAxisMode(), bySteps=axisMode==='steps';\n"
                " for(let t=0;t<=4;t++){let v=xmin+(xmax-xmin)*t/4;add('text',{x:x(v),y:h-13,'text-anchor':'middle',fill:'#96a7bf','font-size':11},bySteps?formatEnvSteps(v,xmax-xmin):Math.round(v))}",
            ),
            (
                "$('axis').value==='relative'?'分支后轮次':'累计训练轮次'",
                "axisMode==='steps'?'总训练环境步':axisMode==='relative'?'分支后轮次':'累计训练轮次'",
            ),
            (
                "`分支 ${run.branch}`",
                "`分支 ${bySteps?formatEnvSteps(run.branch,xmax-xmin):run.branch}`",
            ),
            (
                "tip.textContent=`${$('axis').value==='relative'?'分支后':'累计'}第 ${closest.x} 轮\\n`+visible.map(run=>{const row=run.rows.find(r=>run.x(r)===closest.x);return run.label+(run.label.includes(' → ')&&row?' · 本轮进阶 '+(Number.isInteger(row.ascension)?'A'+row.ascension:'未记录'):'')",
                "tip.textContent=(bySteps?`总训练环境步 ${formatEnvSteps(closest.x,0)}（${Math.round(closest.x).toLocaleString('zh-CN')}）\\n`:`${axisMode==='relative'?'分支后':'累计'}第 ${closest.x} 轮\\n`)+visible.map(run=>{const row=nearestRowAtX(run,closest.x,xmax-xmin,bySteps,keys);const updNote=row&&finite(row['v2/optimizer_updates_total'])?(' · 更新 '+Math.round(row['v2/optimizer_updates_total']).toLocaleString('zh-CN')):'';const stepNote=bySteps&&row?(' · 第 '+row.rollout_round+' 轮'+(run.x(row)!==closest.x?' ('+formatEnvSteps(run.x(row),0)+')':'')+updNote):updNote;return run.label+stepNote+(run.label.includes(' → ')&&row?' · 本轮进阶 '+(Number.isInteger(row.ascension)?'A'+row.ascension:'未记录'):'')",
            ),
        ]
        for before, after in step_rewrites:
            if html.count(before) != 1:
                raise ValueError("unsupported step-axis template fragment: " + before[:80])
            html = html.replace(before, after, 1)
    # Paint curves from bottom to top of the selected list so higher-listed runs render on top.
    draw_old = "visible.forEach(run=>{if(run.branch>0"
    draw_new = "[...visible].reverse().forEach(run=>{if(run.branch>0"
    if draw_new not in html:
        if html.count(draw_old) != 1:
            raise ValueError("unsupported plot draw-order template fragment")
        html = html.replace(draw_old, draw_new, 1)
    # Performance optimizations for large multi-run histories (idempotent).
    if "const _displayRowCache=new WeakMap();" not in html:
        perf_rewrites = [
            (
                "function displayRow(row,run={}){",
                "const _displayRowCache=new WeakMap();\n"
                "function displayRow(row,run={}){\n"
                " if(row&&row['v2/stage2']){let c=_displayRowCache.get(row);if(!c){c={...row,'display/game_win_rate':row.training_win_rate,'display/game_floor_mean':row['game/floor_mean']};_displayRowCache.set(row,c);}return c;}",
            ),
            (
                "function displayRuns(state=comparisonContext){\n const runs=[...(state.comparisons||[]),state], hidden=new Set();",
                "const _displayRunsCache=new WeakMap();\n"
                "function displayRuns(state=comparisonContext){\n"
                " if(state&&_displayRunsCache.has(state))return _displayRunsCache.get(state);\n"
                " const runs=[...(state.comparisons||[]),state], hidden=new Set();",
            ),
            (
                " return merged.filter((run,i)=>!hidden.has(runs[i])).map((run,j)=>({...run,color:runColors[j%runColors.length]}));\n}",
                " const out=merged.filter((run,i)=>!hidden.has(runs[i])).map((run,j)=>({...run,color:runColors[j%runColors.length]}));\n"
                " if(state)_displayRunsCache.set(state,out);\n"
                " return out;\n}",
            ),
            (
                "let ymin=Math.min(...vals),ymax=Math.max(...vals),pad=(ymax-ymin)*.12||(Math.abs(ymax)*.1||.01);ymin-=pad;ymax+=pad;if(vals.every(v=>v>=0))ymin=Math.max(0,ymin);if(pct){ymin=Math.max(0,ymin);ymax=Math.min(1,ymax)}if(fixedY){[ymin,ymax]=fixedY}const [xmin,xmax]=sets[0]?.roundWindow??[Math.min(...xs),Math.max(...xs)],x=v=>left+(v-xmin)/(xmax-xmin||1)*(w-left-right),y=v=>h-bottom-(v-ymin)/(ymax-ymin)*(h-top-bottom);",
                "let ymin=Infinity,ymax=-Infinity,allNonNeg=true;for(let vi=0;vi<vals.length;vi++){const v=vals[vi];if(v<ymin)ymin=v;if(v>ymax)ymax=v;if(v<0)allNonNeg=false;}\n"
                " let pad=(ymax-ymin)*.12||(Math.abs(ymax)*.1||.01);ymin-=pad;ymax+=pad;if(allNonNeg)ymin=Math.max(0,ymin);if(pct){ymin=Math.max(0,ymin);ymax=Math.min(1,ymax)}if(fixedY){[ymin,ymax]=fixedY}\n"
                " let xMinRaw=Infinity,xMaxRaw=-Infinity;for(let xi=0;xi<xs.length;xi++){const xv=xs[xi];if(xv<xMinRaw)xMinRaw=xv;if(xv>xMaxRaw)xMaxRaw=xv;}\n"
                " const [xmin,xmax]=sets[0]?.roundWindow??[xMinRaw,xMaxRaw],x=v=>left+(v-xmin)/(xmax-xmin||1)*(w-left-right),y=v=>h-bottom-(v-ymin)/(ymax-ymin)*(h-top-bottom);",
            ),
            (
                "keys.forEach((k,j)=>{let d='',gap=true;run.rows.forEach(r=>{if(!finite(r[k])){gap=true;return}d+=(gap?'M':'L')+x(run.x(r))+','+y(r[k]);gap=false});",
                "keys.forEach((k,j)=>{const drawRows=typeof decimatePlotRows==='function'?decimatePlotRows(run.rows,run.x,k,Math.max(400,Math.round(w*2))):run.rows;let d='',gap=true;drawRows.forEach(r=>{if(!finite(r[k])){gap=true;return}d+=(gap?'M':'L')+x(run.x(r)).toFixed(1)+','+y(r[k]).toFixed(1);gap=false});",
            ),
            (
                "svg.onpointermove=e=>{let rect=svg.getBoundingClientRect(),target=xmin+(e.clientX-rect.left-left)/(w-left-right)*(xmax-xmin);const closest=entries.reduce((a,b)=>Math.abs(b.x-target)<Math.abs(a.x-target)?b:a);",
                "const sortedXs=[...new Set(xs)].sort((a,b)=>a-b);let _hoverRaf=0,_hoverEvt=null;\n"
                " svg.onpointermove=e=>{_hoverEvt=e;if(_hoverRaf)return;_hoverRaf=requestAnimationFrame(()=>{_hoverRaf=0;const ev=_hoverEvt;if(!ev)return;let rect=svg.getBoundingClientRect(),target=xmin+(ev.clientX-rect.left-left)/(w-left-right)*(xmax-xmin);const cx=sortedXs.length?sortedXs[binaryClosestIndex(sortedXs,target,v=>v)]:xmin;const closest={x:cx};",
            ),
            (
                "tip.style.left=Math.max(5,Math.min(e.clientX+14,innerWidth-tip.offsetWidth-12))+'px';tip.style.top=Math.max(5,Math.min(e.clientY+14,innerHeight-tip.offsetHeight-12))+'px'};svg.onpointerleave=()=>{guide.setAttribute('visibility','hidden');$('tooltip').style.display='none'};",
                "tip.style.left=Math.max(5,Math.min(ev.clientX+14,innerWidth-tip.offsetWidth-12))+'px';tip.style.top=Math.max(5,Math.min(ev.clientY+14,innerHeight-tip.offsetHeight-12))+'px';});};svg.onpointerleave=()=>{_hoverEvt=null;guide.setAttribute('visibility','hidden');$('tooltip').style.display='none'};",
            ),
            (
                "function renderComparisons(){\n const box=$('comparison-status');box.replaceChildren();\n\n for(const run of [...comparisonContext.comparisons,comparisonContext]){\n  const rows=run.rows||[],cohorts=rows.filter(r=>completeCohort(r)),loss=rows.filter(r=>finite(lastEpochMetric(r,'policy_loss')));",
                "function renderComparisons(){\n const panel=$('history-panel');if(panel&&!panel.open)return;\n const box=$('comparison-status');box.replaceChildren();\n for(const run of [...comparisonContext.comparisons,comparisonContext]){\n  const rows=run.rows||[], totalRows=run.row_count||rows.length;\n  if(run.monitor_kind==='v2'||run.rows_deferred){\n   const line=document.createElement('p');\n   const lastR=rows.at(-1)?.rollout_round;\n   line.textContent=(run.label||run.run_id)+' · V2 / Stage 2 训练 · '+(lastR?'记录至第 '+lastR+' 轮（共 '+totalRows+' 轮）':totalRows+' 轮')+(run.rows_deferred?' · 按需加载':'');\n   box.append(line);continue;\n  }\n  const cohorts=rows.filter(r=>completeCohort(r)),loss=rows.filter(r=>finite(lastEpochMetric(r,'policy_loss')));",
            ),
            (
                "async function refresh(){try{let r=await fetch(location.port==='8773'?'/api/curves':'/api/state',{cache:'no-store'});if(!r.ok)throw Error(r.status);focusMonitor(await r.json())}catch(e){$('connection').textContent='本地连接断开，页面保留已有数据';$('connection').className='bad'}}",
                "let _curvesEtag='';\n"
                "async function refresh(){try{let headers=_curvesEtag?{'If-None-Match':_curvesEtag}:{};let r=await fetch(location.port==='8773'?'/api/curves':'/api/state',{cache:'no-store',headers});if(r.status===304){const stamp=monitorPayload?.training_activity?.checked_at;if(stamp&&Date.now()/1000-stamp>180){$('connection').className='bad';$('connection').textContent='采集延迟 · 上次采集 '+new Date(stamp*1000).toLocaleTimeString('zh-CN',{hour12:false});}return;}if(!r.ok)throw Error(r.status);const _nextEtag=r.headers.get('ETag')||'';focusMonitor(await r.json());_curvesEtag=_nextEtag;}catch(e){$('connection').textContent='本地连接断开，页面保留已有数据';$('connection').className='bad'}}",
            ),
        ]
        for before, after in perf_rewrites:
            if html.count(before) != 1:
                raise ValueError("unsupported perf template fragment: " + before[:80])
            html = html.replace(before, after, 1)
    if 'id="monitor-workspace-style"' in html:
        start = html.index('<style id="monitor-workspace-style">')
        end = html.index("</style>", start) + len("</style>")
        html = html[:start] + style + html[end:]
        start = html.index("const workspace = (() => {")
        end = html.index("workspace.start();", start)
        return html[:start] + workspace + "\n" + html[end:]
    changes = {
        "</head>": style + "</head>",
        "if(svg.parentElement.hidden)return;": "if(svg.parentElement.hidden||svg.parentElement.dataset.filtered==='true')return;",
        "${run.label} · ${i<2?gameScope": "${i<2?gameScope",
        "renderRawMetric(sets,runs);": "renderRawMetric(sets,runs); workspace.countPanels();",
        "renderV2Summary();}": "renderV2Summary();workspace.synced();}",
        "new ResizeObserver(()=>render()).observe($('charts'));refresh();setInterval(refresh,5000);":
            workspace + "\nworkspace.start();",
    }
    for before, after in changes.items():
        if html.count(before) != 1:
            raise ValueError("unsupported workspace template fragment: " + before)
        html = html.replace(before, after)
    return html


def dashboard_html(html):
    resources = ["加 1 点血", "加 10 金币", "移除首瓶已有药水", "清零首个非零跨战斗遗物计数"]
    specs = [
        [
            "锚点价值对同一出口资源变化的响应",
            [
                "anchor/hp_mean_delta",
                "anchor/gold_mean_delta",
                "anchor/remove_potion_mean_delta",
                "anchor/clear_counter_mean_delta",
            ],
            resources,
            False,
        ],
        [
            "锚点资源变化后估值升高的比例",
            [
                "anchor/hp_positive_rate",
                "anchor/gold_positive_rate",
                "anchor/remove_potion_positive_rate",
                "anchor/clear_counter_positive_rate",
            ],
            resources,
            True,
            [0, 1],
        ],
        [
            "搜索链学生蒸馏",
            ["token/student_kl", "token/student_pass2_kl"],
            ["实战大策略到学生的 KL · 原训练或第一遍", "第二遍"],
            False,
        ],
        [
            "PPO 总 loss",
            ["pure_rl/total_loss", "token/joint_total_loss"],
            ["教师 PPO（策略＋加权价值－熵奖励）", "联合反传（含学生蒸馏）"],
            False,
        ],
        [
            "标准化前的优势标准差",
            ["token/advantage_std_combat", "token/advantage_std_upper"],
            ["战斗内真实决策", "战斗外真实决策"], False,
        ],
        [
            "教师优化器学习率",
            ["token/muon_learning_rate", "pure_rl/learning_rate"],
            ["Muon · Transformer 隐藏矩阵", "Adam"], False,
        ],
        [
            "学生与大策略首选动作一致率",
            ["token/student_top1"],
            ["多选战斗根"],
            True,
            [0, 1],
        ],
        [
            "搜索采样耗时占比（每 64 步抽样）",
            ["token/profile_" + k for k in ("student", "observe", "simulate", "native_step", "teacher", "dispatch")],
            ["学生打分", "生成、收集及解码观测", "执行动作及压紧", "实体学生整步 CUDA 图", "教师根与出口", "队列及其余调度"],
            True, [0, 1],
        ],
        [
            "实体学生整步 CUDA 图耗时占比（抽样帧）",
            ["token/native_frame_" + k for k in ("observe", "pack", "sharing", "attention", "projection_ffn", "action_head", "apply_compact")],
            ["模拟器观测", "整理实体", "去重与分发", "动态与静态注意力", "投影与前馈", "动作头", "动作执行与压紧"],
            True, [0, 1],
        ],
        [
            "搜索分支生成学生输入耗时（每个抽样帧，毫秒）",
            ["token/native_" + phase + "_input_ms" for phase in ("first", "middle", "tail")],
            ["首帧", "存活分支 ≤ 50%", "存活分支 ≤ 10%"], False,
        ],
        [
            "学生打分内部耗时占比",
            ["token/profile_student_forward", "token/profile_student_layout", "token/profile_student_other"],
            ["前向 CUDA 图", "布局 CUDA 图", "其余打分耗时（含回退与调度）"], True, [0, 1],
        ],
        [
            "学生分支打分耗时占比（按实际批大小）",
            ["token/profile_batch_" + k for k in ("small", "medium", "large")],
            ["1–255 行", "256–4,096 行", "4,097 行以上"],
            True, [0, 1],
        ],
        [
            "学生打分图的有效输入占比",
            ["token/profile_token_utilization", "token/profile_action_utilization"],
            ["动态 token", "动作 token"], True, [0, 1],
        ],
    ]
    # The host reserves chart indices 0 and 1 for game win and floor scopes.
    marker = "let state=null;"
    declaration = "const specs=["
    if html.count(declaration) != 1 or html.count(marker) != 1:
        raise ValueError("unknown dashboard layout")
    # Older installations prepended our JSON chart rows to the host array.
    # Move those rows too, so fixing an already installed page is idempotent.
    start = html.index(declaration) + len(declaration)
    owned = {spec[1][0] for spec in specs}
    end = start
    for line in html[start:].splitlines(keepends=True):
        entry = line.strip().removesuffix(",")
        if not entry:
            end += len(line)
            continue
        if not entry.startswith('["'):
            break
        try:
            key = json.loads(entry)[1][0]
        except (ValueError, IndexError, KeyError, TypeError):
            break
        if key not in owned:
            break
        end += len(line)
    if html[start:end].strip():
        html = html[:start] + "\n" + html[end:]
    html = html.replace(
        "visible.length===1&&keys[0].endsWith('/explained_variance')",
        "visible.length===1&&(keys[0].endsWith('/explained_variance')||keys[0].startsWith('anchor/'))",
    )
    html = html.replace("||keys[0].startsWith('anchor/'))",
                        "||keys[0].startsWith('anchor/')||keys[0].endsWith('/total_loss'))")
    # Explicit defaults belong to the active experiment. An old checkbox choice
    # for the same checkpoint must not hide a newly requested reference.
    html = html.replace("curveKey:JSON.stringify([root,origin.run_id])",
                        "curveKey:JSON.stringify(run===state||run.default_visible?"
                        "[root,origin.run_id,state.run_id]:[root,origin.run_id])")
    html = html.replace("if(state){selection.clear();saveSelection();renderCurves()}",
                        "if(state){for(const run of displayRuns())selection.set(run.curveKey,run.active);"
                        "saveSelection();renderCurves()}")
    # Every visible series uses the active training's last completed round as its right edge.
    if "if(n)rows=rows.slice(-n);" in html:
        html = html.replace("function datasets(runs=displayRuns()){", """function chartRound(run,row,relative){
 const absolute=finite(row.rollout_round)?row.rollout_round:roundAt(run,row.global_timesteps);
 return absolute-(relative?(run.branch_round||0):0);
}
function datasets(runs=displayRuns()){""")
        html = html.replace("return runs.filter(isSelected).map(run=>{let rows=(run.rows||[]).map(r=>displayRow(r,run));", """const last=state.rows?.at(-1);
 const end=n&&last?chartRound(state,last,relative):null;
 const roundWindow=finite(end)?[Math.max(relative?0:1,end-n+1),end]:null;
 return runs.filter(isSelected).map(run=>{
  const x=row=>chartRound(run,row,relative);
  let rows=run.rows||[];""")
        html = html.replace("if(n)rows=rows.slice(-n);", """if(n)rows=rows.filter(row=>{
   const at=x(row);
   return roundWindow&&at>=roundWindow[0]&&at<=roundWindow[1];
  });
  rows=rows.map(row=>displayRow(row,run));""")
        html = html.replace("x:r=>(finite(r.rollout_round)?r.rollout_round:roundAt(run,r.global_timesteps))"
                            "-(relative?(run.branch_round||0):0),branch:", "x,roundWindow,branch:")
        html = html.replace("const xmin=Math.min(...xs),xmax=Math.max(...xs),x=",
                            "const [xmin,xmax]=sets[0]?.roundWindow??[Math.min(...xs),Math.max(...xs)],x=")
    # The raw metric picker uses the original rows for all visible runs, so a
    # metric first recorded after the current round can still be inspected.
    html = html.replace("let catalogRows=null;", "let catalogRows=null,catalogSelection='';")
    html = html.replace("function renderRawMetric(sets){", "function renderRawMetric(sets,runs){")
    html = html.replace("if(catalogRows!==state.rows){",
                        "const selected=runs.filter(isSelected),signature=JSON.stringify(selected.map(run=>run.curveKey));\n"
                        " if(catalogRows!==state.rows||catalogSelection!==signature){")
    html = html.replace("for(const row of state.rows)for(const [key,value] of Object.entries(row)){",
                        "for(const run of selected)for(const row of run.rows)for(const [key,value] of Object.entries(row)){")
    html = html.replace("  catalogRows=state.rows;\n", "  catalogRows=state.rows;catalogSelection=signature;\n")
    html = html.replace("plot('raw',sets.filter(run=>run.mainline),", "plot('raw',sets,")
    html = html.replace("renderRawMetric(sets);", "renderRawMetric(sets,runs);")
    # Upgrade the already-installed single-pass plot when serving an existing run.
    old_student = ["搜索链学生蒸馏", ["token/student_kl"], ["实战大策略到学生的 KL · 多选战斗根"], False]
    html = html.replace(json.dumps(old_student, ensure_ascii=False), json.dumps(specs[2], ensure_ascii=False))
    specs.insert(0, [
        "能休息时的敲牌概率",
        ["upper/campfire_smith_when_rest_policy_probability",
         "upper/campfire_smith_when_both_policy_probability"],
        ["能休息的全部营火", "休息和敲牌都可选"], True,
    ])
    specs.insert(1, ["价值裁剪比例", ["token/value_clip_active_fraction", "token/value_clip_outside_fraction"],
                     ["实际触发价值裁剪", "估值变化超过阈值"], True])
    specs.append(["上层高温探索触发率", ["upper/hot_trigger_rate", "upper/hot_expected_rate"],
                  ["实际用高温的比例 · 全部上层多选", "按触发函数计算的期望比例 · 同一分母"], True])
    specs.append(["满血营火敲牌概率", ["upper/full_hp_smith_base_probability", "upper/full_hp_smith_behavior_probability",
                                  "upper/full_hp_smith_choice_rate"],
                  ["模型常温概率", "本次采样温度下的概率", "实际敲牌比例 · 休息和敲牌都可选"], True])
    specs.append(["同一批满血营火的常温敲牌概率", ["upper/full_hp_smith_paired_before", "upper/full_hp_smith_paired_after"],
                  ["本轮更新前", "本轮更新后"], True])
    if "function campfirePercent(" not in html and "function plot(i,sets," in html:
        html = html.replace("function plot(i,sets,", """function campfirePercent(p) {
 const v = p * 100;
 if (!finite(p)) return '—';
 if (v === 0) return '0%';
 return (v < 0.01 ? v.toExponential(2) : Number(v.toPrecision(4)).toString()) + '%';
}
function campfireCounts(key,row) {
 const group = key.slice(0, -'policy_probability'.length);
 return '实际敲牌 ' + row[group+'chosen'].toLocaleString('zh-CN') + ' / ' +
        row[group+'decisions'].toLocaleString('zh-CN') + ' 次';
}
function plot(i,sets,""")
        html = html.replace("const nativeOnly=sets.length", """const campfire=keys[0].startsWith('upper/campfire_smith_when_') && keys.every(k=>k.endsWith('_policy_probability'));
 const showValue=(v,pct)=>campfire?campfirePercent(v):fmt(v,pct);
 const nativeOnly=sets.length""")
        html = html.replace("visible.flatMap(run=>run.rows.map(row=>({run,row,x:run.x(row)})))",
                            "visible.flatMap(run=>(campfire?run.rows.filter(r=>keys.some(k=>finite(r[k]))):run.rows).map(row=>({run,row,x:run.x(row)})))")
        html = html.replace("visible.length===1&&(keys[0].endsWith('/explained_variance')",
                            "visible.length===1&&(campfire||keys[0].endsWith('/explained_variance')")
        html = html.replace("if(run.mainline&&measured.at(-1).rollout_round", """if(campfire){
 const row=measured.at(-1);
 span.textContent+=' · 第 '+row.rollout_round+' 轮 '+campfirePercent(row[key])+' · '+campfireCounts(key,row);
}if(run.mainline&&measured.at(-1).rollout_round""")
        html = html.replace("},fmt(v,pct))", "},showValue(v,pct))")
        html = html.replace("${fmt(row?.[k],pct)}${rewardDetail(k,row)}",
                            "${showValue(row?.[k],pct)}${campfire&&finite(row?.[k])?' · '+campfireCounts(k,row):''}${rewardDetail(k,row)}")
    if "function valueClipCounts(" not in html and "function campfireCounts(" in html:
        html = html.replace("function campfireCounts(", """function valueClipCounts(key,row) {
 const count = key.replace(/_fraction$/, '_count');
 return row[count].toLocaleString('zh-CN') + ' / ' + row['token/value_clip_rows'].toLocaleString('zh-CN') + ' 次价值更新样本';
}
function campfireCounts(""")
        html = html.replace(" const showValue=(v,pct)=>campfire?", " const valueClip=keys[0].startsWith('token/value_clip_');\n const showValue=(v,pct)=>(campfire||valueClip)?")
        html = html.replace("(campfire?run.rows.filter", "((campfire||valueClip)?run.rows.filter")
        html = html.replace("&&(campfire||keys[0].endsWith", "&&(campfire||valueClip||keys[0].endsWith")
        html = html.replace("if(campfire){\n const row=measured", "if(campfire||valueClip){\n const row=measured")
        html = html.replace("+campfireCounts(key,row);", "+(valueClip?valueClipCounts(key,row):campfireCounts(key,row));")
        html = html.replace("campfire&&finite(row?.[k])?' · '+campfireCounts(k,row)",
                            "(campfire||valueClip)&&finite(row?.[k])?' · '+(valueClip?valueClipCounts(k,row):campfireCounts(k,row))")
    if "row['upper/multi_decisions']" not in html and "function campfireCounts(key,row) {" in html:
        html = html.replace("const campfire=keys[0].startsWith", "const campfire=keys[0]==='upper/hot_trigger_rate' || "
                            "keys[0]==='upper/full_hp_smith_base_probability' || keys[0].startsWith")
        html = html.replace("function campfireCounts(key,row) {", """function campfireCounts(key,row) {
 if (key.startsWith('upper/hot_')) {
   const count = key==='upper/hot_expected_rate' ? row['upper/hot_expected'].toFixed(1) : row['upper/hot_count'];
   return '高温 ' + count + ' / ' + row['upper/multi_decisions'].toLocaleString('zh-CN') + ' 次上层多选';
 }
 if (key.startsWith('upper/full_hp_smith_')) {
   return '实际敲牌 ' + row['upper/full_hp_smith_chosen'] + ' / ' + row['upper/full_hp_both_decisions'] + ' 次满血营火';
 }""")
    html = html.replace("keys[0]==='upper/full_hp_smith_base_probability' || keys[0].startsWith",
                        "keys[0].startsWith('upper/full_hp_smith_') || keys[0].startsWith")
    if 'id="smith-events"' not in html and '<section id="charts">' in html and 'function render(){if(!state)return;' in html:
        html = html.replace('<section id="charts">', """<details id="smith-events" hidden>
<summary>当前训练最近的满血高温敲牌</summary>
<div style="overflow-x:auto"><table style="width:100%;text-align:left;font-variant-numeric:tabular-nums">
<thead><tr><th>轮次</th><th>机器 / 槽</th><th>楼层</th><th>原始优势</th><th>PPO 优势</th>
<th>单步中该样本使常温概率改变</th><th>整轮更新后常温概率改变</th></tr></thead>
<tbody id="smith-events-body"></tbody></table></div></details><section id="charts">""")
        html = html.replace('function render(){if(!state)return;', """function renderSmithEvents(){
 const body=$('smith-events-body'), items=[];
 for(let i=state.rows.length-1;i>=0 && items.length<12;i--){
  const row=state.rows[i];
  for(const e of row['upper/full_hp_smith_samples']||[])if(e.hot)items.push([row.rollout_round,e]);
 }
 $('smith-events').hidden=!items.length;body.replaceChildren();
 const change=d=>(d>0?'+':'')+(100*Math.expm1(d)).toFixed(3)+'%';
 for(const [n,e] of items.slice(0,12)){
  const tr=document.createElement('tr');
  const effects=e.updates.map(u=>Number.isFinite(u.without_sample_policy) && Math.abs(u.control-u.cold_after)<0.00002
    ? change(u.cold_after-u.without_sample_policy) : '未复核');
  for(const v of [n,(e.rank+1)+' / '+e.slot,e.floor,e.raw_advantage.toFixed(3),e.advantage.toFixed(3),
                  effects.join('、'),change(e.cold_logp_after-e.cold_logp_before)]){
   const td=document.createElement('td');td.textContent=String(v);tr.append(td);
  }
  body.append(tr);
 }
}
function render(){if(!state)return;renderSmithEvents();""")
    specs = [spec for spec in specs if spec[1][0] not in html]
    if specs:
        html = html.replace(
            marker,
            "specs.splice(2,0,\n" + ",\n".join(json.dumps(s, ensure_ascii=False) for s in specs)
            + ");\n" + marker,
        )
    return v2_dashboard_html(html)


def initialise(state, config):
    references = {ref["run_id"]: ref for ref in config.get("comparisons", ())}
    mainline_ids = {name for name, ref in references.items() if ref.get("original_mainline")}
    launch_keys = ("training_start_bjt", "training_short_name")
    state.update({key: config[key] for key in launch_keys if key in config})
    for history in state.get("comparisons", ()):
        if history["run_id"] in mainline_ids:
            history.update(mainline=True, original_mainline=True)
        level = references.get(history["run_id"], {}).get("ascension")
        if level is not None:
            history["ascension"] = level
        ref = references.get(history["run_id"], {})
        history.update({key: ref[key] for key in launch_keys if key in ref})
    if config.get("ascension") is not None:
        state["ascension"] = config["ascension"]
    if config.get("training_win_goal"):
        state["training_win_goal"] = config["training_win_goal"]
    parent = config.get("token_parent")
    boundary = parent["round"] if parent else 0
    if parent and config.get("ascension", 0) != parent.get("ascension", 0):
        state["rows"] = [r for r in state["rows"] if r["rollout_round"] > boundary]
    elif parent:
        history = next(c for c in state["comparisons"] if c["run_id"] == parent["run_id"])
        prefix = [r for r in history["rows"] if r["rollout_round"] <= boundary]
        if [r["rollout_round"] for r in prefix] != list(range(parent.get("first_round", 1), boundary + 1)):
            raise ValueError("incomplete token parent history")
        state["rows"] = prefix + [r for r in state["rows"] if r["rollout_round"] > boundary]
    state.update(
        mainline=True,
        original_mainline=True,
        history_through=boundary,
        history_step=boundary * config["iteration_steps"] if boundary else 0,
        training_curve_scopes={
            "legacy_last_400": "每轮合计最近 400 个自然终局，按当轮训练机器数均分名额"
        },
        original_rank_count=len(config["ports"]),
        live_comparisons=list(config.get("live_comparisons", [])),
    )
    v2 = config.get("v2_comparison")
    if v2:
        state["live_comparisons"].append(dict(run_id=v2["run_id"], state_file=v2["state_file"],
                                              branch_round=0, branch_step=0, monitor_kind="v2",
                                              **{key: v2[key] for key in (*launch_keys, "format", "archived") if key in v2}))
        state["default_monitor_run"] = v2["run_id"]
    for row in state["rows"]:
        row["game/round_win_rate"] = ratio(
            row["game/round_completed_wins"], row["game/round_completed_games"]
        )
    weights = config.get("token_loss_weights")
    if config.get("token_loss_history"):
        with gzip.open(config["token_loss_history"], "rt", encoding="utf8") as stream:
            sources = json.load(stream)["sources"]
        for history in [*state.get("comparisons", []), state]:
            for row in history["rows"]:
                source = sources.get(row.get("training_source"))
                if source is None:
                    continue
                sums = source["rounds"].get(str(row["rollout_round"]))
                if sums is None:
                    continue
                for key, part in (("pure_rl/policy_loss", "policy_sum"), ("pure_rl/value_loss", "mse_sum")):
                    if not math.isclose(row[key], sums[part] / sums["optimizer_rows"], abs_tol=1e-12, rel_tol=1e-12):
                        raise ValueError(f"PPO history differs at {row['training_source']} round {row['rollout_round']}")
                row.update(ppo_losses(sums, source["weights"], sums["joint"]))
        if config["run_id"] in sources:
            weights = sources[config["run_id"]]["weights"]
    state["token_loss_weights"] = weights
    # An old monitor can save another round between the historical export and restart.
    # Read that tail through the usual rank cursors, including a partially received next round.
    if weights:
        first_missing = next((r["rollout_round"] for r in state["rows"]
                              if r["rollout_round"] > boundary and "pure_rl/total_loss" not in r), None)
        if first_missing is not None:
            state["token_loss_replay_from"] = first_missing
            for machine in state.get("ranks", []):
                cursor = machine.setdefault("cursor", {})
                cursor["round"] = min(cursor.get("round", 0), first_missing - 1)


def read_rank(root, name, rank, after, step_size):
    import json
    from pathlib import Path
    import shutil
    import time

    run = Path(root) / name
    folder = run / f"rank{rank}"
    info = json.loads((folder / "status.json").read_bytes())
    pid = info["pid"]
    cmd = Path(f"/proc/{pid}/cmdline")
    words = cmd.read_bytes().split(b"\0") if cmd.exists() else []
    alive = b"sts2.token_train" in words and name.encode() in words
    n = info["saved_round"]
    reports = [
        json.loads((folder / f"round-{r}.json").read_bytes())
        for r in range(after + 1, n + 1)
    ]
    disks = {
        k: dict(free=d.free, total=d.total)
        for k, d in (
            ("system", shutil.disk_usage("/")),
            ("data", shutil.disk_usage(run)),
        )
    }
    return dict(
        rank=rank,
        alive=alive,
        pid=pid,
        saved_round=n,
        step=n * step_size,
        log_mtime=info["time"],
        volumes=disks,
        age_seconds=time.time() - info["time"],
        progress=info,
        errors=[],
        token_reports=reports,
        cursor={"round": n},
        rows=[],
    )


# Keep the source paired with its imported code even across a live deployment.
RANK_READER = inspect.getsource(read_rank)


def rank_command(config, rank, cursor):
    args = (
        config["root"],
        config["run_id"],
        rank,
        max(cursor.get("round", 0), config.get("token_parent", {}).get("round", 0)),
        config["iteration_steps"],
    )
    return (
        f"{shlex.quote(config['monitor_python'])} - <<'PY_TOKEN'\n{RANK_READER}"
        f"\nimport json\nprint(json.dumps(read_rank(*{args!r})))\nPY_TOKEN\n"
    )


def ratio(a, b):
    return a / b if b else None


def ppo_losses(sums, weights, joint):
    """Each term is summed over the same successful PPO rows on all ranks and epochs."""
    rows = sums["optimizer_rows"]
    if not rows:
        return {}
    entropy = sum(sums.get("entropy_" + scope, 0.0) for scope in ("lower", "upper", "anchor"))
    objective = sums["policy_sum"] + weights["value"] * sums.get("value_loss_sum", sums["mse_sum"]) - weights["entropy"] * entropy
    values = {"pure_rl/total_loss": objective / rows}
    if joint:
        values["token/joint_total_loss"] = (objective + sums["distill_sum"]) / rows
    return values


def combine(reports, loss_weights=None):
    first = reports[0]
    n, world, name = first["round"], first["world"], first["run_id"]
    if (
        {r["rank"] for r in reports} != set(range(world))
        or len(reports) != world
        or any(r.get("ascension", 0) != first.get("ascension", 0) for r in reports)
        or any(
            (r["round"], r["run_id"], r["weight_sha256"], r["rows"], r["adam_steps"])
            != (n, name, first["weight_sha256"], first["rows"], first["adam_steps"])
            for r in reports
        )
    ):
        raise ValueError("inconsistent distributed round")
    stats, losses, ep = Counter(), Counter(), Counter()
    allocations = [None] * world
    recent, slots = [], []
    for r in reports:
        counts = r["stats"].copy()
        allocations[r["rank"]] = counts.pop("search_allocation", None)
        stats.update(counts)
        losses.update(r["train"])
        ep.update(r["endings"])
        recent.extend(r["recent"])
        slots.extend(r["latest_slots"])
    rows = world * first["rows"]
    wins = sum(x[0] for x in recent)
    games = len(recent)
    trained = losses["optimizer_rows"]
    row = dict(
        rollout_round=n,
        ascension=first.get("ascension", 0),
        global_timesteps=n * rows,
        transitions_global=rows,
        training_source=name,
        training_win_scope="legacy_last_400",
        training_games=games,
        training_wins=wins,
        training_win_rate=ratio(wins, games),
        optimizer_steps=first["adam_steps"],
        completed_full_games_global=sum(r["completed"] for r in reports),
        games_per_rollout_global=ep["count"] + stats["censored"],
    )
    if any(allocations):
        row["search_allocation_by_rank"] = allocations
    row.update(
        {
            "game/win_rate": ratio(wins, games),
            "game/floor_mean": ratio(sum(x[1] for x in recent), games),
            "game/round_completed_wins": ep["wins"],
            "game/round_completed_games": ep["count"],
            "game/round_win_rate": ratio(ep["wins"], ep["count"]),
            "game/episode_return_mean": ratio(ep["reward"], ep["count"]),
            "game/episode_return_games": ep["count"],
            "game/episode_return_sum": ep["reward"],
            "game/episode_return_source": "episode_rewards",
            "game/round_floor_mean": ratio(ep["floor"], ep["count"]),
            "sts2/truncated_games": stats["censored"],
            "sts2/slot_win_rate": ratio(sum(x[0] for x in slots), len(slots)),
            "sts2/slot_floor_mean": ratio(sum(x[1] for x in slots), len(slots)),
            "pure_rl/epochs": trained / rows,
            "pure_rl/learning_rate": first.get("learning_rate", 2.5e-5),
            "pure_rl/policy_loss": ratio(losses["policy_sum"], trained),
            "pure_rl/value_loss": ratio(losses.get("value_loss_sum", losses["mse_sum"]), trained),
            "pure_rl/approx_kl": ratio(losses["kl_sum"], trained),
            "pure_rl/clip_fraction": ratio(losses["clip_sum"], trained),
            "ppo/update_cosine/all": first["cosine"],
            "token/update_l2": first["update_l2"],
            "token/game_actions": rows,
            "token/real_transitions": stats["transitions"],
            "token/search_leaves": stats["search_leaves"],
            "token/search_transitions": stats["search_transitions"],
            "token/search_roots": stats["search_roots"],
            "token/search_boss_roots": stats["search_boss_roots"],
            "token/search_game_actions": stats["search_game_actions"],
            "token/search_decisions": stats["search_decisions"],
            "token/search_cutoffs": stats["search_cutoff"],
            "token/student_kl": ratio(losses["distill_sum"], losses.get("student_pass1_rows", losses["choices_lower"])),
            "token/student_top1": ratio(
                losses["student_matches"], losses.get("student_pass1_rows", losses["choices_lower"])
            ),
        }
    )
    radius = first.get("value_clip")
    if any(r.get("value_clip") != radius for r in reports):
        raise ValueError("inconsistent value clip thresholds")
    if radius is not None:
        if not all({"value_clip_active", "value_clip_outside", "value_loss_sum"} <= r["train"].keys() for r in reports):
            raise ValueError("incomplete value clip counts")
        active, outside = losses["value_clip_active"], losses["value_clip_outside"]
        if not 0 <= active <= outside <= trained:
            raise ValueError("invalid value clip counts")
        row.update({"token/value_clip_threshold": radius, "token/value_clip_rows": int(trained),
                    "token/value_clip_active_count": int(active), "token/value_clip_outside_count": int(outside),
                    "token/value_clip_active_fraction": ratio(active, trained),
                    "token/value_clip_outside_fraction": ratio(outside, trained),
                    "token/value_unclipped_mse": ratio(losses["mse_sum"], trained)})
    schedule = first.get("student_update")
    if any(r.get("student_update") != schedule for r in reports):
        raise ValueError("inconsistent student schedule")
    weights = first.get("ppo_loss_weights", loss_weights)
    if any(r.get("ppo_loss_weights", loss_weights) != weights for r in reports):
        raise ValueError("inconsistent PPO loss weights")
    if weights is not None:
        for report in reports:
            sums = report["train"]
            required = {"policy_sum", "mse_sum", "optimizer_rows"}
            required.update("entropy_" + s for s in ("upper", "lower", "anchor") if "choices_" + s in sums)
            if not schedule:
                required.add("distill_sum")
            if sums.get("optimizer_rows", 0) and (not required.issubset(sums) or
                    not any("entropy_" + s in sums for s in ("upper", "lower", "anchor"))):
                raise ValueError("incomplete PPO objective in rank report")
        row.update(ppo_losses(losses, weights, not schedule))
    if schedule:
        rows_per_pass = losses["student_pass1_rows"]
        batches = (rows_per_pass + schedule["batch"] - 1) // schedule["batch"]
        expected_steps = batches * schedule["epochs"]
        if any(r["train"].get("student_optimizer_steps", 0) != expected_steps for r in reports):
            raise ValueError("inconsistent student update count")
        row["token/student_optimizer_steps"] = expected_steps
        row["token/student_batch"] = schedule["batch"]
        row["token/student_epochs"] = schedule["epochs"]
        for p in range(1, schedule["epochs"] + 1):
            if any(r["train"].get(f"student_pass{p}_rows", 0) * trained !=
                   r["train"].get("choices_lower", 0) * rows for r in reports):
                raise ValueError("student pass did not cover local multi-action combat roots")
            row[f"token/student_pass{p}_rows"] = rows_per_pass
            row[f"token/student_pass{p}_kl"] = ratio(losses[f"student_pass{p}_kl_sum"], rows_per_pass)
    return_modes = {r.get("combat_return") for r in reports}
    if len(return_modes) != 1:
        raise ValueError("inconsistent combat returns within round")
    if first.get("combat_return") is not None:
        row["token/combat_return"] = first["combat_return"]
    muon_rates = {r.get("muon_learning_rate") for r in reports}
    if len(muon_rates) != 1:
        raise ValueError("inconsistent Muon learning rates within round")
    if first.get("muon_learning_rate") is not None:
        row["token/muon_learning_rate"] = first["muon_learning_rate"]
    budgets = {(r.get("normal_budget"), r.get("boss_budget")) for r in reports}
    if len(budgets) != 1 or any((normal is None) != (boss is None) for normal, boss in budgets):
        raise ValueError("inconsistent search budgets within round")
    if first.get("normal_budget") is not None:
        row["token/normal_budget"], row["token/boss_budget"] = budgets.pop()
    if all("target_decisions" in r["stats"] for r in reports):
        row["token/target_decisions"] = stats["target_decisions"]
        row["token/target_nonforced"] = stats["target_nonforced"]
    if all("search_computed_student_rows" in r["stats"] for r in reports):
        computed = stats["search_computed_student_rows"]
        shared = stats["search_shared_student_rows"]
        if computed + shared != stats["search_decisions"]:
            raise ValueError("each nonforced branch decision requires a computed or shared student score")
        row["token/search_computed_student_rows"] = computed
        row["token/search_shared_student_rows"] = shared
        row["token/search_student_reuse_rate"] = ratio(shared, computed + shared)
    if all(r["stats"].get("profile_batches", 0) for r in reports):
        stages = {
            "student": ("student_score",),
            "observe": ("prepare_and_observe_live_simulator", "gather_inputs", "decode_observation"),
            "simulate": ("apply_action_and_compact",),
            "teacher": ("teacher_prefix_and_roots", "collect_leaves", "teacher_exit_values"),
            "dispatch": ("find_identical_inputs", "queue_gathers_and_other_dispatch"),
        }
        row["token/profile_sampled_batches"] = stats["profile_batches"]
        row["token/profile_sampled_seconds"] = stats["profile_ms"] / 1000
        native = "profile_ms_native_observe_student_apply_compact" in stats
        if native:
            stages = {name: stages[name] for name in ("teacher", "dispatch")}
            stages["native_step"] = ("native_observe_student_apply_compact",)
        for name, fields in stages.items():
            row["token/profile_" + name] = ratio(sum(stats["profile_ms_" + f] for f in fields), stats["profile_ms"])
        if all("profile_student_forward_graph" in r["stats"] for r in reports):
            score_ms = stats["profile_ms_student_score"]
            forward_ms, layout_ms = stats["profile_student_forward_graph"], stats["profile_student_layout_graph"]
            row["token/profile_student_forward"] = ratio(forward_ms, score_ms)
            row["token/profile_student_layout"] = ratio(layout_ms, score_ms)
            row["token/profile_student_other"] = ratio(score_ms - forward_ms - layout_ms, score_ms)
        if native:
            fields = {k.removeprefix("profile_native_"): v for k, v in stats.items() if k.startswith("profile_native_")}
            elapsed = sum(fields.values())
            for name, value in fields.items():
                row["token/native_frame_" + name] = ratio(value, elapsed)
            for phase in ("first", "middle", "tail"):
                prefix = f"profile_frame_{phase}_"
                samples = stats[prefix + "samples"]
                if samples:
                    for key, value in stats.items():
                        if key.startswith(prefix) and key.endswith("_ms"):
                            row[f"token/native_{phase}_" + key[len(prefix):]] = value / samples
                    row[f"token/native_{phase}_input_ms"] = (
                        stats[prefix + "observation_ms"] + stats[prefix + "embedding_ms"]
                    ) / samples
        sizes = () if native else ("small", "medium", "large")
        for size in sizes:
            row["token/profile_batch_" + size] = ratio(stats[f"profile_{size}_ms"], stats["profile_ms_student_score"])
        for name in (("tokens", "actions") if sizes else ()):
            row["token/profile_" + name[:-1] + "_utilization"] = ratio(
                sum(stats[f"profile_{s}_live_{name}"] for s in sizes),
                sum(stats[f"profile_{s}_allocated_{name}"] for s in sizes))
    for act in (1, 2, 3):
        row[f"game/act_{act}_won_mean"] = ratio(
            sum(x[3] > act or x[0] for x in recent), games
        )
    for key in (
        "rollout_sec",
        "update_sec",
        "sync_sec",
        "checkpoint_sec",
        "iteration_wall_sec",
    ):
        times = sorted((r[key] for r in reports), reverse=True)
        row[key] = times[0]
        row["monitor/slowest/" + key] = times[0]
        row["monitor/second_slowest/" + key] = times[min(1, len(times) - 1)]
    row["backward_sec"] = max(r["update_sec"] - r["sync_sec"] for r in reports)
    for part in ("upper", "lower"):
        row["pure_rl/entropy_" + part] = ratio(
            losses["entropy_" + part], losses["choices_" + part]
        )
    for part in first["moments"]:
        count, y, y2, e, e2 = map(sum, zip(*(r["moments"][part] for r in reports)))
        denom = y2 - y * y / count if count else 0.0
        prefix = "pure_rl/value_pre/" + part + "/"
        row[prefix + "mse"] = ratio(e2, count)
        if part in ("combat", "upper") and count:
            row["token/advantage_std_" + part] = max(0., e2 / count - (e / count) ** 2) ** .5
        row[prefix + "explained_variance"] = (
            1 - (e2 - e * e / count) / denom if denom > 1e-12 else None
        )
    for kind in ("gold", "potion", "relic"):
        key = "reward_" + kind
        label = "upper/" + key + "_"
        for suffix, source in (
            ("resolved", "resolved"),
            ("taken", "taken"),
            ("policy_decisions", "n"),
            ("policy_probability_sum", "prob"),
        ):
            row[label + suffix] = stats[key + "_" + source]
        row[label + "pickup_rate"] = ratio(
            row[label + "taken"], row[label + "resolved"]
        )
        row[label + "policy_probability"] = ratio(
            row[label + "policy_probability_sum"], row[label + "policy_decisions"]
        )
    for kind in ("hp", "gold", "remove_potion", "clear_counter"):
        row["anchor/" + kind + "_mean_delta"] = ratio(
            stats[kind + "_delta"], stats[kind + "_count"]
        )
        row["anchor/" + kind + "_positive_rate"] = ratio(
            stats[kind + "_positive"], stats[kind + "_count"]
        )
        row["anchor/" + kind + "_count"] = stats[kind + "_count"]
    for key in ("rest", "smith", "recall", "lift", "toke", "dig", "skip"):
        p = "camp_" + key
        row["upper/campfire_" + key + "_choice_rate"] = ratio(
            stats[p + "_chosen"], stats[p + "_n"]
        )
        row["upper/campfire_" + key + "_policy_probability"] = ratio(
            stats[p + "_sum"], stats[p + "_n"]
        )
    joint = ("camp_rest_smith_n", "camp_rest_smith_sum", "camp_rest_smith_chosen")
    if all(all(key in report["stats"] for key in joint) for report in reports):
        # Smith has zero probability in rest-legal states where smith is unavailable.
        for condition, decisions in (("rest", stats["camp_rest_n"]), ("both", stats["camp_rest_smith_n"])):
            prefix = "upper/campfire_smith_when_" + condition + "_"
            row[prefix + "decisions"] = decisions
            row[prefix + "chosen"] = stats["camp_rest_smith_chosen"]
            row[prefix + "choice_rate"] = ratio(stats["camp_rest_smith_chosen"], decisions)
            row[prefix + "policy_probability"] = ratio(stats["camp_rest_smith_sum"], decisions)
    if all(report.get("upper_smooth_hot") for report in reports):
        row.update({
            "upper/multi_decisions": stats["upper_multi"],
            "upper/hot_possible": stats["upper_hot_possible"],
            "upper/hot_expected": stats["upper_hot_expected"],
            "upper/hot_count": stats["upper_hot"],
            "upper/hot_other_count": stats["upper_hot_other"],
            "upper/hot_trigger_rate": ratio(stats["upper_hot"], stats["upper_multi"]),
            "upper/hot_expected_rate": ratio(stats["upper_hot_expected"], stats["upper_multi"]),
            "upper/full_hp_both_decisions": stats["camp_full_both"],
            "upper/full_hp_smith_chosen": stats["camp_full_smith_chosen"],
            "upper/full_hp_smith_base_probability": ratio(stats["camp_full_smith_base"], stats["camp_full_both"]),
            "upper/full_hp_smith_behavior_probability": ratio(stats["camp_full_smith_behavior"], stats["camp_full_both"]),
            "upper/full_hp_smith_choice_rate": ratio(stats["camp_full_smith_chosen"], stats["camp_full_both"]),
        })
    if all("full_hp_smith_trace" in report for report in reports):
        traces = [report["full_hp_smith_trace"] for report in reports]
        n = sum(t["rows"] for t in traces)
        samples = [dict(e, rank=r["rank"]) for r,t in zip(reports, traces) for e in t["events"]]
        if n != stats["camp_full_both"] or len(samples) != stats["camp_full_smith_chosen"]:
            raise ValueError("full-HP smith trace differs from the collected decisions")
        row.update({
            "upper/full_hp_smith_paired_before": ratio(sum(t["before_sum"] for t in traces), n),
            "upper/full_hp_smith_paired_after": ratio(sum(t["after_sum"] for t in traces), n),
            "upper/full_hp_smith_mean_log_change": ratio(sum(t["log_change_sum"] for t in traces), n),
            "upper/full_hp_smith_increased_fraction": ratio(sum(t["increased"] for t in traces), n),
            "upper/full_hp_smith_samples": samples,
        })
    return row


def completed_rows(state, ranks):
    pending = state.setdefault("mainline_pending", {})
    last = state["rows"][-1]["rollout_round"] if state["rows"] else state.get("history_through", 0)
    number = state.get("token_loss_replay_from", last + 1)
    for r in ranks:
        for report in r.pop("token_reports", []):
            if (
                report["round"] >= number
                and report["run_id"] == state["run_id"]
                and report["rank"] == r["rank"]
            ):
                pending.setdefault(str(report["round"]), {})[str(r["rank"])] = report
    results = []
    while len(pending.get(str(number), {})) == state["original_rank_count"]:
        row = combine(list(pending[str(number)].values()), state.get("token_loss_weights"))
        if number <= last:
            existing = state["rows"][number - state["rows"][0]["rollout_round"]]
            if any(existing[k] != row[k] for k in ("training_source", "rollout_round", "global_timesteps")):
                raise ValueError("PPO loss replay belongs to a different round")
            existing.update({k: row[k] for k in ("pure_rl/total_loss", "token/joint_total_loss") if k in row})
            if number == last:
                state.pop("token_loss_replay_from", None)
            else:
                state["token_loss_replay_from"] = number + 1
        else:
            results.append(row)
        del pending[str(number)]
        number += 1
    return results
