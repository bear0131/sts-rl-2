const workspace = (() => {
  const groups = new Map([
    ['overview', '对局表现'], ['eval','冻结评测'], ['prediction','战斗预测'], ['inventory','在途存档'], ['decisions', '上层决策'], ['learning', '策略与价值'],
    ['search', '搜索与探针'], ['system', '速度与资源'], ['all', '全部指标']
  ]);
  const params = new URLSearchParams(location.search);
  const rawFrom = params.get('from') || '';
  const returnReportUrl = /^\/(?!\/)/.test(rawFrom) ? rawFrom : (document.body.dataset.reportHome || '');
  let group = groups.has(params.get('group')) ? params.get('group') : 'overview';
  let savedY = Number(params.get('y')) || 0;
  try {
    if (!savedY) {
      const ss = Number(sessionStorage.getItem('ws.returnScroll') || '0');
      if (ss > 0) { savedY = ss; sessionStorage.removeItem('ws.returnScroll'); }
    }
  } catch {}
  let restore = history.state?.workspace || {y: savedY};
  let cards = [], firstSync = true, fetching = false;
  const navLink = () => document.querySelector('header a[href^="/trajectories"]');

  function category([title, keys]) {
    if (['v2/rollout_block_', 'v2/rollout_pred91_', 'v2/stage2_pred91_'].some(key=>keys[0].startsWith(key))) return 'prediction';
    if (keys[0].startsWith('v2/eval_')) return 'eval';
    if (keys[0].startsWith('v2/inventory_')) return 'inventory';
    if (/耗时|速度|吞吐量|显存|用时|运行保护|实战动作与采样行/.test(title)) return 'system';
    if (/探针|搜索|预算|锚点价值/.test(title)) return 'search';
    if (/火堆|营火|敲牌|奖励领取|奖励跳过|领取|跳过/.test(title)) return 'decisions';
    if (/通关|胜率|楼层|每局|自然终局|累计结束局数/.test(title) || keys[0].startsWith('game/')) return 'overview';
    return 'learning';
  }
  function saveUrl() {
    const url = new URL(location.href);
    for (const [key,value,defaultValue] of [
      ['axis',$('axis').value,params.has('axis') || window.__wsUserPickedAxis ? null : 'absolute'], ['range',$('range').value,'0'],
      ['group',group,'overview'], ['q',$('panel-query').value,'']
    ]) {
      if (value === defaultValue) url.searchParams.delete(key);
      else url.searchParams.set(key,value);
    }
    url.searchParams.delete('y');
    if (returnReportUrl && rawFrom) url.searchParams.set('from', returnReportUrl);
    if (state) {
      url.searchParams.set('run',state.run_id);
      if (state.run_id !== comparisonContext.run_id) url.searchParams.set('compare',comparisonContext.run_id);
      else url.searchParams.delete('compare');
    }
    if (url.href !== location.href) history.replaceState(history.state,'',url);
    const urlDeck = new URL('/trajectories',url);
    urlDeck.search = url.search;
    navLink().href = urlDeck.pathname + urlDeck.search;
  }
  function remember() {
    if (firstSync) return;
    const open = [...document.querySelectorAll('details[id][open]')].map(el=>el.id);
    history.replaceState({...history.state,workspace:{y:scrollY,open,metric:$('raw-metric').value}},'');
  }
  function applyFilters() {
    const query = $('panel-query').value.toLocaleLowerCase().trim();
    for (const card of cards) {
      card.node.dataset.filtered = String(query ? !card.text.includes(query) : group !== 'all' && card.group !== group);
    }
    for (const button of $('group-list').children) {
      button.setAttribute('aria-pressed',String(!query && button.value === group));
    }
    $('group-mobile').value = group;
    $('section-title').textContent = query ? '指标搜索结果' : groups.get(group);
    for (const [id,wanted] of [['budget-block','search'],['smith-block','decisions'],['raw-block','all']]) {
      $(id).hidden = Boolean(query) || (group !== wanted && group !== 'all');
    }
  }
  function countPanels() {
    const counts = new Map();
    let visible = 0, available = 0;
    for (const card of cards) {
      if (card.node.hidden || $('charts').hidden) continue;
      available++;
      counts.set(card.group,(counts.get(card.group)||0)+1);
      if (card.node.dataset.filtered !== 'true') visible++;
    }
    for (const button of $('group-list').children) {
      button.lastElementChild.textContent = button.value==='all' ? available : counts.get(button.value)||0;
    }
    $('panel-count').textContent = visible + ' 张图表';
    $('panel-empty').hidden = visible > 0 || $('charts').hidden;
    const selected = displayRuns().filter(isSelected);
    const stage2Only = selected.length && selected.every(s=>s.rows.at(-1)?.['v2/stage2']);
    for (const [id, wanted] of [['budget-block','search'],['smith-block','decisions']]) {
      $(id).hidden = stage2Only || queryActive() || (group !== wanted && group !== 'all');
    }
    let hint = '';
    const field = group==='inventory' ? 'v2/inventory_slots' : group==='eval' ? 'v2/eval_games' : null;
    if (field && visible) {
      const latest=state.rows.findLast(row=>row[field]>0);
      if (latest) hint = '当前训练最近'+(group==='inventory'?'存档':'评测')+' R'+latest.rollout_round+' · '+
        latest[field].toLocaleString('zh-CN')+(group==='inventory'?' 局在途':' 局零搜索评测');
    }
    if (group==='prediction' && visible) {
      const latest = state.rows.findLast(r=>r['v2/rollout_block_games'] > 0);
      if (latest) {
        const f = name => latest['v2/rollout_block_'+name].toLocaleString('zh-CN');
        const pct = name => Number.isFinite(latest['v2/rollout_block_'+name]) ? (100*latest['v2/rollout_block_'+name]).toFixed(2)+'%' : '—';
        hint = '独立测试准确率（同分布新局）· R'+latest.rollout_round+'：冻结当前训练采样策略跑 '+f('games')+' 局未见新局（FP32，变化样本口径）。执行动作格挡变化 '+f('n')+
          ' 行（RAW '+f('raw_hits')+'/'+f('n')+'='+pct('raw_acc')+' · EMA '+f('ema_hits')+'/'+f('n')+'='+pct('ema_acc')+'）；未打出手牌反事实格挡变化 '+f('cf_n')+
          ' 行（RAW '+f('cf_raw_hits')+'/'+f('cf_n')+'='+pct('cf_raw_acc')+' · EMA '+f('cf_ema_hits')+'/'+f('cf_n')+'='+pct('cf_ema_acc')+'）。与下方「训练时准确率（训练批）」严格分列。';
      } else {
        hint = '独立测试准确率（同分布新局）：当前所选训练尚未测出同分布新局结果（未测），严禁用训练批或旧线数据代替。下方仅展示「训练时准确率（训练批）」。';
      }
    }
    $('section-note').textContent = !queryActive() ? hint : '';
    $('panel-empty').textContent = !queryActive() && state?.rows.at(-1)?.['v2/stage2'] && group === 'decisions'
      ? '所选范围没有奖励领取、跳过和营火选择记录。'
      : !queryActive() && state?.rows.at(-1)?.['v2/stage2'] && group === 'search'
        ? '这条训练使用零搜索，未运行资源探针。' : '当前范围没有匹配的图表。';
  }
  function queryActive() { return Boolean($('panel-query').value.trim()); }
  function legendSeries(legend, run, series, single, round) {
    let row=legend.lastElementChild;
    if (!row || row.dataset.run !== run) {
      row=document.createElement('div');
      row.className='ws-series';
      row.dataset.run=run;
      const name=document.createElement('strong');
      const recent = recentStarts.find(item=>item.label===run);
      name.textContent=(recent ? compactRunName(recent) : run)+' · R'+round;
      name.title=run;
      name.hidden=single;
      row.append(name); legend.append(row);
    }
    if ((single && round < state.rows.at(-1)?.rollout_round) ||
        (!single && !row.querySelector('strong').textContent.endsWith(' · R'+round))) {
      const stamp=document.createElement('small'); stamp.textContent='R'+round; series.append(' ',stamp);
    }
    row.append(series);
  }
  const activityLabels={running:'运行中',stopped:'已停',pending:'排队中',unknown:'待确认'};
  function timelineActivity(activity, now) {
    if (activity?.source==='archive') return 'stopped';
    const age=now-activity?.checked_at;
    return age>=-30 && age<=180 && Object.hasOwn(activityLabels,activity.state) ? activity.state : 'unknown';
  }
  function renderTimeline() {
    const rail=$('training-timeline');
    rail.hidden=!recentStarts.length;
    const signature=JSON.stringify(recentStarts.map(r=>[r.run_id,r.start,r.shortName,r.label,r.run_id===newestRunId]));
    if (rail.dataset.signature!==signature) {
      rail.dataset.signature=signature;
      rail.replaceChildren(...recentStarts.map(run=>{
        const node=document.createElement('button');
        node.type='button'; node.dataset.run=run.run_id;
        const head=document.createElement('span');head.className='ws-node-status';
        const dot=document.createElement('i');dot.setAttribute('aria-hidden','true');
        const status=document.createElement('span'); head.append(dot,status);
        const name=document.createElement('strong');name.textContent=run.shortName || run.label;
        const date=document.createElement('time');
        date.textContent=startCaption(run.start);
        node.append(head,name,date);
        if (run.run_id===newestRunId) {
          node.className='ws-latest-start';
          const badge=document.createElement('small');badge.className='ws-newest';badge.textContent='最新';
          node.append(badge);
        }
        node.onclick=()=>{
          const runs=orderedComparisonRuns(displayRuns());
          const first=runs.find(r=>r.run_id===run.run_id);
          if (!first) return;
          const rest=runs.filter(r=>isSelected(r) && r.curveKey!==first.curveKey);
          selection.set(first.curveKey,true);
          saveSelection();
          saveComparisonOrder([first.curveKey,...rest.map(r=>r.curveKey)]);
          renderSelectedRuns();
        };
        return node;
      }));
    }
    const now=Date.now()/1000;
    for (const [i,button] of [...rail.children].entries()) {
      const run=recentStarts[i], activity=run.training_activity;
      const status=timelineActivity(activity,now), label=activityLabels[status];
      button.dataset.activity=status;
      button.querySelector('.ws-node-status span').textContent=label;
      const source=activity?.source==='slurm' ? 'Slurm'+(activity.job_id?' #'+activity.job_id:'') :
        activity?.source==='ranks' ? '训练进程' : activity?.source==='archive' ? '已归档' : '';
      const stamp=activity?.checked_at ? new Date(activity.checked_at*1000).toLocaleTimeString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false}) : '';
      button.title=[run.label,label,source,stamp,'开训 '+run.start.replace('T',' ')+'（北京时间）'].filter(Boolean).join(' · ');
      button.setAttribute('aria-pressed',String(!!state?.curveKey && button.dataset.run===state.run_id));
    }
  }
  function changeGroup(value) {
    group = value;
    $('panel-query').value = '';
    applyFilters(); saveUrl();
    if (state) renderCurves();
  }
  function renderMobileHero() {
    const hero = $('ws-mobile-hero');
    if (!hero || !state) return;
    const now = Date.now() / 1000;
    const status = timelineActivity(state.training_activity, now);
    const statusText = activityLabels[status] || '待确认';
    const last = state.rows?.at(-1);
    const round = last?.rollout_round;
    const latestEmaEval = state.rows?.findLast(r => r['v2/eval_ema_games'] > 0);
    const latestEval = state.rows?.findLast(r => r['v2/eval_games'] > 0);
    const evalHw = latestEmaEval && Number.isFinite(latestEmaEval['v2/eval_ema_heart_wins_rate'])
      ? 'EMA碎心 ' + (100 * latestEmaEval['v2/eval_ema_heart_wins_rate']).toFixed(1) + '% (R' + latestEmaEval.rollout_round + ')'
      : latestEval && Number.isFinite(latestEval['v2/eval_heart_wins_rate'])
        ? '冻结碎心 ' + (100 * latestEval['v2/eval_heart_wins_rate']).toFixed(1) + '% (R' + latestEval.rollout_round + ')'
        : null;
    const trainHw = last && Number.isFinite(last.training_win_rate)
      ? '训练碎心 ' + (100 * last.training_win_rate).toFixed(1) + '%'
      : '暂无碎心';
    const act2 = latestEmaEval && Number.isFinite(latestEmaEval['v2/eval_ema_act2_clears_rate'])
      ? ' · A2 ' + (100 * latestEmaEval['v2/eval_ema_act2_clears_rate']).toFixed(1) + '%'
      : latestEval && Number.isFinite(latestEval['v2/eval_act2_clears_rate'])
        ? ' · A2 ' + (100 * latestEval['v2/eval_act2_clears_rate']).toFixed(1) + '%'
        : '';
    hero.dataset.activity = status;
    hero.querySelector('.ws-mh-name').textContent = state.shortName || state.label || state.run_id;
    hero.querySelector('.ws-mh-status span').textContent = statusText;
    hero.querySelector('.ws-mh-round').textContent = round ? 'R' + round : '等待首轮';
    hero.querySelector('.ws-mh-heart').textContent = (evalHw || trainHw) + act2;
    hero.hidden = false;
  }
  function renderHistoryCatalog() {
    const box = $('ws-history-catalog');
    const items = monitorPayload?.history_catalog;
    if (!box || !Array.isArray(items) || !items.length) return;
    const sig = JSON.stringify(items);
    if (box.dataset.signature === sig) return;
    const prevQuery = box.querySelector('.ws-cat-filter')?.value || '';
    box.dataset.signature = sig;
    const plottableCount = items.filter(x => x.plottable).length;
    box.replaceChildren();
    const head = document.createElement('div');
    head.className = 'ws-cat-head';
    const title = document.createElement('strong');
    title.textContent = '全量历史实验索引（共 ' + items.length + ' 条 · 可绘图 ' + plottableCount + ' 条 · 含独立评测/区间汇总/测速/缺口）';
    const filter = document.createElement('input');
    filter.type = 'search';
    filter.placeholder = '按实验 ID、来源或口径筛选…';
    filter.className = 'ws-cat-filter';
    filter.value = prevQuery;
    head.append(title, filter);
    const wrap = document.createElement('div');
    wrap.className = 'ws-cat-wrap';
    const table = document.createElement('table');
    table.className = 'ws-cat-table';
    table.innerHTML = '<thead><tr><th>训练 / 实验 ID</th><th>来源</th><th>轮次与缺口</th><th>独立评测 / 区间汇总 / 测速与基准</th></tr></thead><tbody></tbody>';
    const tbody = table.querySelector('tbody');
    const sourceLabels = {live:'实时', '8773':'8773逐轮', trainer:'训练器逐轮', reported_points:'日志测点'};
    const rowNodes = [];
    for (const item of items) {
      const tr = document.createElement('tr');
      const tdId = document.createElement('td');
      if (item.plottable) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'ws-cat-jump';
        btn.textContent = item.run_id;
        btn.title = '切换到 ' + (item.label || item.run_id);
        btn.onclick = () => {
          const runs = orderedComparisonRuns(displayRuns());
          const target = runs.find(r => r.run_id === item.run_id);
          if (!target) return;
          const rest = runs.filter(r => isSelected(r) && r.curveKey !== target.curveKey);
          selection.set(target.curveKey, true);
          saveSelection();
          saveComparisonOrder([target.curveKey, ...rest.map(r => r.curveKey)]);
          renderSelectedRuns();
          scrollTo({top: 0, behavior: 'smooth'});
        };
        tdId.append(btn);
      } else {
        const code = document.createElement('code');
        code.textContent = item.run_id;
        tdId.append(code);
      }
      if (item.label && item.label !== item.run_id) {
        const sub = document.createElement('div');
        sub.className = 'ws-cat-sub';
        sub.textContent = item.label;
        tdId.append(sub);
      }
      const tdSrc = document.createElement('td');
      tdSrc.textContent = (sourceLabels[item.source_kind] || item.source_kind || '归档') +
        (item.training_start_bjt ? ' · ' + item.training_start_bjt.slice(0, 10) : '');
      const tdRange = document.createElement('td');
      const rangeStr = item.first_round != null ? ('R' + item.first_round + '–R' + item.last_round + ' (' + item.rows + '点)') : (item.rows + '点');
      const gapStr = Array.isArray(item.gaps) && item.gaps.length
        ? (' · 缺口 ' + item.gaps.map(g => Array.isArray(g) && g.length === 2 ? ('R' + g[0] + '–' + g[1]) : String(g)).join(','))
        : '';
      tdRange.textContent = rangeStr + gapStr + (item.plottable ? '' : ' · 仅非逐轮摘要');
      const tdDetail = document.createElement('td');
      const parts = [];
      if (Array.isArray(item.evals) && item.evals.length) {
        parts.push(item.evals.map(e => {
          const segs = ['R' + e.round + ' ' + (e.mode || 'eval')];
          if (e.games != null) segs.push(e.games + 'g');
          if (e.avg_floor != null) segs.push('fl=' + Number(e.avg_floor).toFixed(2));
          if (e.act1_clears != null) segs.push('A1=' + e.act1_clears);
          if (e.act2_clears != null) segs.push('A2=' + e.act2_clears);
          if (e.act3_clears != null) segs.push('A3=' + e.act3_clears);
          if (e.heart_wins != null) segs.push('HW=' + e.heart_wins);
          if (e.avg_reward != null) segs.push('rew=' + Number(e.avg_reward).toFixed(4));
          return segs.join(' ');
        }).join('；'));
      } else if (item.eval_records > 0) {
        parts.push('冻结评测 ' + item.eval_records + ' 次');
      }
      if (item.base_eval && item.base_eval.games) {
        const b = item.base_eval;
        parts.push('底座零搜索(' + b.games + 'g): HW=' + b.heart_wins + ' A3=' + b.act3_clears + ' fl=' + Number(b.avg_floor).toFixed(2));
      }
      if (Array.isArray(item.windows) && item.windows.length) {
        parts.push(item.windows.map(w => {
          const wSegs = [];
          if (w.games != null) wSegs.push(w.games + '局');
          if (w.avg_floor != null) wSegs.push('fl=' + Number(w.avg_floor).toFixed(2));
          if (w.act1_clears != null) wSegs.push('A1=' + w.act1_clears);
          if (w.act2_clears != null) wSegs.push('A2=' + w.act2_clears);
          if (w.act3_clears != null) wSegs.push('A3=' + w.act3_clears);
          if (w.heart_wins != null) wSegs.push('HW=' + w.heart_wins);
          return '区间 R' + w.first_round + '–R' + w.last_round + (wSegs.length ? '(' + wSegs.join(' ') + ')' : '');
        }).join('；'));
      }
      if (Array.isArray(item.benchmarks) && item.benchmarks.length) {
        parts.push(item.benchmarks.map(b => '测速 ' + b.mode + ': ' + b.steps_per_s + ' sps / ' + b.wall_s + 's').join('；'));
      }
      if (Array.isArray(item.probes) && item.probes.length) {
        parts.push('探针记录 ' + item.probes.length + ' 项');
      }
      tdDetail.textContent = parts.length ? parts.join(' | ') : '—';
      tr.append(tdId, tdSrc, tdRange, tdDetail);
      tbody.append(tr);
      rowNodes.push({tr, text: [item.run_id, item.label, tdSrc.textContent, tdRange.textContent, tdDetail.textContent].join(' ').toLocaleLowerCase()});
    }
    const applyCatFilter = () => {
      const q = filter.value.trim().toLocaleLowerCase();
      for (const n of rowNodes) n.tr.hidden = Boolean(q && !n.text.includes(q));
    };
    filter.oninput = applyCatFilter;
    if (prevQuery) applyCatFilter();
    wrap.append(table);
    box.append(head, wrap);
  }
  function synced() {
    const label = state.label || state.run_id;
    $('workspace-title').textContent = label;
    $('run').textContent = state.run_id;
    renderMobileHero();
    renderTimeline();
    renderHistoryCatalog();
    saveUrl();
    if (!firstSync) return;
    firstSync = false;
    if (restore?.metric && $('raw-panel').open && [...$('raw-metric').options].some(o=>o.value===restore.metric)) {
      $('raw-metric').value = restore.metric;
      renderCurves();
    }
    if (restore?.y > 0) requestAnimationFrame(()=>scrollTo(0,restore.y));
  }
  function wrap(id, child) {
    const box = document.createElement('div');
    box.id = id; box.append(child); return box;
  }
  async function poll() {
    if (!document.hidden) renderTimeline();
    if (fetching || document.hidden) return;
    fetching = true;
    try { await refresh(); } finally { fetching = false; }
  }
  function start() {
    const oldHeader = document.querySelector('header');
    const links = [...oldHeader.querySelectorAll('a')];
    const shell = document.createElement('div');
    shell.className = 'ws-shell';
    shell.innerHTML = '<aside class="ws-sidebar" aria-label="训练和指标"><div class="ws-side-title">训练</div><div id="side-run"></div><div id="compare-slot"></div><div class="ws-side-title ws-group-heading">指标分组</div><div id="group-list"></div></aside>'
      + '<main class="ws-main"><div class="ws-heading"><div><h1 id="workspace-title">训练监控</h1><div id="run-slot"></div></div><div id="status-slot"></div></div>'
      + '<div id="ws-mobile-hero" class="ws-mobile-hero" hidden><div class="ws-mh-top"><strong class="ws-mh-name"></strong><span class="ws-mh-status"><i aria-hidden="true"></i><span></span></span></div><div class="ws-mh-metrics"><span class="ws-mh-round"></span><span class="ws-mh-heart"></span></div></div>'
      + '<nav id="training-timeline" aria-label="近期开训顺序，由旧到新" hidden></nav><div id="kpi-slot"></div>'
      + '<details id="machine-panel" class="ws-detail"><summary>训练机器与统计口径</summary></details>'
      + '<div class="ws-charts-head"><div><h2 id="section-title"></h2><span id="panel-count"></span></div><div class="ws-tools"><label class="ws-mobile-label">分组<select id="group-mobile"></select></label><input id="panel-query" type="search" placeholder="搜索指标…" aria-label="按指标名称或日志字段搜索"><span id="axis-slot"></span><span id="range-slot"></span></div></div>'
      + '<p id="section-note"></p><div id="plots-slot"></div><p id="panel-empty" hidden>当前范围没有匹配的图表。</p><div id="extra-slot"></div><details id="history-panel" class="ws-detail"><summary>历史数据与统计说明</summary></details></main>';
    oldHeader.after(shell);
    $('side-run').append($('monitor-run').parentElement);
    const compare = $('run-options').closest('details'); compare.id = 'compare-panel';
    $('compare-slot').append(compare);
    $('status-slot').append($('connection'));
    $('axis-slot').append($('axis').parentElement); $('range-slot').append($('range').parentElement);
    $('kpi-slot').append($('cards'));
    $('machine-panel').append($('run'),$('ranks'),$('window-trend'),$('source-note'));
    $('history-panel').append($('comparison-status'),$('notice'),wrap('ws-history-catalog',document.createElement('div')));
    $('history-panel').addEventListener('toggle',()=>{if($('history-panel').open&&state)renderComparisons();});
    $('plots-slot').append($('no-curves'),$('charts'));
    $('extra-slot').append(wrap('budget-block',$('search-budget')),wrap('smith-block',$('smith-events')),wrap('raw-block',$('raw-panel')));
    const historyDetails = [...document.querySelectorAll('body > details')].find(d=>d.querySelector('summary')?.textContent==='历史数据说明');
    historyDetails?.remove();
    oldHeader.className='ws-bar';
    oldHeader.innerHTML='<span class="ws-brand"><i aria-hidden="true"></i>尖塔训练台</span><nav aria-label="主导航"><a href="/" aria-current="page">训练曲线</a></nav>';
    const nav=oldHeader.querySelector('nav');
    if (location.port === '8773' && ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)) {
      const inbox = document.createElement('a');
      inbox.href = '/worklog#message';
      inbox.textContent = '发给 agy';
      nav.append(inbox);
    }
    if (returnReportUrl) {
      const backReport = document.createElement('a');
      backReport.href = returnReportUrl;
      backReport.textContent = '← 返回报告';
      backReport.className = 'ws-return-report';
      nav.prepend(backReport);
    }
    const isReportHost = document.body.dataset.reportSite === 'true' || Boolean(returnReportUrl);
    const deck=links.find(a=>a.getAttribute('href')==='/trajectories');
    const sim=links.find(a=>a.getAttribute('href')==='/simulator');
    deck.textContent='卡组与遗物'; nav.append(deck);
    if(sim && !isReportHost){sim.textContent='实战模拟器';nav.append(sim);}
    const log=links.find(a=>a.id==='worklog-link');
    if(log && !isReportHost){log.textContent='工作日志';nav.append(log);}
    document.body.classList.add('workspace-page');
    for (const [key,label] of groups) {
      const button=document.createElement('button');
      button.type='button'; button.value=key; button.append(label,document.createElement('span'));
      button.onclick=()=>changeGroup(key); $('group-list').append(button);
      $('group-mobile').add(new Option(label,key));
    }
    cards=specs.map((spec,i)=>({
      node:$('chart'+i).parentElement,group:category(spec),text:spec.slice(0,3).flat().join(' ').toLocaleLowerCase()
    }));
    cards[0].node.querySelector('h2').textContent='训练胜率';
    cards[1].node.querySelector('h2').textContent='训练平均楼层';
    // Place the three-act breakdown beside win rate, including on legacy runs.
    const act=cards.find(c=>c.text.includes('game/act_1_won_mean'));
    if(act) { act.node.style.order=cards[0].node.style.order; cards[0].node.after(act.node); }
    for (const id of ['axis','range']) {
      if ([...$(id).options].some(o=>o.value===params.get(id))) $(id).value=params.get(id);
      $(id).addEventListener('change',()=>{ if (id==='axis') window.__wsUserPickedAxis=true; saveUrl(); });
    }
    $('group-mobile').onchange=e=>changeGroup(e.target.value);
    $('panel-query').value=params.get('q')||'';
    $('panel-query').oninput=()=>{applyFilters();saveUrl();if(state)renderCurves();};
    $('search-budget').open=false;
    for(const id of restore?.open||[]) {const el=document.getElementById(id); if(el?.tagName==='DETAILS')el.open=true;}
    applyFilters();
    deck.addEventListener('click',()=>{
      remember();
      try { if (scrollY > 0) sessionStorage.setItem('ws.returnScroll', String(Math.round(scrollY))); } catch {}
      const url = new URL(deck.href);
      if(scrollY)url.searchParams.set('y',Math.round(scrollY));
      deck.href=url.pathname+url.search;
    });
    addEventListener('pagehide',remember);
    let width;
    new ResizeObserver(([entry])=>{
      const current=entry.contentRect.width;
      if(current!==width){width=current;if(state)renderCurves();}
    }).observe($('plots-slot'));
    document.addEventListener('visibilitychange',()=>{if(!document.hidden)poll();});
    poll();setInterval(poll,30000);
  }
  function axisTick(value, percent, span) {
    const scaled=percent ? 100*value : value;
    const delta=(percent?100:1)*span/4;
    if (!percent && Math.abs(scaled)>=10000 && delta>=1000)
      return +(scaled/1000).toFixed(1)+'k';
    if (scaled && delta<0.0001) return scaled.toExponential(1);
    const precision=Math.max(0, Math.min(6, 1-Math.floor(Math.log10(delta || 1))));
    return scaled.toLocaleString('zh-CN',{maximumFractionDigits:precision})+(percent?'%':'');
  }
  function reading(value, pct) {
    if (pct || Math.abs(value)<1) return fmt(value,pct);
    return value.toLocaleString('zh-CN',{maximumFractionDigits:Math.abs(value)>=1000?0:2});
  }
  return {start,synced,countPanels,legendSeries,axisTick,reading};
})();
