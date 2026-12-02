const workspace = (() => {
  const groups = new Map([
    ['overview', '对局表现'], ['decisions', '上层决策'], ['learning', '策略与价值'],
    ['search', '搜索与探针'], ['system', '速度与资源'], ['all', '全部指标']
  ]);
  const params = new URLSearchParams(location.search);
  let group = groups.has(params.get('group')) ? params.get('group') : 'overview';
  let restore = history.state?.workspace || {y: Number(params.get('y')) || 0};
  let cards = [], firstSync = true, fetching = false;
  const navLink = () => document.querySelector('header a[href^="/trajectories"]');

  function category([title, keys]) {
    if (/耗时|速度|显存|用时|运行保护|实战动作与采样行/.test(title)) return 'system';
    if (/探针|搜索|预算|锚点价值/.test(title)) return 'search';
    if (/火堆|营火|敲牌|奖励领取|奖励跳过|领取|跳过/.test(title)) return 'decisions';
    if (/通关|胜率|楼层|每局|自然终局/.test(title) || keys[0].startsWith('game/')) return 'overview';
    return 'learning';
  }
  function saveUrl() {
    const url = new URL(location.href);
    for (const [key,value,defaultValue] of [
      ['axis',$('axis').value,'absolute'], ['range',$('range').value,'0'],
      ['group',group,'overview'], ['q',$('panel-query').value,'']
    ]) {
      if (value === defaultValue) url.searchParams.delete(key);
      else url.searchParams.set(key,value);
    }
    url.searchParams.delete('y');
    if (state) url.searchParams.set('run',state.run_id);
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
  }
  function legendSeries(legend, run, series) {
    let row=legend.lastElementChild;
    if (!row || row.dataset.run !== run) {
      row=document.createElement('div');
      row.className='ws-series';
      row.dataset.run=run;
      const name=document.createElement('strong');
      name.textContent=run;
      row.append(name); legend.append(row);
    }
    row.append(series);
  }
  function changeGroup(value) {
    group = value;
    $('panel-query').value = '';
    applyFilters(); saveUrl();
    if (state) renderCurves();
  }
  function synced() {
    const label = state.label || state.run_id;
    $('workspace-title').textContent = label;
    $('run').textContent = state.run_id;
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
      + '<main class="ws-main"><div class="ws-heading"><div><h1 id="workspace-title">训练监控</h1><div id="run-slot"></div></div><div id="status-slot"></div></div><div id="kpi-slot"></div>'
      + '<details id="machine-panel" class="ws-detail"><summary>训练机器与统计口径</summary></details>'
      + '<div class="ws-charts-head"><div><h2 id="section-title"></h2><span id="panel-count"></span></div><div class="ws-tools"><label class="ws-mobile-label">分组<select id="group-mobile"></select></label><input id="panel-query" type="search" placeholder="搜索指标…" aria-label="按指标名称或日志字段搜索"><span id="axis-slot"></span><span id="range-slot"></span></div></div>'
      + '<div id="plots-slot"></div><p id="panel-empty" hidden>没有匹配的图表。可以换个指标名称，或切换训练。</p><div id="extra-slot"></div><details id="history-panel" class="ws-detail"><summary>历史数据与统计说明</summary></details></main>';
    oldHeader.after(shell);
    $('side-run').append($('monitor-run').parentElement);
    const compare = $('run-options').closest('details'); compare.id = 'compare-panel';
    $('compare-slot').append(compare);
    $('run-slot').append($('run')); $('status-slot').append($('connection'));
    $('axis-slot').append($('axis').parentElement); $('range-slot').append($('range').parentElement);
    $('kpi-slot').append($('cards'));
    $('machine-panel').append($('ranks'),$('window-trend'),$('source-note'));
    $('history-panel').append($('comparison-status'),$('notice'));
    $('plots-slot').append($('no-curves'),$('charts'));
    $('extra-slot').append(wrap('budget-block',$('search-budget')),wrap('smith-block',$('smith-events')),wrap('raw-block',$('raw-panel')));
    const historyDetails = [...document.querySelectorAll('body > details')].find(d=>d.querySelector('summary')?.textContent==='历史数据说明');
    historyDetails?.remove();
    oldHeader.className='ws-bar';
    oldHeader.innerHTML='<span class="ws-brand"><i aria-hidden="true"></i>尖塔训练台</span><nav aria-label="主导航"><a href="/" aria-current="page">训练曲线</a></nav>';
    const nav=oldHeader.querySelector('nav');
    const deck=links.find(a=>a.getAttribute('href')==='/trajectories');
    const sim=links.find(a=>a.getAttribute('href')==='/simulator');
    deck.textContent='卡组与遗物'; nav.append(deck);
    if(sim){sim.textContent='实战模拟器';nav.append(sim);}
    const log=links.find(a=>a.id==='worklog-link'); log.textContent='工作日志';nav.append(log);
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
    // Place the three-act breakdown beside win rate, including on legacy runs.
    const act=cards.find(c=>c.text.includes('game/act_1_won_mean'));
    if(act) { act.node.style.order=cards[0].node.style.order; cards[0].node.after(act.node); }
    for (const id of ['axis','range']) {
      if ([...$(id).options].some(o=>o.value===params.get(id))) $(id).value=params.get(id);
      $(id).addEventListener('change',saveUrl);
    }
    $('group-mobile').onchange=e=>changeGroup(e.target.value);
    $('panel-query').value=params.get('q')||'';
    $('panel-query').oninput=()=>{applyFilters();saveUrl();if(state)renderCurves();};
    $('search-budget').open=false;
    for(const id of restore?.open||[]) {const el=document.getElementById(id); if(el?.tagName==='DETAILS')el.open=true;}
    applyFilters();
    deck.addEventListener('click',()=>{
      remember();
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
  return {start,synced,countPanels,legendSeries};
})();
