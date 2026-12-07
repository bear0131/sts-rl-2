const deckFields = {rank:'rank',floor:'act',result:'status',sort:'sort',search:'search'};
let deckFiltersRestored = false;
function safeInventoryImage(src) {
  if (typeof src !== 'string' || !src) return null;
  if (/^\/trajectory-assets\/[a-f0-9]{64}\.png$/.test(src)) return src;
  if (/^data:image\/svg\+xml;charset=utf-8,/.test(src)) {
    let decoded = src;
    try { decoded = decodeURIComponent(src.slice('data:image/svg+xml;charset=utf-8,'.length)); } catch { return null; }
    if (/<script|foreignObject|javascript:|on[a-z]+\s*=/i.test(decoded)) return null;
    return src;
  }
  return null;
}
function cleanItemName(name, id) {
  const raw = String(name || id || '');
  return raw.replace(/^(?:Card|Relic)#/, '').replace(/_R$/, '');
}
function fallbackArtHTML(kind, name) {
  const glyph = kind === 'relics' ? '✦' : '⚔';
  return `<div class="placeholder" aria-label="${escapeHTML(name)}">${glyph}</div>`;
}
tile = function(kind, id, upgrade = 0, copies = 1) {
  const asset = item(kind, id), relic = kind === 'relics';
  const cleanName = cleanItemName(asset.name, id), name = escapeHTML(cleanName);
  const src = safeInventoryImage(asset.image);
  const image = src
    ? `<img src="${escapeHTML(src)}" alt="${name}" loading="lazy" decoding="async" width="${relic ? 66 : 82}" height="${relic ? 48 : 59}" onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'placeholder',textContent:'${relic ? '✦' : '⚔'}'}))">`
    : fallbackArtHTML(kind, cleanName);
  return `<div class="tile ${relic ? 'relic' : ''} ${upgrade ? 'upgraded' : ''}" data-kind="${escapeHTML(asset.kind || asset.tier || '')}" title="${name}${upgrade ? ' +' + upgrade : ''} · ${escapeHTML(id)}${copies > 1 ? ' ×' + copies : ''}">${image}${upgrade ? `<span class="upgrade">+${upgrade}</span>` : ''}${copies > 1 ? `<span class="copies">×${copies}</span>` : ''}<span class="name">${name}</span></div>`;
};
function restoreDeckFilters() {
  if (deckFiltersRestored) return;
  const query = new URLSearchParams(location.search);
  for (const [id,key] of Object.entries(deckFields)) {
    const value = query.get(key), el = $(id);
    if (value !== null && (!el.options || [...el.options].some(o=>o.value===value))) el.value=value;
  }
  deckFiltersRestored=true;
}
for (const [id,key] of Object.entries(deckFields)) {
  const el=$(id);
  el.addEventListener(id==='search'?'input':'change',()=>{
    const url=new URL(location.href);
    if (el.value && !(id==='sort' && el.value==='slot')) url.searchParams.set(key,el.value);
    else url.searchParams.delete(key);
    history.replaceState(history.state,'',url);
  });
}
const deckHeader=document.querySelector('header'), back=$('back-curves');
const curParams=new URL(location.href).searchParams;
const backUrl=new URL(back.href);
for (const key of ['compare','from','y']) {
  const val=curParams.get(key);
  if (val) backUrl.searchParams.set(key,val);
}
back.href=backUrl.pathname+backUrl.search;
document.body.classList.add('inventory-page');
const intro=document.createElement('div');
intro.className='inventory-intro';
intro.innerHTML='<h1>卡组与遗物</h1>';
intro.append($('run'));
deckHeader.after(intro);
deckHeader.className='ws-bar';
const isReportHost=document.body.dataset.reportSite==='true'||Boolean(curParams.get('from'));
deckHeader.innerHTML='<span class="ws-brand"><i aria-hidden="true"></i>尖塔训练台</span><nav aria-label="主导航"><a href="/trajectories" aria-current="page">卡组与遗物</a>'
  +(isReportHost?'':'<a href="/simulator">实战模拟器</a><a href="/worklog">工作日志</a>')+'</nav>';
const deckNav=deckHeader.querySelector('nav');
deckNav.firstElementChild.href=location.href;
deckNav.firstElementChild.onclick=e=>{if(!e.ctrlKey&&!e.metaKey&&!e.shiftKey&&!e.altKey)e.preventDefault();};
back.textContent='← 训练曲线';
back.setAttribute('aria-label','返回训练曲线');
deckNav.prepend(back);
back.addEventListener('click',event=>{
  if(event.button!==0||event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
  // A direct link (or a new tab) uses the ordinary URL. In the same tab
  // traverse past any inventory snapshot switches to the originating chart entry.
  const nav=window.navigation;
  if(!nav)return;
  const view=new URL(back.href).searchParams;
  for(let i=nav.currentEntry.index-1;i>=0;i--){
    const entry=nav.entries()[i];
    if(!entry?.url)break;
    const url=new URL(entry.url);
    if(url.origin!==location.origin)break;
    if(['/trajectories','/trajectories.html'].includes(url.pathname))continue;
    if(['/','/training.html'].includes(url.pathname)&&
       ['run','compare','axis','range','group','q'].every(key=>url.searchParams.get(key)===view.get(key))){
      event.preventDefault();
      nav.traverseTo(entry.key).finished.catch(()=>location.assign(back.href));
    }
    break;
  }
});
