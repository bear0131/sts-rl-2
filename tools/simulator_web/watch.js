"use strict";
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
const svg = (tag, attrs) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};
const phases = {combat:"战斗", anchor:"领奖前锚点", map:"选择路线", combat_reward:"战斗奖励",
  card_select:"选择卡牌", rest:"休息处", event:"事件", chest:"宝箱", boss_relic:"首领遗物", shop:"商店", terminal:"终局", neow:"涅奥"};
const rooms = {MONSTER:"普通战斗", ELITE:"精英战斗", BOSS:"首领战斗", EVENT:"事件", REST:"休息处",
  SHOP:"商店", TREASURE:"宝箱", CHEST:"宝箱", NEOW:"涅奥", MAP:"地图", NONE:"未进入房间",
  MONSTER_ELITE:"精英战斗", MONSTER_BOSS:"首领战斗", TERMINAL:"终局", INVALID:"起点"};
const ends = {death:"战败", anchor:"战斗出口", cutoff:"深度截断"};
const camp = {rest:"休息", smith:"升级", recall:"回忆", lift:"举重", toke:"移除卡牌", dig:"挖掘"};
const intents = {ATTACK:"攻击", ATTACK_BUFF:"攻击并强化", ATTACK_DEBUFF:"攻击并施加负面效果", ATTACK_DEFEND:"攻击并格挡", BUFF:"强化", DEBUFF:"施加负面效果", STRONG_DEBUFF:"施加强力负面效果", DEFEND:"格挡", DEFEND_BUFF:"格挡并强化", UNKNOWN:"未知", SLEEP:"睡眠", ESCAPE:"逃离", STUN:"眩晕"};
const pct = v => (100 * v).toFixed(2) + "%";
const val = v => v == null ? "—" : v.toFixed(6);
let catalog = {}, latest = {}, data = null, mainNodes = [], paths = [], world = 0, branch = null;
let busy = false, auto = false, timer = null, page = 0, worldBusy = false, generation = 0;
let pickedCard = null;
const pageSize = 36;
const key = "sts-simulator-game-v1";
const nameOf = (group, id) => catalog[group]?.[id]?.name || id || "—";
const cardId = c => c?.id ?? c?.[0];
const cardName = c => nameOf("cards", cardId(c)) + ((c?.up ?? c?.[1]) ? "+" : "");
const roomOf = code => rooms[code] || phases[String(code).toLowerCase()] || code || "—";
function summaryText(b) {
  return "第 " + b.act + " 幕 · " + b.floor + " 层\n生命 " + b.hp + " / " + b.max_hp +
    "　金币 " + b.gold + "\n房间　" + roomOf(b.room);
}
function tooltip(node, text) {
  const t = $("tooltip");
  const show = (x, y) => {
    t.textContent = text; t.hidden = false;
    t.style.left = Math.max(4, Math.min(x+13, innerWidth-t.offsetWidth-6)) + "px";
    t.style.top = Math.max(4, Math.min(y+16, innerHeight-t.offsetHeight-6)) + "px";
  };
  node.setAttribute("aria-label", node.getAttribute("aria-label") + "，" + text.replaceAll("\n","，"));
  node.onpointerenter = node.onpointermove = e => show(e.clientX,e.clientY);
  node.onfocus = () => {const r=node.getBoundingClientRect(); show(r.right,r.bottom);};
  node.onpointerleave = node.onblur = () => {t.hidden=true;};
}
function label(action, b) {
  const [verb,i,j] = action || [];
  const opt = b.options || {};
  const target = j == null ? "" : " → " + (j+1) + "号 " + nameOf("monsters",b.monsters?.[j]?.id);
  switch(verb) {
    case "end": return "结束回合";
    case "target": return "选择目标 · " + (i+1) + "号 " + nameOf("monsters", b.monsters?.[i]?.id);
    case "anchor": return "结算战斗奖励";
    case "play": return "手牌 " + (i+1) + " · " + cardName(b.hand?.[i]) + target;
    case "potion": case "use_potion": return "使用 " + nameOf("potions",b.potions?.[i]) + target;
    case "pick": {const c=opt.select?.candidates?.[i];return c && !c.card ? "跳过选择" : "选择 "+(i+1)+" · "+cardName(c?.card || opt.cards?.[i]);}
    case "multi": return "选中手牌 " + (i+1) + " · " + cardName(b.hand?.[i]);
    case "confirm": return "确认已选卡牌";
    case "map": { const entry = (opt.nodes||[]).find(n => n[0]===i); return "前往第 " + (i+1) + " 列" + (entry ? " · " + roomOf(entry[1]) : ""); }
    case "neow": { const o=opt.neow?.[i]; return "涅奥选项 " + (i+1) + (o ? " · "+o.bonus+(o.drawback ? " / "+o.drawback : "") : ""); }
    case "event": return "事件选项 " + (i+1);
    case "claim": return "领取" + ({gold:"金币", potion:"药水", relic:"遗物", key:"钥匙"}[i] || i);
    case "reward_card": case "select": return "选择 " + cardName(opt.cards?.[i]);
    case "skip_cards": return "跳过选牌";
    case "campfire": return camp[i] || i;
    case "chest": return i ? "打开宝箱" : "离开宝箱";
    case "boss_relic": return "选择 " + nameOf("relics",opt.relics?.[i] || opt.boss_relics?.[i] || ("第 "+(i+1)+" 件遗物"));
    case "shop_buy": return "购买" + ({card:"卡牌",relic:"遗物",potion:"药水"}[i] || i) + " " + (j+1);
    case "shop_remove": return "移除一张牌";
    case "shop_proceed": return "离开商店";
    case "proceed": return "继续前进";
    case "text": return i;
    default: return (action || []).join(" · ");
  }
}
function tell(message, bad=false) {$("status").textContent=message; $("status").classList.toggle("bad",bad);}
function stopAuto() {auto=false; clearTimeout(timer); controls();}
function controls() {
  const atTip = data && !branch && data.state.index===data.tip;
  $("new").disabled=busy || !latest.round;
  const canAdvance = data && (branch ? branch.step+1<paths[branch.path].nodes.length : !atTip || !data.state.done);
  $("step").disabled=busy || !canAdvance;
  $("step").textContent=branch ? "沿搜索链下一步" : data && !atTip ? "沿主线下一步" : "模型走一步";
  $("auto").disabled=!auto && (busy || !atTip || data?.state.done);
  $("auto").textContent=auto ? "暂停自动出牌" : "自动出牌";
  $("prev").disabled=busy || !data || (!branch && data.state.index===0);
  $("live").disabled=busy || !data || atTip;
  $("older").disabled=!data || page===0; $("newer").disabled=!data || (page+1)*pageSize>data.tip;
  $("world").disabled=busy || worldBusy;
  document.querySelectorAll("[data-action]").forEach(b=>{b.disabled=busy||!atTip||auto;});
}
async function api(msg) {
  const r=await fetch("/api/simulator",{method:"POST",headers:{"Content-Type":"application/json","X-Simulator":"1"},
    body:JSON.stringify(msg),cache:"no-store"});
  const v=await r.json();
  if (!r.ok) { const e=new Error(v.error || "请求失败"); e.status=r.status; throw e; }
  return v;
}
function actionDescriptor(id, b) {
  if(id===0) return ["end"];
  if(b.pending_target && id<=5) return ["target",id-1];
  if(id<91){const base=id<61?1:61;const offset=id-base;return [base===1?"play":"potion",Math.floor(offset/6),offset%6===5?null:offset%6];}
  if(id<187) return ["pick",id-91];
  if(id<197) return ["multi",id-187];
  return ["confirm"];
}
function cardTile(card, slot, board) {
  const item=catalog.cards?.[cardId(card)]||{}, n=el("button",null,"vector-card game-card "+(item.kind||""));
  n.type="button";n.dataset.slot=slot;
  const effect=(item.effect||"").replace(/([0-9X]+)\/([0-9X]+)/g,(_m,l,r)=>card.up?r:l);
  const cost=card.cost??item.cost?.[card.up?1:0];
  n.title=cardName(card)+(effect?"\n"+effect:"");n.setAttribute("aria-label","手牌 "+(slot+1)+" · "+n.title);
  n.append(el("span",cardName(card),"card-name-band"));
  if(item.image){const img=el("img");img.src=item.image;img.alt="";n.append(img);}
  n.append(el("span",effect||("手牌 "+(slot+1)),"card-effect-box"));
  if(cost!=null)n.append(el("span",cost===-1?"X":cost<0?"—":String(cost),"card-cost"));
  n.addEventListener("click",()=>{
    if(!data||busy||branch||auto||data.state.index!==data.tip)return;
    const moves=data.state.decision.actions.filter(a=>a.label[0]==="play"&&a.label[1]===slot);
    if(moves.length===1){step(moves[0].id);return;}
    if(moves.length){pickedCard=slot;drawBoard();tell("已选 "+cardName(card)+"，点击战场上亮起的敌人选择目标。");}
  });
  n.classList.toggle("chosen",(!branch && slot===pickedCard) || (board.pending_target?.[0]==="play" && board.pending_target[1]===slot));
  return n;
}
function powersText(powers) {
  return Object.entries(powers||{}).filter(([,v])=>v!==0).map(([k,v])=>nameOf("powers",k)+" "+v).join(" · ");
}
function intentLabel(m) {
  if(m.base_damage>0)return "攻击 "+(m.adjusted_damage??m.base_damage)+(m.hits>1?" × "+m.hits:"");
  if(intents[m.intent])return intents[m.intent];
  const move=String(m.move||"").toUpperCase();
  if(/DEFEND|PROTECT|BLOCK/.test(move))return "防御意图";
  if(/DEBUFF|WEAK|LICK|SPIT_WEB/.test(move))return "弱化意图";
  if(/SLEEP|STUN/.test(move))return "休眠意图";
  if(/BUFF|GROW|RITUAL|BELLOW/.test(move))return "强化意图";
  return "技能意图";
}
function resourceBar(caption, amount, maximum, cls) {
  const r=el("div",null,"resource-block "+cls),meta=el("div");
  meta.append(el("span",caption),el("b",maximum==null?String(amount):amount+" / "+maximum));
  const track=el("div",null,"resource-track"), fill=el("i");
  fill.style.width=Math.max(0,Math.min(100,100*amount/Math.max(1,maximum??20)))+"%";
  track.append(fill);r.append(meta,track);return r;
}
function drawBattle(b, panel) {
  // The original Watch arena uses separate energy, player, enemy, hand and pile layers.
  const stage=el("div",null,"watch-arena");stage.setAttribute("aria-label","模拟战斗场景");
  const hud=el("div",null,"run-hud");hud.append(el("span","第 "+b.turn+" 回合"),el("span",b.gold+" 金币"),el("span",(b.deck?.length||0)+" 张牌"));stage.append(hud);
  if(b.pending_target){const [verb,i]=b.pending_target;hud.append(el("strong","选择"+(verb==="play"?cardName(b.hand[i]):nameOf("potions",b.potions[i]))+"的目标"));}
  const field=el("div",null,"combat-field"), avatar=el("div",null,"player-avatar");
  const orb=el("div",null,"energy-orb");orb.append(el("strong",String(b.player.energy)),el("span","能量"));
  const core=el("div",null,"player-core");
  core.append(el("div","战","player-figure"),el("strong","铁甲战士"),resourceBar("生命",b.hp,b.max_hp,"hp-resource"),
    resourceBar("格挡",b.player.block,null,"block-resource"),el("small",powersText(b.player.powers),"power-row"));
  avatar.append(orb,core);field.append(avatar);
  const monsters=el("div",null,"monsters");monsters.setAttribute("aria-label","敌人");
  (b.monsters||[]).forEach((m,i)=>{
    if(m.gone)return;
    const n=el("div",null,"monster"), intent=el("div",intentLabel(m),"intent");
    intent.title=m.move||intent.textContent;
    n.dataset.slot=i;
    n.append(intent,el("div",String(i+1),"monster-figure"),el("strong",nameOf("monsters",m.id),"monster-name"),
      resourceBar("生命",m.hp,m.max_hp,"hp-resource"),el("small","格挡 "+m.block,"monster-stats"),el("small",powersText(m.powers),"power-row"));
    const move=data.state.decision.actions?.find(a=>a.label[0]==="target" ? a.label[1]===i :
      pickedCard!=null && a.label[0]==="play" && a.label[1]===pickedCard && a.label[2]===i);
    if(move&&!branch&&!busy&&data.state.index===data.tip){n.classList.add("target");n.tabIndex=0;n.setAttribute("role","button");n.setAttribute("aria-label","对 "+nameOf("monsters",m.id)+" 出牌");
      n.onclick=()=>step(move.id);n.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();step(move.id);}};}
    monsters.append(n);
  });
  field.append(monsters);stage.append(field);
  const cards=el("div",null,"battle-hand");cards.setAttribute("aria-label","当前手牌");(b.hand||[]).forEach((c,i)=>cards.append(cardTile(c,i,b)));stage.append(cards);
  if(b.piles)stage.append(el("div","抽牌 "+b.piles.draw+"　弃牌 "+b.piles.discard+"　消耗 "+b.piles.exhaust,"piles"));
  panel.append(stage);
}
function drawBag(b) {
  const box=$("bag");box.replaceChildren();
  const counts=new Map();for(const c of b.deck||[]){const name=cardName(c);counts.set(name,(counts.get(name)||0)+1);}
  const groups=[["卡组",Array.from(counts,([name,n])=>[name+" ×"+n])],
    ["遗物",(b.relics||[]).map((r,i)=>[nameOf("relics",r)+(b.relic_counters?.[i]>=0?" · "+b.relic_counters[i]:""),catalog.relics?.[r]?.image])],
    ["药水",(b.potions||[]).map((p,i)=>["槽 "+(i+1)+" · "+(p && !["EMPTY","Potion Slot","INVALID"].includes(p)?nameOf("potions",p):"空")])]];
  for(const [title,items] of groups){box.append(el("h3",title));const line=el("div",null,"chips");
    for(const [text,image] of items){const chip=el("span",null,"chip");if(image){const img=el("img");img.alt="";img.src=image;chip.append(img);}chip.append(document.createTextNode(text));line.append(chip);}
    if(!items.length) line.append(el("small","无"));box.append(line);}
}
function drawMap(b) {
  const box=$("runMap");box.replaceChildren();const nodes=data.map||[];if(!nodes.length){box.textContent="当前幕暂无地图";return;}
  const graph=svg("svg",{viewBox:"0 0 320 340",role:"img","aria-label":"当前幕路线地图"});
  const xy=(x,y)=>[25+x*44,320-y*20];
  const route=new Set(mainNodes.slice(0,data.state.index+1).filter(n=>n.act===b.act).map(n=>(n.position||[]).join(",")));
  for(const n of nodes){const [x,y]=xy(n.x,n.y);for(const child of n.children||[]){const [x2,y2]=xy(child,n.y+1);graph.append(svg("line",{x1:x,y1:y,x2:x2,y2:y2,stroke:"#46586a"}));}}
  const signs={MONSTER:"战",ELITE:"精",BOSS:"首",EVENT:"?",REST:"休",SHOP:"商",TREASURE:"宝"};
  for(const n of nodes){const [x,y]=xy(n.x,n.y),k=n.x+","+n.y,active=k===(b.position||[]).join(",");
    const g=svg("g",{}),title=svg("title",{});title.textContent=roomOf(n.room)+" · 第 "+(n.x+1)+" 列";g.append(title,svg("circle",{cx:x,cy:y,r:8,fill:active?"#416e73":route.has(k)?"#30525b":"#24303e",stroke:active?"#fff0be":"#506578"}));
    const t=svg("text",{x,y:y+4,"text-anchor":"middle"});t.textContent=signs[n.room]||n.symbol||"·";g.append(t);graph.append(g);}
  box.append(graph);
}
function drawBoard() {
  const s=data.state, b=branch ? paths[branch.path].nodes[branch.step].board : s.board;
  const tip=!branch && s.index===data.tip, phase=b.room==="NEOW" ? "涅奥" : phases[b.phase]||b.phase;
  $("location").textContent=branch ? "主线 "+s.index+" · 搜索世界 "+(world+1)+" · 链内第 "+(branch.step+1)+" 步" : "实战主线 · 第 "+s.index+" 步"+(tip?" · 末端":"");
  $("phase").textContent=(!branch && s.done) ? "本局结束" : phase;
  $("floor").textContent="第 "+b.act+" 幕 · "+b.floor+" 层 · "+roomOf(b.room);
  const stats=$("stats");stats.replaceChildren();for(const [k,v] of [["生命",b.hp+" / "+b.max_hp],["金币",b.gold],["能量",b.player?.energy],["格挡",b.player?.block],["回合",b.turn]]){
    if(v!=null){const n=el("span",k);n.append(el("b",String(v)));stats.append(n);}}
  const arena=$("arena");arena.replaceChildren();stats.hidden=!!b.player;
  if(b.player)drawBattle(b,arena);
  if(b.reward||b.options?.event) arena.append(el("div",b.reward||b.options.event,"room-detail"));
  drawBag(b);drawMap(b);drawScores();controls();
}
function drawScores() {
  const s=data.state, d=s.decision, box=$("scores");box.replaceChildren();
  $("actionTitle").textContent=branch ? "搜索链动作" : "动作与搜索";$("value").textContent="";
  if(branch){const p=paths[branch.path], k=branch.step, node=p.nodes[k];
    const prev=k?p.nodes[k-1].board:s.board;
    const descriptor=k?actionDescriptor(node.action, prev):d.actions.find(a=>a.id===p.action)?.label;
    box.append(el("p","走到本节点的动作　"+label(descriptor,prev)));
    box.append(el("p","该链共 "+p.nodes.length+" 步 · "+ends[p.end]+" · 叶估值 "+val(p.leaf_value),"hint"));
    const a=d.actions.find(a=>a.id===p.action);if(a) box.append(el("p","根动作汇总　Q "+val(a.q)+" · "+a.visits+" 次访问","hint"));return;}
  if(!d.actions){box.append(el("p","这局已经结束，可点击历史节点复盘。","empty"));return;}
  $("value").textContent="局面 V "+val(d.value);
  const best=Math.max(...d.actions.filter(a=>a.q!=null).map(a=>a.q));
  const info=d.visits ? "满预算 "+d.visits+" 个叶 · "+d.worlds+" 个配对世界" : "本节点没有搜索叶";
  box.append(el("p",info,"hint"));
  const wrap=el("div",null,"table-wrap"),t=el("table"),head=el("tr");
  for(const name of ["合法动作","搜索均值 Q","访问","搜索前","实战概率","手动出牌"]) head.append(el("th",name));
  const th=el("thead");th.append(head);t.append(th);const body=el("tbody");
  for(const a of d.actions.slice().sort((a,b)=>b.policy-a.policy || a.id-b.id)){
    const row=el("tr",null,a.id===d.sampled?"sampled":"");const title=el("td",label(a.label,s.board));
    if(a.id===d.sampled)title.append(el("span","采样","mark"));if(data.taken===a.id)title.append(el("span","实走","mark"));
    row.append(title,el("td",val(a.q),a.q!=null&&a.q===best?"best":""),el("td",String(a.visits)),el("td",pct(a.prior)),el("td",pct(a.policy)));
    const cell=el("td"),b=el("button","执行");b.dataset.action=a.id;b.onclick=()=>step(a.id);cell.append(b);row.append(cell);body.append(row);}
  t.append(body);wrap.append(t);box.append(wrap,el("p","Q 为同一根动作各搜索叶的平均估值。实战按教师读入搜索结果后的概率采样。","hint"));
}
function drawTree(scroll=false) {
  $("tooltip").hidden=true;const graph=$("graph");graph.replaceChildren();const edges=svg("svg",{class:"links","aria-hidden":"true"});graph.append(edges);
  const x=30, gap=52, first=page*pageSize, end=Math.min(mainNodes.length,first+pageSize);
  let y=29, previous=null, width=0, selected=null;
  const line=(d,c)=>edges.append(svg("path",{d,class:c}));
  const caption=(text,x,y,cls="")=>{const n=el("span",text,"graph-caption "+cls);n.style.left=x+"px";n.style.top=y+"px";graph.append(n);};
  function node(px,py,txt,cls,desc,b,click,active) {
    const n=el("button",txt,"node "+cls+(active?" current":""));n.style.left=px+"px";n.style.top=py+"px";
    n.setAttribute("aria-label",desc);tooltip(n,desc+"\n"+summaryText(b));n.onclick=()=>{if(!busy)click();};
    graph.append(n);if(active) selected=n;
  }
  for(let i=first;i<end;i++){
    const m=mainNodes[i],open=i===data.state.index,expanded=open&&paths.length>0;
    if(previous!=null)line("M "+x+" "+previous+" V "+y,"main-line");
    node(x,y,String(i),"","主线第 "+i+" 步",m,()=>jump(i),open&&!branch);
    caption(m.floor+" 层 · "+roomOf(m.room)+(m.worlds?"　"+m.worlds+" 个搜索世界":""),x+20,y-12);
    previous=y;
    if(expanded){
      paths.forEach((p,k)=>{
        const py=y+47+k*53, bx=112, ex=bx+(p.nodes.length-1)*gap, a=data.state.decision.actions.find(a=>a.id===p.action);
        line("M "+(x+9)+" "+(y+4)+" Q "+(x+28)+" "+py+" "+(bx-13)+" "+py+" H "+ex,"branch-line");
        if(a)caption(label(a.label,data.state.board)+" · Q "+val(a.q),bx-12,py-29,"branch-caption");
        p.nodes.forEach((n,j)=>{
          const before=j?p.nodes[j-1].board:data.state.board;
          const move=j?actionDescriptor(n.action,before):a?.label;
          node(bx+j*gap,py,String(j+1),"branch","搜索世界 "+(world+1)+" · 第 "+(j+1)+" 步 · "+label(move,before),n.board,()=>selectBranch(k,j),branch?.path===k&&branch?.step===j);
        });
        caption(ends[p.end]+" · 叶 "+val(p.leaf_value),ex+16,py-10,"branch-caption");
        width=Math.max(width,ex+240);
      });
      y+=paths.length*53+32;
    }
    y+=48;
  }
  graph.style.width=Math.max(width,$("treeScroll").clientWidth-2)+"px";graph.style.height=y+"px";
  edges.setAttribute("width","100%");edges.setAttribute("height",y);
  if(scroll&&selected)selected.scrollIntoView({block:"nearest",inline:"nearest"});
  controls();
}
function selectBranch(k,j){stopAuto();pickedCard=null;branch={path:k,step:j};drawTree();drawBoard();tell("正在查看搜索分支 · 主线停在第 "+data.tip+" 步");}
async function loadWorld(number) {
  const stamp=++generation, source=data; worldBusy=true;world=number;branch=null;paths=[];
  $("world").value=number;drawTree();drawBoard();
  try{const r=await api({op:"world",game:source.game,index:source.state.index,world:number});
    if(stamp!==generation)return;paths=r.paths;drawTree(); }
  catch(e){if(stamp===generation) tell(e.message,true);}
  finally{if(stamp===generation){worldBusy=false;controls();}}
}
function accept(res) {
  generation++;worldBusy=false;branch=null;pickedCard=null;paths=[];world=0;
  if(!data||data.game!==res.game)mainNodes=[];
  for(const n of res.tree)mainNodes[n.index]=n;
  data=res;page=Math.floor(res.state.index/pageSize);
  sessionStorage.setItem(key,res.game);
  $("version").textContent="本局第 "+res.round+" 轮 · 种子 "+res.seed;
  $("version").title=res.run+"\nSHA-256 "+res.digest;
  $("worldPicker").hidden=!res.state.decision.worlds;
  $("world").replaceChildren();
  for(let i=0;i<(res.state.decision.worlds||0);i++)$("world").append(new Option((i+1)+" / "+res.state.decision.worlds,i));
  drawTree(true);drawBoard();
  tell(res.state.done?"本局已结束，可以回看所有节点。":"主线第 "+res.tip+" 步 · 权重第 "+res.round+" 轮");
  if(res.state.decision.worlds)loadWorld(0);
}
async function run(msg,message) {
  if(busy)return false;busy=true;++generation;worldBusy=false;controls();tell(message);
  try{const r=await api(msg);accept(r);return true;}
  catch(e){stopAuto();tell(e.message,true);if(e.status===410) {sessionStorage.removeItem(key);data=null;mainNodes=[];} return false;}
  finally{busy=false;controls();}
}
async function step(action) {
  if(!data||branch||data.state.done||data.state.index!==data.tip)return;
  const msg={op:"step",game:data.game,index:data.tip,after:data.tip};if(action!=null)msg.action=action;
  const ok=await run(msg,"正在执行动作并计算后继局面的策略与搜索…");
  if(auto&&ok&&!data.state.done)timer=setTimeout(()=>step(),800);else if(auto)stopAuto();
}
function jump(index){stopAuto();if(!data||busy)return;
  if(index===data.state.index){branch=null;drawTree(true);drawBoard();tell("正在查看主线第 "+index+" 步 · 主线末端第 "+data.tip+" 步");return;}
  run({op:"view",game:data.game,index,after:data.tip},"正在读取第 "+index+" 步的局面…");}
$("newForm").onsubmit=e=>{e.preventDefault();if(busy)return;stopAuto();const msg={op:"new"};
  if(data)msg.game=data.game;const seed=$("seed").value.trim();if(seed!==""){const n=Number(seed);
    if(!/^\d+$/.test(seed)||n>4294967295){tell("种子范围为 0 至 4294967295",true);return;}msg.seed=n;}
  run(msg,"正在读取四卡最新共同存档并开局…");};
$("step").onclick=()=>{if(branch)selectBranch(branch.path,branch.step+1);else if(data.state.index<data.tip)jump(data.state.index+1);else step();};
$("auto").onclick=()=>{if(auto){stopAuto();return;}auto=true;controls();step();};
$("prev").onclick=()=>{if(branch){if(branch.step)selectBranch(branch.path,branch.step-1);else jump(data.state.index);}else jump(data.state.index-1);};
$("live").onclick=()=>jump(data.tip);$("older").onclick=()=>{page--;drawTree();$("treeScroll").scrollTop=0;};
$("newer").onclick=()=>{page++;drawTree();$("treeScroll").scrollTop=0;};$("world").onchange=()=>{stopAuto();loadWorld(Number($("world").value));};
document.addEventListener("visibilitychange",()=>{if(document.hidden)stopAuto();});
async function init(){
  const load=async(url)=>{const r=await fetch(url,{cache:"no-store"});if(!r.ok)throw Error("监控连接失败");return r.json();};
  try{latest=await load("/api/simulator");$("version").textContent=latest.round?"最新共同存档 · 第 "+latest.round+" 轮":"等待共同存档";controls();
    catalog=await load("/simulator/catalog.json");
    const saved=sessionStorage.getItem(key);if(saved)await run({op:"view",game:saved},"正在恢复本局…");
  }catch(e){tell(e.message,true);}
}
init();
