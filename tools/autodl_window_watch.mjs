// Drive a dedicated, already signed-in AutoDL window via the supported desktop
// accessibility client. The worker never reads the browser profile or login data.
import {readFile, writeFile, rename} from 'node:fs/promises';
import {join} from 'node:path';

const instance = /\b[a-z0-9]{10}-[a-f0-9]{8}\b/;
const consoleURL = 'https://autodl.com/console/instance/list';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

function parseTree(raw) {
    return raw.split('\n').flatMap(line => {
        const m = line.match(/^\s*(\d+) (.+)$/);
        return m ? [{id:Number(m[1]), text:m[2]}] : [];
    });
}
function table(rows) {
    const groups=[];
    let row;
    for (const item of rows) {
        if (/^data item \(行\)|^row /.test(item.text)) { row=[]; groups.push(row); }
        else if (row) row.push(item);
    }
    return groups;
}
const button = (items,name) => items.find(i => i.text.startsWith('button ') &&
    i.text.split(' ID:')[0].endsWith(' '+name) && !i.text.includes('(disabled'));
const label = (items,name) => items.find(i => i.text.endsWith(' '+name));

export function watcher(sky,window,folder) {
    let state, current, surface, conf;
    async function save() {
        const path=join(folder,'window-orders.json');
        await writeFile(path+'.tmp',JSON.stringify(state,null,2));
        await rename(path+'.tmp',path);
    }
    async function observe(withGeometry=false){
        const view=await sky.get_window_state({window,include_text:true,include_screenshot:withGeometry});
        window=view.window;
        current=parseTree(String(view.accessibility?.tree||view.accessibility?.document_text||''));
        const doc=current.find(i=>i.text.startsWith('document ')&&i.text.includes('https://autodl.com/'));
        surface=doc?.text.match(/Value: (https:\/\/autodl\.com\/[^\s]*)/)?.[1];
        if (!surface) throw Error('AutoDL document unavailable');
        return current;
    }
    async function click(item) {
        if(!item) throw Error('target control unavailable');
        const name=item.text;
        const ordinal=current.filter(i=>i.text===name).indexOf(item);
        await observe(true);
        item=current.filter(i=>i.text===name)[ordinal];
        if(!item)throw Error('control changed before input');
        try {await sky.click({window,element_index:item.id});}
        catch(e) {
            state.failedControl=name;
            throw e;
        }
        return observe();
    }
    async function home() {
        if (surface.startsWith(consoleURL)) return;
        const link=current.find(i=>i.text.includes('容器实例')&&/^link |^hyperlink /.test(i.text));
        if(link) {await click(link);return;}
        throw Error('missing console link');
    }
    function sourcesOnPage(){
        return table(current).map(group=>({id:group.map(x=>x.text).join(' ').match(instance)?.[0],group})).filter(r=>r.id);
    }
    async function chooseSource(source){
        const row=sourcesOnPage().find(r=>r.id===source);
        if(!row||!row.group.some(i=>i.text.endsWith(' 已关机'))) throw Error('source unavailable');
        const verified=conf.forms?.[source];
        if(verified){
            const url=new URL(verified);
            if(url.origin!=='https://autodl.com'||url.pathname!=='/cloneInstance'||url.searchParams.get('id')!==source||url.searchParams.get('copy_data_disk')!=='1')throw Error('saved clone form mismatch');
            await click(current.find(i=>i.text.startsWith('text field ')&&i.text.includes('地址和搜索栏')));
            const address=current.find(i=>i.text.startsWith('text field ')&&i.text.includes('地址和搜索栏'));
            if(!address)throw Error('browser address field unavailable');
            await sky.set_value({window,element_index:address.id,value:verified});
            await observe();
            await sky.press_key({window,key:'Return'});
            await observe();
            return;
        }
        await click(button(row.group,'更多'));
        if(!label(current,'克隆实例')) {await sleep(300);await observe();}
        await click(label(current,'克隆实例'));
        let disk=current.find(i=>/^(check box|checkbox) /.test(i.text)&&i.text.includes('数据盘'));
        if(!disk) throw Error('data disk option unavailable');
        // The URL produced by the site is checked again immediately before checkout.
        if(!/\bchecked\b|Value: (1|On|True)|已选中/i.test(disk.text)) await click(disk);
        await click(button(current,'继续'));
    }
    async function inventory(){
        const q=new URL(surface).searchParams, source=q.get('id');
        if(!conf.sources.includes(source)||q.get('copy_data_disk')!=='1'){
            await home();throw Error('clone source or disk selection changed');
        }
        const seen=current.map(i=>i.text).join('\n');
        const stock=seen.match(/RTX 5090\s*\((\d+)\s*\/\s*([1-9]\d*)\)/);
        if(!stock)throw Error('stock loading');
        state.last={at:Date.now(),idle:Number(stock[1]),total:Number(stock[2]),source};
        state.refreshes++;
        const used=new Set([...Object.values(state.orders),...state.rejected].map(o=>o.host));
        for(const group of table(current)){
            const cells=group.map(i=>i.text);
            const gpu=cells.some(s=>/RTX 5090\s+32\s*GB/.test(s));
            const free=cells.some(s=>/\(项\)\s+[1-9]\d*\s*\/\s*\d+/.test(s));
            const driver=cells.join(' ').match(/驱动\s*[：:]\s*(595\.[\d.]+)/);
            const radio=group.find(i=>/^radio button /.test(i.text));
            const host=radio?.text.match(/\b([a-z\d]{10})\b/)?.[1];
            if(!gpu||!free||!driver||!host||used.has(host)||state.orders[source])continue;
            await click(radio);
            const checkout=button(current,'创建并开机');
            const bill=current.map(i=>i.text).join(' ').match(/配置费用[：:]\s*[￥¥]\s*([\d.]+)\s*\/\s*(?:小)?时/);
            if(!checkout||!bill)continue;
            state.orders[source]={host,source,driver:driver[1],hourly:Number(bill[1]),at:Date.now(),
                before:state.existing,state:'submitting'};
            await save();
            await click(checkout);
            const result=current.map(i=>i.text).join(' ');
            if(/库存不足|无可用GPU|被.*?抢先|已被.*?租用|已抢光|GPU已被抢占/.test(result)){
                state.attempts.push({...state.orders[source],state:'sold_out'});delete state.orders[source];
            }else{
                const confirm=button(current,'确认创建')||button(current,'确定');
                if(confirm&&/确认.{0,12}(克隆|创建)|确定.{0,12}(克隆|创建)/.test(result))await click(confirm);
            }
            await save();
            return;
        }
        if(state.orders[source]||Date.now()-state.lastConsole>120000){
            await home();
        }else{
            await click(button(current,'刷新'));
        }
    }
    return async function tick(){
        if(!conf)conf=JSON.parse((await readFile(join(folder,'config.json'),'utf8')).replace(/^\uFEFF/,''));
        if(!state){
            try{state=JSON.parse(await readFile(join(folder,'window-orders.json'),'utf8'));}
            catch(e){if(e.code!=='ENOENT')throw e;state={orders:{},attempts:[],rejected:[],existing:[],refreshes:0,lastConsole:0};}
        }
        try{
            await observe();
            if(surface.startsWith(consoleURL)){
                const assets=sourcesOnPage();
                if(!assets.length)throw Error('console loading');
                for(const order of Object.values(state.orders)){
                    if(order.state!=='submitting')continue;
                    const matches=assets.filter(r=>r.id.startsWith(order.host+'-')&&!order.before.includes(r.id));
                    if(matches.length===1){order.instance=matches[0].id;order.state='identified';}
                }
                state.existing=[...new Set([...state.existing,...assets.map(r=>r.id)])];
                state.lastConsole=Date.now();
                const source=conf.sources.find(s=>!state.orders[s]);
                if(source)await chooseSource(source);
            }else if(surface.startsWith('https://autodl.com/cloneInstance?')){
                await inventory();
            }else throw Error('unexpected page');
            state.error='';
        }catch(e){state.error=String(e.message).slice(0,180);}
        state.heartbeat=Date.now();
        await save();
        return {refreshes:state.refreshes,orders:Object.keys(state.orders).length,
            idle:state.last?.idle,error:state.error,at:state.heartbeat};
    };
}
