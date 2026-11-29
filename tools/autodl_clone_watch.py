"""Watch the visible AutoDL clone table. Use a dedicated browser profile.

Only the four configured source instances may be cloned. The source instance
list and disk selections are read again for each clone. A pending or ambiguous
order is persisted before submitting so restarting cannot submit it twice.
"""
import argparse
import json
import os
import shlex
from urllib.parse import urlparse, parse_qs
import re
import time
from pathlib import Path

from playwright.sync_api import sync_playwright
from autodl_peer_probe import gpu, probe


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def compact(text):
    return " ".join(text.split())


def text(node):
    return compact(node.inner_text(timeout=7000))


def row_offer(row):
    cells = [compact(s) for s in row.get_by_role("cell").all_inner_texts()]
    if len(cells) != 8 or not re.fullmatch(r"RTX 5090\s+32\s*GB", cells[1], re.I):
        return None
    free = re.fullmatch(r"(\d+)\s*/\s*(\d+)", cells[2])
    driver = re.search(r"驱动\s*[：:]\s*(595\.\d+(?:\.\d+)+)", cells[6])
    prices = re.findall(r"[￥¥]\s*(\d+(?:\.\d+)?)\s*/\s*时", cells[7])
    if not (free and driver and prices and int(free[1]) > 0):
        return None
    return dict(host=cells[0].split()[0], free=int(free[1]), driver=driver[1], price=float(prices[0]))


def inventory(page):
    # Element UI renders headers in a separate table. Anchor on the rendered
    # host rows themselves instead of relying on the table ancestry.
    page.get_by_text("驱动/CUDA", exact=True).first.wait_for(timeout=18000)
    gpu = page.get_by_text(re.compile(r"^RTX 5090\s*[（(]\s*\d+\s*/\s*\d+\s*[）)]")).last
    gpu.wait_for(timeout=12000)
    stock = re.search(r"[(（]\s*(\d+)\s*/\s*(\d+)", text(gpu))
    if not stock:
        raise RuntimeError("页面未返回 RTX 5090 库存")
    idle, total = map(int, stock.groups())
    if not total:
        raise RuntimeError("库存表尚未加载")
    candidates, seen = [], set()
    if idle:
        while True:
            rows = page.get_by_role("row").filter(has_text="RTX 5090")
            rows.first.wait_for(timeout=12000)
            signature = text(rows.first)
            if signature in seen:
                raise RuntimeError("主机列表翻页没有前进")
            seen.add(signature)
            for row in rows.all():
                offer = row_offer(row)
                if offer:
                    candidates.append(offer)
            nxt = page.locator("button.btn-next:visible")
            if not nxt.count() or not nxt.is_enabled():
                break
            nxt.click()
            rows.first.get_by_text(signature.split()[0], exact=False).wait_for(state="hidden", timeout=8000)
    return idle, total, candidates


def source_dialog(page, source):
    page.goto("https://autodl.com/console/instance/list", wait_until="domcontentloaded")
    row = page.get_by_role("row").filter(has_text=source)
    row.wait_for(timeout=15000)
    if "关机" not in text(row):
        raise RuntimeError("源实例状态发生变化")
    row.get_by_role("button", name="更多").click()
    page.get_by_role("listitem").filter(has_text="克隆实例").click()
    dialog = page.get_by_role("dialog", name="克隆实例")
    disk = dialog.get_by_role("checkbox", name="数据盘")
    if not disk.is_checked():
        dialog.get_by_text("数据盘", exact=True).click()
    if not disk.is_checked() or not dialog.get_by_role("checkbox", name="系统盘").is_checked():
        raise RuntimeError("系统盘或数据盘未勾选")
    before = set(page.context.pages)
    dialog.get_by_role("button", name="继续").click()
    until = time.monotonic()+18
    while time.monotonic() < until:
        tabs = [page, *(p for p in page.context.pages if p not in before)]
        clone = next((p for p in tabs if urlparse(p.url).path=="/cloneInstance"), None)
        if clone:
            page = clone
            break
        page.wait_for_timeout(200)
    query = parse_qs(urlparse(page.url).query)
    if query.get("id") != [source] or query.get("copy_data_disk") != ["1"]:
        raise RuntimeError("克隆页未绑定指定源实例和数据盘")
    return page


def inspect_clone(page, host, source, cap):
    rows = page.get_by_role("row").filter(has_text=host)
    if rows.count() != 1:
        return None
    offer = row_offer(rows)
    if not offer or offer["host"] != host or offer["price"] > cap:
        return None
    rows.click()
    submit = page.get_by_role("button", name="创建并开机")
    body = text(page.locator("body"))
    price = re.search(r"配置费用\s*[：:]\s*[￥¥]\s*(\d+(?:\.\d+)?)\s*/\s*(?:时|小时)", body)
    if (not price or float(price[1]) > cap or not submit.is_enabled()
            or not re.search(r"以实例\s*[：:]\s*"+re.escape(source), body)):
        return None
    return offer


def find_card(page, host):
    while True:
        rows = page.get_by_role("row").filter(has_text=host)
        if rows.count():
            return True
        nxt = page.locator("button.btn-next:visible")
        if not nxt.count() or not nxt.is_enabled():
            return False
        first = page.get_by_role("row").filter(has_text="RTX 5090").first
        previous = text(first).split()[0]
        nxt.click()
        first.get_by_text(previous, exact=False).wait_for(state="hidden", timeout=8000)


INSTANCE = re.compile(r"\b[a-z0-9]{10}-[a-f0-9]{8}\b")
CONSOLE = "https://autodl.com/console/instance/list"


def instance_rows(page):
    """Capture the full console, including later pages, before attributing an order."""
    page.goto(CONSOLE, wait_until="domcontentloaded")
    listing = {}
    page.get_by_role("row").filter(has_text=INSTANCE).first.wait_for(timeout=15000)
    while True:
        rows = page.get_by_role("row").filter(has_text=INSTANCE)
        first = INSTANCE.search(text(rows.first))[0]
        for row in rows.all():
            value = text(row)
            ident = INSTANCE.search(value)[0]
            if ident in listing:
                raise RuntimeError("实例列表翻页重复")
            listing[ident] = value
        nxt = page.locator("button.btn-next:visible")
        if not nxt.count() or not nxt.is_enabled():
            return listing
        nxt.click()
        rows.filter(has_text=first).wait_for(state="hidden", timeout=10000)


def locate_instance(page, ident):
    page.goto(CONSOLE, wait_until="domcontentloaded")
    rows = page.get_by_role("row").filter(has_text=INSTANCE)
    rows.first.wait_for(timeout=15000)
    while True:
        row = rows.filter(has_text=ident)
        if row.count() == 1:
            return row
        nxt = page.locator("button.btn-next:visible")
        if not nxt.count() or not nxt.is_enabled():
            raise RuntimeError("控制台没有该实例")
        previous = INSTANCE.search(text(rows.first))[0]
        nxt.click()
        rows.filter(has_text=previous).wait_for(state="hidden", timeout=10000)


SSH_COMMAND = re.compile(r"ssh\s+-p\s+(\d{1,5})\s+([a-z_][\w-]*)@([a-zA-Z0-9.-]+)")


def endpoint(page, ident):
    row = locate_instance(page, ident)
    if "运行中" not in text(row):
        return None
    command = SSH_COMMAND.search(text(row))
    if not command:
        copy = row.get_by_text(re.compile(r"^(复制)?(SSH登录指令|SSH指令|登录指令|复制SSH指令)$"))
        if copy.count() != 1:
            raise RuntimeError("未能在新实例行唯一定位 SSH 登录指令")
        # Read only the result of this explicit Copy command in our dedicated
        # browser. Using a blank field inside our page avoids OS clipboard access.
        copy.click()
        url = urlparse(page.url)
        if url.hostname not in {"autodl.com", "www.autodl.com"}:
            raise RuntimeError("登录指令来源不是 AutoDL")
        page.context.grant_permissions(["clipboard-read"], origin=f"{url.scheme}://{url.netloc}")
        command = SSH_COMMAND.fullmatch(page.evaluate("navigator.clipboard.readText()").strip())
    if not command or not 0 < int(command[1]) < 65536 or not command[3].endswith((".seetacloud.com",".autodl.com")):
        raise RuntimeError("无法识别该实例的 AutoDL SSH 指令")
    return dict(port=int(command[1]), user=command[2], host=command[3])


def reconcile(page, order):
    seen = instance_rows(page)
    matches = [ident for ident in seen if ident.startswith(order["host"]+"-")
               and ident not in order["before"]]
    if len(matches) == 1:
        order.update(instance=matches[0], state="identified")
    elif matches:
        raise RuntimeError("同一物理机出现多个新实例，订单归属待核对")
    # No receipt and no matching new instance is ambiguous. Preserve this
    # transaction across restarts. Explicit sold-out rejections are handled at checkout.


def checkout(page, order):
    submit = page.get_by_role("button",name="创建并开机",exact=True)
    submit.click()
    for _ in range(30):
        if urlparse(page.url).path.startswith("/console"):
            return
        notices = page.locator(".el-message:visible, .el-message-box:visible, [role=alert]:visible")
        message = " ".join(notices.all_inner_texts())
        if re.search(r"库存不足|无可用GPU|已被.*租用|已抢光|没有空闲",message):
            order["state"]="sold_out"
            return
        if re.search(r"余额不足|余额.*充值",message):
            order["state"]="insufficient_balance"
            return
        confirmation = page.locator(".el-dialog:visible, .el-message-box:visible").filter(
            has_text=re.compile(r"(确认|确定).{0,15}(创建|开机|克隆)|(创建|克隆)实例"))
        if confirmation.count()==1:
            confirm=confirmation.get_by_role("button",name=re.compile(r"^(确认|确定|确认创建|确认并开机)$"))
            if confirm.count()==1 and confirm.is_enabled():
                confirm.click()
                return
        page.wait_for_timeout(250)


def stop_clone(page, order, sources):
    ident = order["instance"]
    if ident in sources or ident in order["before"] or ident.split("-")[0]!=order["host"]:
        raise RuntimeError("拒绝关闭无法归属本订单的实例")
    row = locate_instance(page, ident)
    if "已关机" in text(row):
        order["state"]="stopped"
        return
    if "运行中" not in text(row):
        return
    row.get_by_role("button", name="关机", exact=True).click()
    dialog = page.locator(".el-dialog:visible, .el-message-box:visible").filter(has_text="关机")
    confirm = dialog.get_by_role("button", name=re.compile(r"^(确定|确认|关机|确认关机|确定关机)$"))
    if confirm.count()==1:
        confirm.click()


def admit(page, folder, conf, ledger):
    from subprocess import CalledProcessError, TimeoutExpired
    cfg=json.loads(Path(conf["ssh_config"]).read_bytes())
    known=(folder/"known_hosts").as_posix()
    links=ledger["links"]
    ready=[]
    for source, order in ledger["active"].items():
        phase=order["state"]
        if phase=="submitting":
            reconcile(page,order)
            return
        if phase=="stopping":
            stop_clone(page,order,conf["sources"])
            return
        if phase in {"sold_out","stopped"}:
            ledger["history"].append(dict(source=source,**order))
            del ledger["active"][source]
            return
        if phase=="identified":
            peer=order.get("peer") or endpoint(page,order["instance"])
            if peer:
                order["peer"]=peer
                try:
                    info=gpu(peer,cfg["ssh_key"],known)
                except (CalledProcessError, TimeoutExpired, OSError):
                    order["probe_status"]="waiting_ssh"
                    continue
                order.update(hardware=info,state="ready" if info["matches"] else "stopping")
        if order["state"]=="ready":
            ready.append(order)
    for a in ready:
        for other in ready:
            if a is other:
                continue
            edge=a["instance"]+">"+other["instance"]
            route=links.get(edge,{})
            if "up_mib_s" in route or time.time()<route.get("retry_after",0):
                continue
            try:
                links[edge]=probe(a["peer"],other["peer"],cfg,known)
            except (CalledProcessError, TimeoutExpired, OSError, RuntimeError, ValueError, TimeoutError) as exc:
                failures=route.get("failures",0)+1
                links[edge]=dict(failures=failures,error=type(exc).__name__,retry_after=time.time()+60)
            return
    # Prefer a later replacement only after the other candidates have
    # demonstrated working links to one another. Keep SSH startup issues distinct.
    for later in sorted(ready,key=lambda o:o["time"],reverse=True):
        peers=[o for o in ready if o is not later]
        if not peers:
            continue
        for earlier in peers:
            pair=[links.get(x["instance"]+">"+y["instance"],{}) for x,y in
                  [(later,earlier),(earlier,later)]]
            if any(p.get("failures",0)>=3 for p in pair) and later["time"]>earlier["time"]:
                rest_ok=all("up_mib_s" in links.get(x["instance"]+">"+y["instance"],{})
                            for x in peers for y in peers if x is not y)
                if rest_ok and all(p.get("failures",0)>=3 or "up_mib_s" in p for p in pair):
                    later["state"]="stopping"
                    return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    folder = args.directory.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    import msvcrt
    lock = (folder / "worker.lock").open("a+b")
    if lock.tell() == 0:
        lock.write(b"1"); lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    conf = json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
    sources = conf["sources"]
    if len(sources) != 4 or len(set(sources)) != 4:
        raise ValueError("必须指定四个独立源实例")
    ledger_path = folder/"orders.json"
    ledger = json.loads(ledger_path.read_bytes()) if ledger_path.exists() else dict(active={},history=[],links={})
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(str(folder/"profile"), executable_path=conf["browser"],
                        headless=conf.get("headless", True), args=["--disable-dev-shm-usage"])
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        public = ctx.new_page()
        public.goto(conf["watch_url"],wait_until="domcontentloaded")
        last_check = 0
        while True:
            at = time.time()
            state = dict(pid=os.getpid(), checked=at, orders=len(ledger["active"]))
            try:
                conf = json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
                if "/login" in public.url:
                    public.bring_to_front()
                    state.update(state="login_required",sign_in=True)
                    save(folder/"stock.json",state)
                    public.wait_for_timeout(12000)
                    continue
                if at-last_check>conf.get("interval",30):
                    public.goto(conf["watch_url"], wait_until="domcontentloaded", timeout=20000)
                    last_check=at
                if "/login" in public.url:
                    continue
                if ledger["active"]:
                    admit(page,folder,conf,ledger)
                    save(ledger_path,ledger)
                active=ledger["active"]
                confirmed=sum(o["state"]=="ready" for o in active.values())
                complete_links=sum("up_mib_s" in ledger["links"].get(a.get("instance","")+">"+b.get("instance",""),{})
                                   for a in active.values() for b in active.values() if a is not b)
                if confirmed==4 and complete_links==12:
                    state.update(state="qualified",machines=4,ordered_pairs=12)
                    save(folder/"stock.json",state)
                    return
                idle, total, offers = inventory(public)
                state.update(state="inventory", idle=idle, total=total, candidates=offers,
                             machines=confirmed,ordered_pairs=complete_links)
                limit=conf.get("max_hourly")
                cap=float("inf") if limit is None else float(limit)
                if offers and conf.get("commission") and len(active)<4 and not any(
                        o["state"] in {"submitting","insufficient_balance"} for o in active.values()):
                    source = next(s for s in sources if s not in active)
                    used = {o["host"] for o in active.values()} | {o["host"] for o in ledger["history"]
                                                                  if o["state"]=="stopped"}
                    for item in offers:
                        if item["host"] in used or item["price"]>cap:
                            continue
                        before=list(instance_rows(page))
                        if source not in before:
                            raise RuntimeError("目标源实例不在已登录账户中")
                        clone=source_dialog(page,source)
                        if not find_card(clone,item["host"]) or not inspect_clone(clone,item["host"],source,cap):
                            if clone is not page:
                                clone.close()
                            continue
                        active[source] = dict(state="submitting",time=time.time(),before=before,**item)
                        save(ledger_path,ledger)
                        checkout(clone,active[source])
                        save(ledger_path,ledger)
                        if clone is not page:
                            clone.close()
                        state["state"]="order_submitted"
                        break
            except Exception as e:
                state.update(state="waiting_page", error=type(e).__name__, detail=str(e).splitlines()[0][:150])
                state["sign_in"]="/login" in public.url or "/login" in page.url
            save(ledger_path,ledger)
            save(folder/"stock.json",state)
            time.sleep(max(12,conf.get("interval",30)))

if __name__ == "__main__":
    main()
