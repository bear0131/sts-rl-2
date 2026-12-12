"""Serve same-round V2 inventories with explicit coverage and retain the latest complete snapshot."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from html import escape
import io
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tempfile
import time
from urllib.parse import parse_qs, urlencode, urlsplit
import zipfile

if __package__:
    from .token_trajectories import rank_ssh, write_json
    from .v2_monitor import comparison_connection
else:
    from token_trajectories import rank_ssh, write_json
    from v2_monitor import comparison_connection


def fetch(config, rank, number):
    ref = config["v2_comparison"]
    path = PurePosixPath(ref["root"], ref["run_id"], f"rank{rank}", "inventories", f"round-{number}.json")
    remote = shlex.join(["gzip", "-c", "--", str(path)])
    call = subprocess.run([*rank_ssh(config, rank), remote], capture_output=True, timeout=20, check=True)
    return json.loads(gzip.decompress(call.stdout))


def merge(bundles, state, number, expected_ranks=None):
    row = next(r for r in reversed(state["rows"]) if r["rollout_round"] == number)
    if expected_ranks is None:
        expected_ranks = [r["rank"] for r in state["ranks"]]
    if sorted(b["rank"] for b in bundles) != sorted(expected_ranks):
        raise ValueError("missing inventory rank")
    expected = (state["run_id"], number, row["v2/weight_sha256"], row["ascension"])
    result = []
    for bundle in bundles:
        if bundle["schema_version"] != 1 or tuple(bundle[k] for k in ("run_id", "round", "weight_sha256", "ascension")) != expected:
            raise ValueError("inventory does not match the training receipt")
        live, ended = set(), set()
        for game in bundle["rows"]:
            slots = ended if game["terminal"] else live
            slot = game["slot"]
            if not 0 <= slot < bundle["slots"] or slot in slots or not isinstance(game["seed"], str):
                raise ValueError("invalid or duplicate trajectory slot")
            if not isinstance(game["relics"], list) or not isinstance(game["deck"], list):
                raise ValueError("missing inventory")
            slots.add(slot)
            result.append(dict(game, rank=bundle["rank"]))
        if len(live) != bundle["slots"] or not live:
            raise ValueError("incomplete live inventories")
    return result


def fill_relic_images(jar_path, directory, relics):
    """Some relic classes refer indirectly to art named after their canonical ID."""
    missing = [identity for identity, item in relics.items() if not item["image"]]
    if not missing:
        return
    from PIL import Image, ImageOps

    def key(name):
        return re.sub("[^a-z0-9]", "", name.lower())

    with zipfile.ZipFile(jar_path) as archive:
        folders = {"images/largeRelics": {}, "images/relics": {}}
        for name in archive.namelist():
            member = PurePosixPath(name)
            index = folders.get(str(member.parent))
            if index is not None and member.suffix == ".png":
                index.setdefault(key(member.stem), []).append(name)
        for identity in missing:
            matches = folders["images/largeRelics"].get(key(identity)) or folders["images/relics"].get(key(identity), [])
            if len(matches) != 1:
                continue
            raw = archive.read(matches[0])
            filename = hashlib.sha256(raw + b"relicsthumbnail-v1").hexdigest() + ".png"
            target = Path(directory) / filename
            if not target.exists():
                with Image.open(io.BytesIO(raw)) as source:
                    art = source.convert("RGBA")
                bounds = art.getchannel("A").getbbox()
                if bounds:
                    art = art.crop(bounds)
                art = ImageOps.contain(art, (112, 112), Image.Resampling.LANCZOS)
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
                    tmp = Path(output.name)
                try:
                    art.save(tmp, format="PNG")
                    tmp.replace(target)
                finally:
                    tmp.unlink(missing_ok=True)
            relics[identity]["image"] = "/trajectory-assets/" + filename


RELIC_CATALOG_VERSION = 2


def canonical_relics(identities, english):
    """Training receipts can use the English display name instead of the game's lookup key."""
    def normalized(name):
        return re.sub("[^a-z0-9]", "", name.lower())

    aliases = {}
    for key, item in english.items():
        for name in (key, item["NAME"]):
            aliases.setdefault(normalized(name), set()).add(key)
    result = {}
    for identity in identities:
        matches = aliases.get(normalized(identity), set())
        result[identity] = next(iter(matches)) if identity not in english and len(matches) == 1 else identity
    return result


def build_inventory_catalog(jar, directory, rows):
    from apps.trajectory_assets import build_catalog

    cards = {card[0] for row in rows for card in row["deck"]}
    relics = {key for row in rows for key in row["relics"]}
    with zipfile.ZipFile(jar) as archive:
        english = json.loads(archive.read("localization/eng/relics.json").decode("utf-8-sig"))
    keys = canonical_relics(relics, english)
    # Ghostly is the game's card ID for Apparition, whose portrait uses its display name.
    art_cards = cards | ({"Apparition"} if "Ghostly" in cards else set())
    sample = dict(deck=[(key, 0) for key in sorted(art_cards)], relics=sorted(set(keys.values())))
    result = build_catalog(jar, directory, [sample])
    if "Ghostly" in cards and not result["cards"]["Ghostly"]["image"]:
        result["cards"]["Ghostly"]["image"] = result["cards"]["Apparition"]["image"]
    result["cards"] = {card: result["cards"][card] for card in cards}
    fill_relic_images(jar, directory, result["relics"])
    result["relics"] = {identity: result["relics"][key] for identity, key in keys.items()}
    result["relic_art_version"] = RELIC_CATALOG_VERSION
    return result


def catalog(settings, rows, previous):
    cards = {id_ for row in rows for id_, _ in row["deck"]}
    relics = {id_ for row in rows for id_ in row["relics"]}
    missing_cards = cards.difference(previous.get("cards", {}))
    if "Ghostly" in previous.get("cards", {}) and not previous["cards"]["Ghostly"].get("image"):
        missing_cards.add("Ghostly")
    missing_relics = relics.difference(previous.get("relics", {}))
    if previous.get("relic_art_version") != RELIC_CATALOG_VERSION:
        # Re-resolve even entries with a thumbnail: an old direct filename could
        # select obsolete art (e.g. an egg) as well as cache a missing image.
        missing_relics.update(previous.get("relics", {}))
    if not missing_cards and not missing_relics:
        return previous
    # The existing image worker provides the local game archive, Pillow and the shared content-addressed assets.
    sample = dict(deck=[(k, 0) for k in sorted(missing_cards)], relics=sorted(missing_relics))
    args = [settings["game_jar"], str(Path(settings["directory"]) / "assets"), [sample]]
    reply = subprocess.run([settings.get("python", sys.executable), str(Path(__file__).resolve()), "--catalog"],
                           input=json.dumps(args).encode(), capture_output=True, timeout=90, check=True)
    new = json.loads(reply.stdout)
    return {**previous, "cards": previous.get("cards", {}) | new["cards"],
            "relics": previous.get("relics", {}) | new["relics"], "relic_art_version": new["relic_art_version"]}


def collect(config, state, path, previous, reader=fetch, artwork=catalog, *, complete_path=None):
    ranks = state["ranks"]
    if not ranks or not state["rows"]:
        return previous
    prior_round = previous.get("rollout_round", 0)
    last_round = state["rows"][-1]["rollout_round"]
    candidates = {}
    for rank in ranks:
        if not rank.get("connection_error"):
            for n in rank.get("inventory_rounds", []):
                if prior_round <= n <= last_round:
                    candidates.setdefault(n, set()).add(rank["rank"])
    prior_count = len(previous.get("present_ranks", ranks))
    eligible = [(len(ids), n) for n, ids in candidates.items() if complete_path is not None or len(ids) == len(ranks)]
    if not eligible:
        return previous
    count, number = max(eligible)  # Prefer the best available same-round coverage, then the newest round.
    if number == prior_round and count <= prior_count:
        return previous
    present = sorted(candidates[number])
    connection = comparison_connection(config)
    with ThreadPoolExecutor(len(present)) as pool:
        bundles = list(pool.map(lambda rank: reader(connection, rank, number), present))
    rows = merge(bundles, state, number, present)
    complete = len(present) == len(ranks)
    last_complete = previous.get("last_complete_round", prior_round or None)
    step = next(r["global_timesteps"] for r in reversed(state["rows"]) if r["rollout_round"] == number)
    data = dict(schema_version=2, run_id=state["run_id"], label=f"A{state['ascension']} · {state['label']}",
                kind="v2_training_inventories", rollout_round=number, global_step=step,
                present_ranks=present, total_ranks=len(ranks), complete=complete,
                last_complete_round=number if complete else last_complete,
                captured_at=min(b["captured_at"] for b in bundles), updated_at=time.time(), rows=rows,
                catalog=artwork(config["trajectories"], rows, previous.get("catalog", {})))
    if complete_path is not None and complete:
        write_json(complete_path, data)
    write_json(path, data)
    return data


def handle(handler, config, template):
    ref = config.get("v2_comparison") or {}
    if not ref.get("inventory_file"):
        return False
    url = urlsplit(handler.path)
    page = url.path in ("/trajectories", "/trajectories.html")
    query = parse_qs(url.query)
    if not page and (url.path != "/api/trajectories" or "run" not in query):
        return False
    name = query.get("run", [ref["run_id"]])[0]
    complete_only = query.get("coverage") == ["complete"]
    if name not in (ref["run_id"], config["run_id"]):
        archived = next((entry for entry in config.get("live_comparisons", ())
                         if entry.get("monitor_kind") == "v2" and entry["run_id"] == name
                         and entry.get("inventory_file")), None)
        if archived is None:
            handler.send_error(404)
            return True
        ref = archived
    if name == config["run_id"] and not page:
        handler.path = "/api/trajectories"
        return False
    if page:
        params = {"run": name}
        if complete_only and name == ref["run_id"]:
            params["coverage"] = "complete"
        query_string = "?" + urlencode(params)
        html = template.read_text(encoding="utf8")
        html = html.replace("fetch('/api/trajectories'", "fetch(" + json.dumps("/api/trajectories" + query_string))
        # Only the training and its view settings belong on the return link.
        view = {key: query[key][0] for key in ("group", "range", "axis", "q", "y") if key in query}
        back = "/?" + urlencode({"run": name, **view})
        html = html.replace('href="/"', 'id="back-curves" href="' + escape(back, quote=True) + '"', 1)
        assets = Path(__file__).with_name("monitor_web")
        html = html.replace("</style>", "</style><style>" + (assets / "workspace.css").read_text(encoding="utf8") + "</style>", 1)
        html = html.replace("filter();notice(value);", "restoreDeckFilters();filter();notice(value);")
        html = html.replace("refresh();setInterval", (assets / "inventory.js").read_text(encoding="utf8") + "\nrefresh();setInterval")
        if name == ref["run_id"]:
            html = html.replace("个累计环境步", "个累计采样行")
            html = html.replace("else if(value.global_step!==data.global_step)",
                                "else if(value.global_step!==data.global_step||value.present_ranks?.length!==data.present_ranks?.length)")
            html = html.replace("function notice(value){", """function notice(value){
 if(value.checkpoint_snapshot && !value.stale && !value.error){
   const node=$('notice');
   node.className='';
   const shownTerm=value.rows.filter(r=>r.terminal).length;
   const shownLive=Math.max(0,value.rows.length-shownTerm);
   const totalLive=value.total_live_slots ?? shownLive;
   const totalTerm=value.total_terminal_slots ?? (value.terminal_count ?? shownTerm);
   const liveTxt=totalLive>shownLive?(shownLive.toLocaleString()+'/'+totalLive.toLocaleString()):shownLive.toLocaleString();
   const termTxt=totalTerm>shownTerm?(shownTerm.toLocaleString()+'/'+totalTerm.toLocaleString()):shownTerm.toLocaleString();
   node.textContent='第 '+value.rollout_round+' 轮四卡存档 · '+liveTxt+' 个在途局面。'+
     (totalTerm ? '另有 '+termTxt+' 条已结束对局快照（胜局与高楼层优先）。' : '本次存档未记录结束局的最终卡组和遗物。');
   return;
 }
 if(value.complete===false&&!value.error){
   const node=$('notice');
   node.className='warning';
   node.textContent='第 '+value.rollout_round+' 轮收到 '+value.present_ranks.length+'/'+value.total_ranks
     +' 台机器的卡组和遗物。当前显示机器 '+value.present_ranks.map(r=>r+1).join('、')+'。';
   if(value.stale)node.append('这份快照已超过 15 分钟。');
   if(value.last_complete_round){
     const link=document.createElement('a'),url=new URL(location.href);
     url.searchParams.set('coverage','complete');link.href=url;
     link.textContent='查看第 '+value.last_complete_round+' 轮全部机器的完整快照';node.append(' ',link);
   }
   return;
 }""")
        body, content = html.encode(), "text/html"
    else:
        path = Path(ref["inventory_file"])
        if not complete_only and ref.get("live_inventory_file"):
            live = Path(ref["live_inventory_file"])
            if live.is_file():
                path = live
        if path.is_file():
            data = json.loads(path.read_bytes())
            if data["run_id"] != name:
                raise ValueError("saved inventory belongs to another run")
            if "complete" not in data and data.get("kind") == "v2_training_inventories":
                # Earlier releases only wrote complete snapshots.
                present = sorted({r["rank"] for r in data["rows"]})
                data.update(present_ranks=present, total_ranks=len(present), complete=True,
                            last_complete_round=data["rollout_round"])
            data["stale"] = time.time() - data["captured_at"] > 900
        else:
            data = dict(run_id=name, label=f"A{ref['ascension']} · {ref['label']}", rows=[], updated_at=None,
                        captured_at=None, error="等待训练启用采集后四台机器的首份同轮快照。此前回执只记录逐轮汇总。")
        body, content = json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), "application/json"
    handler.send_response(200)
    handler.send_header("Content-Type", content + "; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
    return True


if __name__ == "__main__" and sys.argv[1:] == ["--catalog"]:
    sys.path.insert(0, str(Path.cwd()))
    jar, directory, rows = json.load(sys.stdin)
    print(json.dumps(build_inventory_catalog(jar, directory, rows)))
