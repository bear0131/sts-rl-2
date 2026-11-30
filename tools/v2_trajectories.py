"""Serve actual V2 inventories from one committed generation across all training ranks."""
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
else:
    from token_trajectories import rank_ssh, write_json


def fetch(config, rank, number):
    ref = config["v2_comparison"]
    path = PurePosixPath(ref["root"], ref["run_id"], f"rank{rank}", "inventories", f"round-{number}.json")
    remote = shlex.join(["gzip", "-c", "--", str(path)])
    call = subprocess.run([*rank_ssh(config, rank), remote], capture_output=True, timeout=20, check=True)
    return json.loads(gzip.decompress(call.stdout))


def merge(bundles, state, number):
    row = next(r for r in reversed(state["rows"]) if r["rollout_round"] == number)
    if sorted(b["rank"] for b in bundles) != list(range(len(state["ranks"]))):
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


def catalog(settings, rows, previous):
    cards = {id_ for row in rows for id_, _ in row["deck"]}
    relics = {id_ for row in rows for id_ in row["relics"]}
    missing_cards = cards.difference(previous.get("cards", {}))
    missing_relics = relics.difference(previous.get("relics", {}))
    if not missing_cards and not missing_relics:
        return previous
    # The existing image worker provides the local game archive, Pillow and the shared content-addressed assets.
    sample = dict(deck=[(k, 0) for k in sorted(missing_cards)], relics=sorted(missing_relics))
    args = [settings["game_jar"], str(Path(settings["directory"]) / "assets"), [sample]]
    reply = subprocess.run([settings.get("python", sys.executable), str(Path(__file__).resolve()), "--catalog"],
                           input=json.dumps(args).encode(), capture_output=True, timeout=90, check=True)
    new = json.loads(reply.stdout)
    return {k: previous.get(k, {}) | new[k] for k in ("cards", "relics")}


def collect(config, state, path, previous, reader=fetch, artwork=catalog):
    ranks = state["ranks"]
    if not ranks or not state["rows"] or any(r.get("connection_error") for r in ranks):
        return previous
    common = set.intersection(*(set(r.get("inventory_rounds", [])) for r in ranks))
    last = state["rows"][-1]["rollout_round"]
    number = max((n for n in common if n <= last), default=0)
    if number <= previous.get("rollout_round", 0):
        return previous
    with ThreadPoolExecutor(len(ranks)) as pool:
        bundles = list(pool.map(lambda r: reader(config, r["rank"], number), ranks))
    rows = merge(bundles, state, number)
    data = dict(schema_version=2, run_id=state["run_id"], label=f"A{state['ascension']} · {state['label']}",
                kind="v2_training_inventories", rollout_round=number, global_step=number * state["iteration_steps"],
                captured_at=min(b["captured_at"] for b in bundles), updated_at=time.time(), rows=rows,
                catalog=artwork(config["trajectories"], rows, previous.get("catalog", {})))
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
    if name not in (ref["run_id"], config["run_id"]):
        handler.send_error(404)
        return True
    if name == config["run_id"] and not page:
        handler.path = "/api/trajectories"
        return False
    if page:
        query_string = "?" + urlencode({"run": name})
        html = template.read_text(encoding="utf8")
        html = html.replace("fetch('/api/trajectories'", "fetch(" + json.dumps("/api/trajectories" + query_string))
        html = html.replace('href="/"', 'href="/' + escape(query_string, quote=True) + '"', 1)
        if name == ref["run_id"]:
            html = html.replace("个累计环境步", "个累计采样行")
        body, content = html.encode(), "text/html"
    else:
        path = Path(ref["inventory_file"])
        if path.is_file():
            data = json.loads(path.read_bytes())
            if data["run_id"] != name:
                raise ValueError("saved inventory belongs to another run")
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
    from apps.trajectory_assets import build_catalog

    jar, directory, rows = json.load(sys.stdin)
    result = build_catalog(jar, directory, rows)
    fill_relic_images(jar, directory, result["relics"])
    print(json.dumps(result))
