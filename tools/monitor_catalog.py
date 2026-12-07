"""Official 8773 artwork catalog loader for public training monitor inventories.

Uses the verified 8773 artwork bundle (`catalog.json` + `/trajectory-assets/<sha256>.png`)
and never fabricates synthetic card/relic images. Any ID absent from the bundle keeps
a clean display name with ``image: None`` so the UI shows text without broken images.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

from sts2.game.ironclad_cards import IRONCLAD_CARDS

CATALOG_VERSION = 4
DEFAULT_ARTWORK_CATALOG = Path("/var/lib/sts-training-metrics/artwork/unpacked/catalog.json")
_REAL_ASSET_RE = re.compile(r"^/trajectory-assets/[a-f0-9]{64}\.png$")

_BUNDLE_CACHE: dict[str, tuple[float, dict]] = {}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _clean_fallback_name(raw_id: str) -> str:
    text = str(raw_id).strip()
    for prefix in ("Card#", "Relic#"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    if text.endswith("_R"):
        text = text[:-2]
    return text.replace("_", " ") or str(raw_id)


def _resolve_catalog_path(catalog_path: Path | str | None = None) -> Path:
    if catalog_path is not None:
        return Path(catalog_path)
    env_path = os.environ.get("STS_MONITOR_ARTWORK_CATALOG")
    return Path(env_path) if env_path else DEFAULT_ARTWORK_CATALOG


def load_artwork_bundle(catalog_path: Path | str | None = None) -> dict:
    """Load and index the 8773 artwork catalog.json (cached by mtime)."""
    path = _resolve_catalog_path(catalog_path)
    if not path.is_file():
        return {"cards": {}, "relics": {}, "cards_norm": {}, "relics_norm": {}}
    mtime = path.stat().st_mtime
    key = str(path)
    cached = _BUNDLE_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    raw = json.loads(path.read_text(encoding="utf-8"))
    cards = raw.get("cards") if isinstance(raw.get("cards"), dict) else {}
    relics = raw.get("relics") if isinstance(raw.get("relics"), dict) else {}
    indexed = {
        "cards": cards,
        "relics": relics,
        "cards_norm": {_norm(k): v for k, v in cards.items() if isinstance(v, dict)},
        "relics_norm": {_norm(k): v for k, v in relics.items() if isinstance(v, dict)},
    }
    _BUNDLE_CACHE[key] = (mtime, indexed)
    return indexed


def _valid_png_path(value: object) -> str | None:
    return value if isinstance(value, str) and _REAL_ASSET_RE.match(value) else None


def lookup_card_entry(
    card_id: str,
    existing: dict | None = None,
    *,
    bundle: dict | None = None,
) -> dict:
    key = str(card_id)
    src = bundle if bundle is not None else load_artwork_bundle()
    entry = src["cards"].get(key) or src["cards_norm"].get(_norm(key))
    if isinstance(entry, dict):
        name = str(entry.get("name") or _clean_fallback_name(key))
        image = _valid_png_path(entry.get("image"))
        return {"name": name, "image": image}
    # Fallback when an ID is absent from the artwork bundle: show clean name only (no synthetic art).
    info = IRONCLAD_CARDS.get(key)
    name = info.name_zh if info else _clean_fallback_name(key)
    image = _valid_png_path(existing.get("image")) if isinstance(existing, dict) else None
    return {"name": name, "image": image}


def lookup_relic_entry(
    relic_id: str,
    existing: dict | None = None,
    *,
    bundle: dict | None = None,
) -> dict:
    key = str(relic_id)
    src = bundle if bundle is not None else load_artwork_bundle()
    entry = src["relics"].get(key) or src["relics_norm"].get(_norm(key))
    if isinstance(entry, dict):
        name = str(entry.get("name") or _clean_fallback_name(key))
        image = _valid_png_path(entry.get("image"))
        return {"name": name, "image": image}
    name = _clean_fallback_name(key)
    image = _valid_png_path(existing.get("image")) if isinstance(existing, dict) else None
    return {"name": name, "image": image}


def build_inventory_catalog(
    rows: list[dict],
    existing: dict | None = None,
    *,
    catalog_path: Path | str | None = None,
) -> dict:
    """Build or upgrade a trajectory catalog from the verified 8773 PNG artwork bundle."""
    bundle = load_artwork_bundle(catalog_path)
    prev_cards = (existing or {}).get("cards") if isinstance(existing, dict) else {}
    prev_relics = (existing or {}).get("relics") if isinstance(existing, dict) else {}
    cards: dict[str, dict] = {}
    relics: dict[str, dict] = {}
    for row in rows:
        for item in row.get("deck", ()):
            cid = str(item[0] if isinstance(item, (list, tuple)) else item)
            if cid not in cards:
                cards[cid] = lookup_card_entry(
                    cid,
                    prev_cards.get(cid) if isinstance(prev_cards, dict) else None,
                    bundle=bundle,
                )
        for rid_raw in row.get("relics", ()):
            rid = str(rid_raw)
            if rid not in relics:
                relics[rid] = lookup_relic_entry(
                    rid,
                    prev_relics.get(rid) if isinstance(prev_relics, dict) else None,
                    bundle=bundle,
                )
    return {"cards": cards, "relics": relics, "catalog_version": CATALOG_VERSION}
