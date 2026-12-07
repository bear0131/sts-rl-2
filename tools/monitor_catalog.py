"""Card and relic display metadata and self-contained SVG art for public monitor inventories.

Used by the public training monitor publisher so trajectories render clean Chinese
names and crisp vector badges even on hosts without a local game jar, while
preserving real ``/trajectory-assets/<sha256>.png`` artwork whenever present.
"""
from __future__ import annotations

import hashlib
import re
from urllib.parse import quote

from sts2.game.ironclad_cards import IRONCLAD_CARDS

CATALOG_VERSION = 3

_REAL_ASSET_RE = re.compile(r"^/trajectory-assets/[a-f0-9]{64}\.png$")


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# Additional non-Ironclad / colorless / special / status / curse cards that appear in A20H runs.
# Format: canonical_id -> (zh_name, kind, cost, motif)
_EXTRA_CARDS: dict[str, tuple[str, str, int | None, str]] = {
    # Curses
    "AscendersBane": ("进阶之灾", "curse", None, "skull"),
    "Clumsy": ("笨拙", "curse", None, "skull"),
    "CurseOfTheBell": ("铃铛诅咒", "curse", None, "skull"),
    "Decay": ("腐朽", "curse", None, "skull"),
    "Doubt": ("疑虑", "curse", None, "skull"),
    "Injury": ("受伤", "curse", None, "skull"),
    "Necronomicurse": ("死灵诅咒", "curse", None, "skull"),
    "Normality": ("平庸", "curse", None, "skull"),
    "Pain": ("疼痛", "curse", None, "skull"),
    "Parasite": ("寄生", "curse", None, "skull"),
    "Pride": ("傲慢", "curse", None, "skull"),
    "Regret": ("悔恨", "curse", None, "skull"),
    "Shame": ("羞耻", "curse", None, "skull"),
    "Writhe": ("苦恼", "curse", None, "skull"),
    # Status
    "Burn": ("灼伤", "status", None, "flame"),
    "Dazed": ("晕眩", "status", None, "bolt"),
    "Slimed": ("黏液", "status", 1, "drop"),
    "Void": ("虚空", "status", None, "vortex"),
    "Wound": ("伤口", "status", None, "blood"),
    # Event / special / colorless
    "Apparition": ("灵体", "skill", 1, "vortex"),
    "Ghostly": ("灵体", "skill", 1, "vortex"),
    "Bite": ("噬咬", "attack", 1, "blood"),
    "J.A.X.": ("药剂", "skill", 0, "potion"),
    "RitualDagger": ("仪式匕首", "attack", 1, "sword"),
    "Apotheosis": ("神化", "skill", 2, "star"),
    "Bandage Up": ("包扎", "skill", 0, "heart"),
    "Blind": ("目盲", "skill", 0, "eye"),
    "Chrysalis": ("结茧", "skill", 2, "star"),
    "Dark Shackles": ("黑暗镣铐", "skill", 0, "shield"),
    "Deep Breath": ("深呼吸", "skill", 0, "scroll"),
    "Discovery": ("发现", "skill", 1, "star"),
    "Dramatic Entrance": ("隆重登场", "attack", 0, "sword"),
    "Enlightenment": ("顿悟", "skill", 0, "star"),
    "Finesse": ("灵巧", "skill", 0, "shield"),
    "Flash of Steel": ("钢光一闪", "attack", 0, "sword"),
    "Forethought": ("深谋远虑", "skill", 0, "scroll"),
    "Good Instincts": ("良好直觉", "skill", 0, "shield"),
    "HandOfGreed": ("贪婪之手", "attack", 2, "gem"),
    "Hand of Greed": ("贪婪之手", "attack", 2, "gem"),
    "Impatience": ("焦躁", "skill", 0, "scroll"),
    "Jack Of All Trades": ("万事通", "skill", 0, "star"),
    "Madness": ("疯狂", "skill", 1, "vortex"),
    "Magnetism": ("磁力", "power", 2, "bolt"),
    "Master of Strategy": ("战术大师", "skill", 0, "scroll"),
    "Mayhem": ("混乱", "power", 2, "vortex"),
    "Metamorphosis": ("蜕变", "skill", 2, "star"),
    "Mind Blast": ("心灵震爆", "attack", 2, "bolt"),
    "Panacea": ("灵丹妙药", "skill", 0, "potion"),
    "Panache": ("华丽收场", "power", 0, "star"),
    "PanicButton": ("紧急按钮", "skill", 0, "shield"),
    "Purity": ("净化", "skill", 0, "vortex"),
    "Sadistic Nature": ("施虐本性", "power", 0, "skull"),
    "Secret Technique": ("秘技", "skill", 0, "scroll"),
    "Secret Weapon": ("秘密武器", "skill", 0, "sword"),
    "Swift Strike": ("迅捷打击", "attack", 0, "sword"),
    "The Bomb": ("炸弹", "skill", 2, "flame"),
    "Thinking Ahead": ("未雨绸缪", "skill", 0, "scroll"),
    "Transmutation": ("转化", "skill", -1, "vortex"),
    "Trip": ("绊倒", "skill", 0, "bolt"),
    "Violence": ("暴力", "skill", 0, "sword"),
}

# Complete Slay the Spire relic table (starter / common / uncommon / rare / boss / shop / event).
# Lookup is normalized by _norm() so "Art Of War", "Art of War", "Captains Wheel", "Captain's Wheel" all match.
_RELICS_RAW: dict[str, tuple[str, str, str]] = {
    "Akabeko": ("赤牛", "common", "flame"),
    "Anchor": ("锚", "common", "shield"),
    "Ancient Tea Set": ("古茶具", "common", "potion"),
    "Art of War": ("孙子兵法", "common", "scroll"),
    "Astrolabe": ("星盘", "boss", "star"),
    "Bag of Marbles": ("弹珠袋", "common", "gem"),
    "Bag of Preparation": ("准备背包", "common", "scroll"),
    "Bird Faced Urn": ("鸟面瓮", "rare", "heart"),
    "Black Blood": ("黑血", "boss", "blood"),
    "Black Star": ("黑星", "boss", "star"),
    "Blood Vial": ("小血瓶", "common", "blood"),
    "Bloody Idol": ("鲜血神像", "event", "blood"),
    "Blue Candle": ("蓝蜡烛", "uncommon", "flame"),
    "Boot": ("靴子", "common", "shield"),
    "The Boot": ("靴子", "common", "shield"),
    "Bottled Flame": ("瓶装火焰", "uncommon", "flame"),
    "Bottled Lightning": ("瓶装闪电", "uncommon", "bolt"),
    "Bottled Tornado": ("瓶装旋风", "uncommon", "vortex"),
    "Brimstone": ("硫磺", "shop", "flame"),
    "Bronze Scales": ("青铜鳞片", "common", "shield"),
    "Burning Blood": ("燃烧之血", "starter", "blood"),
    "Busted Crown": ("破碎王冠", "boss", "crown"),
    "Calipers": ("卡尺", "rare", "shield"),
    "Calling Bell": ("召唤铃", "boss", "crown"),
    "Captains Wheel": ("船长舵轮", "rare", "shield"),
    "Cauldron": ("大锅", "shop", "potion"),
    "Centennial Puzzle": ("百年积木", "common", "scroll"),
    "Ceramic Fish": ("陶瓷小鱼", "common", "gem"),
    "Champion Belt": ("冠军腰带", "rare", "sword"),
    "Charons Ashes": ("卡戎之灰", "rare", "flame"),
    "Chemical X": ("化学物 X", "shop", "potion"),
    "Clockwork Souvenir": ("发条纪念品", "shop", "clock"),
    "Coffee Dripper": ("咖啡滤杯", "boss", "potion"),
    "Cultist Headpiece": ("邪教徒头套", "event", "skull"),
    "Cursed Key": ("诅咒钥匙", "boss", "crown"),
    "Darkstone Periapt": ("黑石护符", "uncommon", "gem"),
    "Dead Branch": ("枯木树枝", "rare", "star"),
    "Dollys Mirror": ("多莉之镜", "shop", "eye"),
    "Dream Catcher": ("捕梦网", "common", "star"),
    "Du Vu Doll": ("巫毒娃娃", "rare", "skull"),
    "Ectoplasm": ("灵体外质", "boss", "vortex"),
    "Empty Cage": ("空鸟笼", "boss", "crown"),
    "Enchiridion": ("英雄手册", "event", "scroll"),
    "Eternal Feather": ("永恒羽毛", "uncommon", "heart"),
    "Face of Cleric": ("牧师的脸", "event", "heart"),
    "Fossilized Helix": ("螺旋化石", "rare", "shield"),
    "Frozen Egg": ("冰冻之蛋", "uncommon", "egg"),
    "Frozen Egg 2": ("冰冻之蛋", "uncommon", "egg"),
    "Frozen Eye": ("冻结之眼", "shop", "eye"),
    "Fusion Hammer": ("融合之锤", "boss", "flame"),
    "Gambling Chip": ("赌博筹码", "rare", "gem"),
    "Ginger": ("生姜", "rare", "heart"),
    "Girya": ("壶铃", "rare", "sword"),
    "Golden Idol": ("金神像", "event", "crown"),
    "Gremlin Horn": ("地精之角", "uncommon", "bolt"),
    "Gremlin Mask": ("地精面具", "event", "skull"),
    "Gremlin Visage": ("地精面容", "event", "skull"),
    "Hand Drill": ("手钻", "shop", "sword"),
    "Happy Flower": ("开心小花", "common", "star"),
    "Horn Cleat": ("船夹板", "uncommon", "shield"),
    "Ice Cream": ("冰淇淋", "rare", "star"),
    "Incense Burner": ("香炉", "rare", "vortex"),
    "Ink Bottle": ("墨水瓶", "uncommon", "scroll"),
    "Juzu Bracelet": ("佛珠手链", "common", "gem"),
    "Kunai": ("苦无", "uncommon", "sword"),
    "Lantern": ("灯笼", "common", "flame"),
    "Lees Waffle": ("李氏华夫饼", "shop", "heart"),
    "Letter Opener": ("开信刀", "uncommon", "sword"),
    "Lizard Tail": ("蜥蜴尾巴", "rare", "heart"),
    "Magic Flower": ("魔法花", "rare", "heart"),
    "Mango": ("芒果", "rare", "heart"),
    "Mark of Pain": ("苦痛印记", "boss", "blood"),
    "Mark of the Bloom": ("绽放印记", "event", "skull"),
    "Matryoshka": ("套娃", "uncommon", "gem"),
    "Maw Bank": ("巨口储蓄罐", "common", "gem"),
    "Meal Ticket": ("餐券", "common", "heart"),
    "Meat on the Bone": ("带骨肉", "uncommon", "heart"),
    "Medical Kit": ("医药箱", "shop", "potion"),
    "Membership Card": ("会员卡", "shop", "gem"),
    "Mercury Hourglass": ("水银沙漏", "uncommon", "clock"),
    "Molten Egg": ("熔火之蛋", "uncommon", "egg"),
    "Molten Egg 2": ("熔火之蛋", "uncommon", "egg"),
    "Mummified Hand": ("干瘪之手", "uncommon", "bolt"),
    "Mutagenic Strength": ("突变力量", "event", "blood"),
    "Necronomicon": ("死灵之书", "event", "skull"),
    "Neows Lament": ("涅奥的哀伤", "event", "skull"),
    "NeowsBlessing": ("涅奥的哀伤", "event", "skull"),
    "Nilrys Codex": ("尼利的宝典", "event", "scroll"),
    "Nloths Gift": ("恩洛斯的礼物", "event", "gem"),
    "Nloths Hungry Face": ("恩洛斯的饿鬼脸", "event", "skull"),
    "Nunchaku": ("双截棍", "common", "sword"),
    "Odd Mushroom": ("奇异蘑菇", "event", "potion"),
    "Oddly Smooth Stone": ("意外光滑的石头", "common", "shield"),
    "Old Coin": ("古钱币", "rare", "gem"),
    "Omamori": ("御守", "common", "shield"),
    "Orange Pellets": ("橙色药丸", "shop", "potion"),
    "Orichalcum": ("奥利哈钢", "common", "shield"),
    "Ornamental Fan": ("装饰扇", "uncommon", "shield"),
    "Orrery": ("太阳系仪", "shop", "star"),
    "Pandoras Box": ("潘多拉魔盒", "boss", "vortex"),
    "Pantograph": ("缩放仪", "uncommon", "heart"),
    "Paper Frog": ("纸蛙", "uncommon", "sword"),
    "Paper Phrog": ("纸蛙", "uncommon", "sword"),
    "Peace Pipe": ("宁静烟斗", "rare", "flame"),
    "Pear": ("梨", "uncommon", "heart"),
    "Pen Nib": ("钢笔尖", "common", "sword"),
    "Philosophers Stone": ("贤者之石", "boss", "gem"),
    "Pocketwatch": ("怀表", "rare", "clock"),
    "Potion Belt": ("药水腰带", "common", "potion"),
    "Prayer Wheel": ("转经轮", "rare", "star"),
    "Preserved Insect": ("昆虫标本", "common", "skull"),
    "Prismatic Shard": ("棱镜碎片", "shop", "gem"),
    "Question Card": ("问号牌", "uncommon", "scroll"),
    "Red Mask": ("红面具", "event", "skull"),
    "Red Skull": ("红头骨", "common", "skull"),
    "Regal Pillow": ("皇家枕头", "common", "heart"),
    "Runic Capacitor": ("符文电容", "shop", "bolt"),
    "Runic Cube": ("符文立方体", "boss", "scroll"),
    "Runic Dome": ("符文圆顶", "boss", "eye"),
    "Runic Pyramid": ("符文金字塔", "boss", "crown"),
    "Sacred Bark": ("神圣树皮", "boss", "potion"),
    "Self Forming Clay": ("自成型黏土", "uncommon", "shield"),
    "Shovel": ("铲子", "rare", "sword"),
    "Shuriken": ("手里剑", "uncommon", "sword"),
    "Singing Bowl": ("唱歌碗", "uncommon", "heart"),
    "Slavers Collar": ("奴隶贩子项圈", "boss", "crown"),
    "Sling": ("勇气投石索", "shop", "sword"),
    "Sling of Courage": ("勇气投石索", "shop", "sword"),
    "Smiling Mask": ("微笑面具", "common", "skull"),
    "Snecko Eye": ("异蛇之眼", "boss", "eye"),
    "Sozu": ("添水", "boss", "potion"),
    "Spirit Poop": ("精灵便便", "event", "skull"),
    "Ssserpent Head": ("蛇头", "event", "gem"),
    "Stone Calendar": ("历石", "rare", "clock"),
    "Strange Spoon": ("奇异勺子", "shop", "vortex"),
    "Strawberry": ("草莓", "common", "heart"),
    "Strike Dummy": ("打击木偶", "uncommon", "sword"),
    "Sundial": ("日晷", "uncommon", "clock"),
    "The Abacus": ("算盘", "shop", "shield"),
    "The Courier": ("快递员", "uncommon", "gem"),
    "The Specimen": ("标本", "rare", "skull"),
    "Thread and Needle": ("针线", "rare", "shield"),
    "Tiny Chest": ("小宝箱", "common", "gem"),
    "Tiny House": ("小屋", "boss", "crown"),
    "Toolbox": ("工具箱", "shop", "scroll"),
    "Torii": ("鸟居", "rare", "shield"),
    "Toxic Egg": ("剧毒之蛋", "uncommon", "egg"),
    "Toxic Egg 2": ("剧毒之蛋", "uncommon", "egg"),
    "Toy Ornithopter": ("玩具扑翼机", "common", "heart"),
    "Tungsten Rod": ("钨合金棍", "rare", "shield"),
    "Turnip": ("芜菁", "rare", "heart"),
    "Unceasing Top": ("永动陀螺", "rare", "vortex"),
    "Vajra": ("金刚杵", "common", "bolt"),
    "Velvet Choker": ("天鹅绒项圈", "boss", "crown"),
    "War Paint": ("战纹涂料", "common", "flame"),
    "Warped Tongs": ("扭曲火钳", "event", "flame"),
    "Whetstone": ("磨刀石", "common", "sword"),
    "White Beast Statue": ("白兽雕像", "uncommon", "potion"),
    "Wing Boots": ("羽翼之靴", "rare", "star"),
    "Winged Greaves": ("羽翼之靴", "rare", "star"),
}

_CARD_INDEX: dict[str, tuple[str, str, int | None, str]] = {}
for _cid, _info in IRONCLAD_CARDS.items():
    _motif = "sword" if _info.kind == "attack" else ("shield" if _info.block[0] > 0 else ("flame" if _info.kind == "power" else "scroll"))
    if any(w in _cid.lower() for w in ("blood", "reaper", "feed", "hemokinesis", "offering", "rupture", "brutality")):
        _motif = "blood"
    elif any(w in _cid.lower() for w in ("flame", "immolate", "combust", "fiend", "fire", "searing", "burning", "infernal")):
        _motif = "flame"
    elif any(w in _cid.lower() for w in ("thunder", "shock", "whirlwind", "rage", "berserk")):
        _motif = "bolt"
    elif any(w in _cid.lower() for w in ("corrupt", "embrace", "exhume", "havoc", "second wind", "true grit", "sever")):
        _motif = "vortex"
    elif any(w in _cid.lower() for w in ("barricade", "entrench", "impervious", "metallicize", "juggernaut", "ghostly armor", "shrug")):
        _motif = "shield"
    elif any(w in _cid.lower() for w in ("trance", "warcry", "pommel", "evolve", "headbutt")):
        _motif = "scroll"
    _CARD_INDEX[_norm(_cid)] = (_info.name_zh, _info.kind, _info.cost[0], _motif)

for _cid, _meta in _EXTRA_CARDS.items():
    _CARD_INDEX.setdefault(_norm(_cid), _meta)

_RELIC_INDEX: dict[str, tuple[str, str, str]] = {_norm(k): v for k, v in _RELICS_RAW.items()}

_CARD_PALETTES = {
    "attack": ("#5c2328", "#2d1319", "#e56b60", "#ffd5cc"),
    "skill": ("#1f435a", "#112433", "#58b4e3", "#d4f0ff"),
    "power": ("#4b3461", "#221830", "#c292f4", "#efe0ff"),
    "curse": ("#38223d", "#18101c", "#a36fb5", "#e6ccf0"),
    "status": ("#453c30", "#221d18", "#c2a274", "#f0e1c6"),
}

_RELIC_PALETTES = {
    "starter": ("#5e2427", "#2b1317", "#e86e66", "#ffd4cf"),
    "common": ("#2c3c4c", "#17212b", "#8fb3d4", "#e0eefc"),
    "uncommon": ("#20494f", "#11282c", "#58c9c2", "#d2f7f4"),
    "rare": ("#5c431d", "#2b1f0e", "#f0b958", "#fff0c4"),
    "boss": ("#4f275c", "#24122b", "#d485f5", "#f5d9ff"),
    "shop": ("#1f4c3d", "#102720", "#5cd4a4", "#d6ffec"),
    "event": ("#4b3240", "#24171f", "#e085b0", "#ffd9eb"),
}

_MOTIF_PATHS = {
    "sword": '<path d="M51 14 L57 20 L35 42 L29 36 Z" fill="{hi}"/><path d="M25 34 L37 46 L34 49 L22 37 Z" fill="{ac}"/><path d="M27 41 L21 47 L24 50 L30 44 Z" fill="{hi}" opacity=".85"/>',
    "shield": '<path d="M41 13 L55 18 V31 C55 41 48 47 41 51 C34 47 27 41 27 31 V18 Z" fill="{ac}" fill-opacity=".28" stroke="{hi}" stroke-width="2.2"/><path d="M41 19 V44 M32 27 H50" stroke="{hi}" stroke-width="1.8" opacity=".8"/>',
    "flame": '<path d="M41 12 C48 21 53 27 52 36 C51 44 46 49 41 49 C35 49 30 44 30 37 C30 31 33 27 36 24 C36 28 38 30 40 30 C39 24 41 18 41 12 Z" fill="{ac}"/><path d="M41 26 C45 31 46 35 45 40 C44 44 42 46 40 46 C37 46 35 43 35 39 C35 36 37 33 41 26 Z" fill="{hi}"/>',
    "blood": '<path d="M41 13 C48 24 53 31 53 38 C53 45 48 50 41 50 C34 50 29 45 29 38 C29 31 34 24 41 13 Z" fill="{ac}"/><path d="M36 37 C36 41 38 44 41 45" stroke="{hi}" stroke-width="2.2" stroke-linecap="round" fill="none"/>',
    "bolt": '<path d="M45 11 L29 33 H40 L36 50 L53 27 H42 Z" fill="{hi}" stroke="{ac}" stroke-width="1.2" stroke-linejoin="round"/>',
    "scroll": '<rect x="28" y="15" width="26" height="32" rx="4" fill="{ac}" fill-opacity=".24" stroke="{hi}" stroke-width="2"/><path d="M33 24 H49 M33 31 H49 M33 38 H44" stroke="{hi}" stroke-width="2" stroke-linecap="round"/>',
    "vortex": '<circle cx="41" cy="31" r="15" fill="none" stroke="{ac}" stroke-width="2.2" stroke-dasharray="14 6"/><circle cx="41" cy="31" r="9" fill="none" stroke="{hi}" stroke-width="2.2" stroke-dasharray="10 5"/><circle cx="41" cy="31" r="3.5" fill="{hi}"/>',
    "skull": '<path d="M31 28 C31 19 35 14 41 14 C47 14 51 19 51 28 C51 34 48 37 46 39 V45 H36 V39 C34 37 31 34 31 28 Z" fill="{hi}" fill-opacity=".88"/><circle cx="37" cy="28" r="2.6" fill="{bg2}"/><circle cx="45" cy="28" r="2.6" fill="{bg2}"/><path d="M39 39 V45 M43 39 V45" stroke="{bg2}" stroke-width="1.6"/>',
    "heart": '<path d="M41 48 C41 48 26 39 26 27 C26 21 30 17 35 17 C38 17 40 19 41 21 C42 19 44 17 47 17 C52 17 56 21 56 27 C56 39 41 48 41 48 Z" fill="{ac}" stroke="{hi}" stroke-width="1.8"/>',
    "crown": '<path d="M26 42 L29 21 L36 30 L41 16 L46 30 L53 21 L56 42 Z" fill="{ac}" stroke="{hi}" stroke-width="1.8" stroke-linejoin="round"/><rect x="27" y="42" width="28" height="4.5" rx="2" fill="{hi}"/>',
    "eye": '<path d="M23 31 C28 21 35 18 41 18 C47 18 54 21 59 31 C54 41 47 44 41 44 C35 44 28 41 23 31 Z" fill="{ac}" fill-opacity=".28" stroke="{hi}" stroke-width="2"/><circle cx="41" cy="31" r="6.5" fill="{hi}"/><circle cx="41" cy="31" r="3" fill="{bg2}"/>',
    "egg": '<path d="M41 13 C49 13 54 25 54 35 C54 44 48 49 41 49 C34 49 28 44 28 35 C28 25 33 13 41 13 Z" fill="{ac}" fill-opacity=".35" stroke="{hi}" stroke-width="2"/><path d="M35 28 L41 34 L46 27" fill="none" stroke="{hi}" stroke-width="1.8" stroke-linecap="round"/>',
    "clock": '<circle cx="41" cy="31" r="15" fill="{ac}" fill-opacity=".24" stroke="{hi}" stroke-width="2.2"/><path d="M41 22 V31 L48 35" fill="none" stroke="{hi}" stroke-width="2.2" stroke-linecap="round"/>',
    "potion": '<path d="M37 14 H45 V20 L52 33 C54 39 50 47 44 47 H38 C32 47 28 39 30 33 L37 20 Z" fill="{ac}" fill-opacity=".35" stroke="{hi}" stroke-width="2"/><path d="M33 35 H49 L46 44 H36 Z" fill="{hi}" opacity=".85"/>',
    "gem": '<polygon points="41,13 55,26 48,47 34,47 27,26" fill="{ac}" fill-opacity=".36" stroke="{hi}" stroke-width="2"/><polyline points="27,26 41,31 55,26" fill="none" stroke="{hi}" stroke-width="1.6"/>',
    "star": '<polygon points="41,12 46,24 59,25 49,33 52,46 41,39 30,46 33,33 23,25 36,24" fill="{ac}" fill-opacity=".42" stroke="{hi}" stroke-width="1.8" stroke-linejoin="round"/>',
}

_RELIC_MOTIF_FALLBACK = ("gem", "star", "crown", "shield", "clock", "eye", "potion")


def _clean_fallback_name(raw_id: str) -> str:
    text = str(raw_id).strip()
    for prefix in ("Card#", "Relic#"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    if text.endswith("_R"):
        text = text[:-2]
    return text.replace("_", " ") or str(raw_id)


def _svg_data_uri(svg: str) -> str:
    return "data:image/svg+xml;charset=utf-8," + quote(svg, safe=":,;/()+-._")


def render_card_svg_uri(card_id: str, kind: str, cost: int | None, motif: str) -> str:
    bg1, bg2, ac, hi = _CARD_PALETTES.get(kind, _CARD_PALETTES["skill"])
    shape = _MOTIF_PATHS.get(motif, _MOTIF_PATHS["star"]).format(bg1=bg1, bg2=bg2, ac=ac, hi=hi)
    cost_badge = ""
    if cost is not None:
        label = "X" if cost < 0 else str(cost)
        cost_badge = (
            f'<circle cx="14" cy="13" r="8.5" fill="{bg2}" stroke="{hi}" stroke-width="1.6"/>'
            f'<text x="14" y="16.5" text-anchor="middle" font-family="sans-serif" '
            f'font-size="10.5" font-weight="700" fill="{hi}">{label}</text>'
        )
    gid = "c" + hashlib.sha1(card_id.encode("utf-8")).hexdigest()[:6]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 82 59" width="82" height="59">'
        f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{bg1}"/><stop offset="100%" stop-color="{bg2}"/>'
        f"</linearGradient></defs>"
        f'<rect width="82" height="59" fill="url(#{gid})"/>'
        f'<rect x="3" y="3" width="76" height="53" rx="4" fill="none" stroke="{ac}" stroke-opacity=".55" stroke-width="1.2"/>'
        f"{shape}{cost_badge}</svg>"
    )
    return _svg_data_uri(svg)


def render_relic_svg_uri(relic_id: str, tier: str, motif: str) -> str:
    bg1, bg2, ac, hi = _RELIC_PALETTES.get(tier, _RELIC_PALETTES["common"])
    shape = _MOTIF_PATHS.get(motif, _MOTIF_PATHS["gem"]).format(bg1=bg1, bg2=bg2, ac=ac, hi=hi)
    gid = "r" + hashlib.sha1(relic_id.encode("utf-8")).hexdigest()[:6]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 82 62" width="66" height="48">'
        f'<defs><radialGradient id="{gid}" cx="50%" cy="45%" r="60%">'
        f'<stop offset="0%" stop-color="{bg1}"/><stop offset="100%" stop-color="{bg2}"/>'
        f"</radialGradient></defs>"
        f'<rect x="2" y="2" width="78" height="58" rx="10" fill="url(#{gid})" stroke="{ac}" stroke-opacity=".65" stroke-width="1.6"/>'
        f"{shape}</svg>"
    )
    return _svg_data_uri(svg)


def lookup_card_entry(card_id: str, existing: dict | None = None, *, preserve_real_assets: bool = False) -> dict:
    key = str(card_id)
    meta = _CARD_INDEX.get(_norm(key))
    if meta:
        zh, kind, cost, motif = meta
    else:
        zh, kind, cost, motif = _clean_fallback_name(key), "skill", None, "star"
    image = None
    if preserve_real_assets and isinstance(existing, dict) and isinstance(existing.get("image"), str) and _REAL_ASSET_RE.match(existing["image"]):
        image = existing["image"]
    if not image:
        image = render_card_svg_uri(key, kind, cost, motif)
    entry = {"name": zh, "kind": kind, "image": image}
    if cost is not None:
        entry["cost"] = cost
    return entry


def lookup_relic_entry(relic_id: str, existing: dict | None = None, *, preserve_real_assets: bool = False) -> dict:
    key = str(relic_id)
    meta = _RELIC_INDEX.get(_norm(key))
    if meta:
        zh, tier, motif = meta
    else:
        idx = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:6], 16) % len(_RELIC_MOTIF_FALLBACK)
        zh, tier, motif = _clean_fallback_name(key), "common", _RELIC_MOTIF_FALLBACK[idx]
    image = None
    if preserve_real_assets and isinstance(existing, dict) and isinstance(existing.get("image"), str) and _REAL_ASSET_RE.match(existing["image"]):
        image = existing["image"]
    if not image:
        image = render_relic_svg_uri(key, tier, motif)
    return {"name": zh, "tier": tier, "image": image}


def build_inventory_catalog(
    rows: list[dict],
    existing: dict | None = None,
    *,
    preserve_real_assets: bool = False,
) -> dict:
    """Build or upgrade a trajectory catalog with Chinese names and valid artwork."""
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
                    preserve_real_assets=preserve_real_assets,
                )
        for rid_raw in row.get("relics", ()):
            rid = str(rid_raw)
            if rid not in relics:
                relics[rid] = lookup_relic_entry(
                    rid,
                    prev_relics.get(rid) if isinstance(prev_relics, dict) else None,
                    preserve_real_assets=preserve_real_assets,
                )
    return {"cards": cards, "relics": relics, "catalog_version": CATALOG_VERSION}
