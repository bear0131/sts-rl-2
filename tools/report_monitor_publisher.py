"""Collect, sanitize, publish, and preview live STS-RL training monitor snapshots.

Designed to run on any host that can read training logs (such as bigfish-us),
independent of 8773, and feed a read-only same-origin report-site monitor UI.
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone, timedelta
import gzip
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.monitor_catalog import build_inventory_catalog
from tools.stage2_inventories import inventory_means, read_checkpoint_inventories
from tools.stage2_monitor import project, read_remote, sampling_rows
from tools.token_monitor import dashboard_html

BJT = timezone(timedelta(hours=8))

DEFAULT_SITE = "https://sts-rl-2-agy-reports.bear0131188746.chatgpt.site"
DEFAULT_KEY_FILE = Path.home() / ".config/sts-agy-reports/writer"
DEFAULT_BJ4_SSH_CONFIG = Path.home() / ".ssh/agy-bj4.conf"
DEFAULT_HISTORY_DIR = ROOT / "research/monitor-8773/history"
DEFAULT_LOCAL_HISTORY_DIR = Path("/var/lib/sts-training-metrics/history")

# Strict public sanitization rules (mirrors tools/agy_session_reports.py boundaries)
_SENSITIVE_RE = re.compile(
    r"(?i)-----BEGIN [^-]*PRIVATE KEY|(?:authorization|cookie)\s*:|"
    r"(?:password|passwd|api[_-]?key|access[_-]?token|secret|密码|密钥)\s*[:=：]|"
    r"(?:https?|ssh)://[^\s/]+@|[?&](?:token|key|signature|sig)=|"
    r"(?:gh[pousr]_|github_pat_|sk-|AKIA|ASIA|ya29\.|Bearer\s+)[A-Za-z0-9._-]{12,}"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_ABS_PATH_RE = re.compile(r"(?:/root|/home|/Users|/opt|/etc|/var|/tmp)/[^\s'\",;)}\]]+")
_SSH_CMD_RE = re.compile(r"(?i)\b(?:ssh(?:pass)?|scp|sftp)\s+[^\n]*(?:@|\s-[piF]\s)")

# Default Beijing Stage 2 runs (ironclad_pred91cf_w0p034_u16_20261223 primary vs ironclad_pred91cf_w0p003_u16_20261223 & astra_v2_18m_b128->b256 continuous mainline + historical comparisons)
DEFAULT_BEIJING_RUNS = (
    {
        "run_id": "autoresearch_ironclad_pred91cf_w0p034_u16_20261223",
        "default_peer": "autoresearch_ironclad_pred91cf_w0p003_u16_20261223",
        "rolling_latest": True,
        "source_run_id": "ironclad_pred91cf_w0p034_u16_20261223",
        "directory": "/root/autoresearch_runs/ironclad_pred91cf_w0p034_u16_20261223",
        "label": "北京铁甲战士 · 91 项预测与反事实 · 2026-12-23（25.03M，权重 0.034，每轮 16 更，一楼开局）",
        "short_name": "北京铁甲战士 91+CF · 0.034 · 16 更 · 2026-12-23",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autoresearch_runs/astra_v2_wave2_lib/sim_audit_20261219",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_ironclad_pred91cf_w0p003_u16_20261223",
        "run_aliases": ["autoresearch_ironclad_v51_pred91_cf"],
        "default_peer": "autoresearch_astra_v2_18m_b256",
        "rolling_latest": True,
        "block_samples": True,
        # Keep the immutable output path of the preserved 0.003 control run for /proc and history checks.
        "source_run_id": "ironclad_v51_pred91_cf",
        "directory": "/root/autoresearch_runs/ironclad_v51_pred91_cf",
        "label": "北京铁甲战士 · 91 项预测与反事实 · 2026-12-23（25.03M，权重 0.003 对照，停训保全 R6304 / 1.275B）",
        "short_name": "北京铁甲战士 91+CF · 0.003 [对照 R6304]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autoresearch_runs/astra_v2_wave2_lib/sim_audit_20261219",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_ironclad_v50_pred91_cf",
        "source_run_id": "ironclad_v50_pred91_cf",
        "directory": "/root/autoresearch_runs/ironclad_v50_pred91_cf",
        "label": "北京 ironclad_v50_pred91_cf [停训留档 R2806·1楼起 mid=0%·91项零预览+未出牌反事实·sim_audit_20261219] 25.03M (512e×128h·前480轮64upd/r后16upd/r·pred91=0.30+cf=1.0)",
        "short_name": "北京 v50_pred91_cf [停训 R2806]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autoresearch_runs/astra_v2_wave2_lib/sim_audit_20261219",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_notrans_18m_b256",
        "source_run_id": "astra_v2_notrans_18m_b256",
        "parent_run_id": "autoresearch_astra_v2_notrans_18m_b128",
        "directory": "/root/autoresearch_runs/astra_v2_notrans_18m_b256",
        "label": "北京 astra_v2_notrans_18m_b256 [已停训留档R5232/994M·USER-6d89ad75·R5040 EMA20/256 vs 旧线78/256·有历史模拟器混杂] 17.9M (接R1920·sim_audit_20261219·256e×256h·tr=0·R1921–5232)",
        "short_name": "北京 astra_v2_notrans [停训留档R5232/994M]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autoresearch_runs/astra_v2_wave2_lib/sim_audit_20261219",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_notrans_18m_b128",
        "source_run_id": "astra_v2_notrans_18m_b128",
        "directory": "/root/autoresearch_runs/astra_v2_notrans_18m_b128",
        "label": "北京 astra_v2_notrans_18m_b128 [留档R1920/126M·EMA37.44·无转移对照·全程sim_audit·Stage1] 17.9M (随机初始化R1·sim_audit_20261219·128e×128h·mb=2048·tr=0·R1–1920)",
        "short_name": "北京 astra_v2_notrans [留档Stage1·R1920]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autoresearch_runs/astra_v2_wave2_lib/sim_audit_20261219",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b1024_ent004_mb128k_simfix_harvest_mid0",
        "source_run_id": "astra_v2_18m_b1024_ent004_mb128k_simfix_harvest_mid0",
        "parent_run_id": "autoresearch_astra_v2_18m_b1024_ent004_mb128k_simfix_lr14_mid15",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b1024_ent004_mb128k_simfix_harvest_mid0",
        "label": "北京 astra_v2_18m_b1024_ent004_mb128k_simfix_harvest_mid0 [6.8B→7.2B终局收割·纯自然mid=0%·余弦退火0.2x] 17.9M (接R16000/6.84B·sim_audit_20261219·1024e×256h·128k·16upd/r·LR 1.41e-5→2.83e-6/2.83e-5→5.66e-6·mid=0%·ema=0.9994·R16001–16380)",
        "short_name": "北京 astra_v2 [7.2B终局收割/纯自然mid=0%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autoresearch_runs/astra_v2_wave2_lib/sim_audit_20261219",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b1024_ent004_mb128k_simfix_lr14_mid15",
        "source_run_id": "astra_v2_18m_b1024_ent004_mb128k_simfix_lr14_mid15",
        "parent_run_id": "autoresearch_astra_v2_18m_b1024_ent004_mb128k_simfix_lr14",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b1024_ent004_mb128k_simfix_lr14_mid15",
        "label": "北京 astra_v2_18m_b1024_ent004_mb128k_simfix_lr14_mid15 [留档R16000/6.84B·未见RAW411/EMA409·256gEMA219] 17.9M 渐撤中途15%(R14852–R16000·natHW77.96%·R15720 RAW411/512[80.27%]/EMA409/512·256g EMA219/256[85.55%])",
        "short_name": "北京 astra_v2 [留档6.8B/mid15·未见RAW80.3%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autoresearch_runs/astra_v2_wave2_lib/sim_audit_20261219",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b1024_ent004_mb128k_simfix_lr14",
        "source_run_id": "astra_v2_18m_b1024_ent004_mb128k_simfix_lr14",
        "parent_run_id": "autoresearch_astra_v2_18m_b1024_ent004_mb128k_lr35_warm",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b1024_ent004_mb128k_simfix_lr14",
        "label": "北京 astra_v2_18m_b1024_ent004_mb128k_simfix_lr14 [留档R14851/5.63B·新规则未见76.8%·RAW210] 17.9M 新模拟器11修+余弦降LR(R14269–R14851·natHW76.0%·vmae0.0620·R14580 EMA393/512·R14760 RAW210/256)",
        "short_name": "北京 astra_v2 [留档5.6B新规则/未见76.8%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autoresearch_runs/astra_v2_wave2_lib/sim_audit_20261219",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b1024_ent004_mb128k_lr35_warm",
        "source_run_id": "astra_v2_18m_b1024_ent004_mb128k_lr35_warm",
        "parent_run_id": "autoresearch_astra_v2_18m_b512_ent004_lr25",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b1024_ent004_mb128k_lr35_warm",
        "label": "北京 astra_v2_18m_b1024_ent004_mb128k_lr35_warm [留档R14268/5.02B·未见76.6%] 17.9M 4B扩批2×无冷启动(R13482–R14268·R13740 EMA392/512·R13980 EMA389/RAW387·R14220 RAW198/256)",
        "short_name": "北京 astra_v2 [留档5B扩批2×/未见76.6%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b512_ent004_lr10_mid15",
        "source_run_id": "astra_v2_18m_b512_ent004_lr10_mid15",
        "parent_run_id": "autoresearch_astra_v2_18m_b512_ent004_lr10",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b512_ent004_lr10_mid15",
        "label": "北京 astra_v2_18m_b512_ent004_lr10_mid15 [留档R15508/82.4%·RAW202] 17.9M Stage4a渐撤中途(R14808–R15508·R15000 EMA211/R15360 EMA206 RAW202)",
        "short_name": "北京 astra_v2 [留档Stage4a/82.4%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b512_ent004_lr10",
        "source_run_id": "astra_v2_18m_b512_ent004_lr10",
        "parent_run_id": "autoresearch_astra_v2_18m_b512_ent004_lr25",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b512_ent004_lr10",
        "label": "北京 astra_v2_18m_b512_ent004_lr10 [留档R14807/78.5%·未见75.0%] 17.9M Stage3二次降LR(R13482–R14807·natHW75.1%/R14760 EMA201胜)",
        "short_name": "北京 astra_v2 [留档R14807/78.5%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b512_ent004_lr25",
        "source_run_id": "astra_v2_18m_b512_ent004_lr25",
        "parent_run_id": "autoresearch_astra_v2_18m_b512_ent004",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b512_ent004_lr25",
        "label": "北京 astra_v2_18m_b512_ent004_lr25 [留档R13481/75.8%·未见73.8%] 17.9M Stage2余弦降LR(R11292–R13481·natHW70.2%/R12720 EMA194胜)",
        "short_name": "北京 astra_v2 [留档R13481/75.8%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b512_ent004",
        "source_run_id": "astra_v2_18m_b512_ent004",
        "parent_run_id": "autoresearch_astra_v2_18m_b512",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b512_ent004",
        "label": "北京 astra_v2_18m_b512_ent004 [留档R11291/71.1%·未见64.8%] 17.9M 均匀熵退火(R10249–R11291·natHW57.6%/R10800 EMA182胜)",
        "short_name": "北京 astra_v2 [留档R11291/71.1%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b512",
        "source_run_id": "astra_v2_18m_b512",
        "parent_run_id": "autoresearch_astra_v2_18m_b256",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b512",
        "label": "北京 astra_v2_18m_b512 [留档R10248/70.3%] 17.9M 扩槽扩批(R9516–R10248·R9960 EMA180胜70.31%/R9840 CPU180胜)",
        "short_name": "北京 astra_v2 [留档R10248/70.3%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b256",
        "source_run_id": "astra_v2_18m_b256",
        "parent_run_id": "autoresearch_astra_v2_18m_b128",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b256",
        "label": "北京 astra_v2_18m_b256 [留档R9515/60.2%] 17.9M 中段主线(R1921–R9515·EMA154胜60.16%/raw137胜53.52%)",
        "short_name": "北京 astra_v2 [留档R9515/60.2%]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_v2_18m_b128",
        "source_run_id": "astra_v2_18m_b128",
        "directory": "/root/autoresearch_runs/astra_v2_18m_b128",
        "label": "北京 astra_v2_18m_b128 [6.3-v2] 17.9M 门禁冷启动(收官R1920/126M·EMA A2=171/A3=15/fl=42.35超V48)",
        "short_name": "北京 astra_v2 [R1920过Gate1]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_18m_r3600_full",
        "source_run_id": "astra_18m_r3600_full",
        "parent_run_id": "autoresearch_astra_18m",
        "directory": "/root/autoresearch_runs/astra_18m_r3600_full",
        "label": "北京 astra_18m_r3600_full [6.3-v2] 17.9M R3600全量PPO分支A(停R3981留档·R3960 4GPU EMA 49/NS 44)",
        "short_name": "北京 astra_full [停R3981]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_astra_18m",
        "source_run_id": "astra_18m",
        "directory": "/root/autoresearch_runs/astra_18m",
        "label": "北京 astra_18m [6.3-v2] 17.9M 纯无搜索单阶段从头训练(暂停R3647·R3600 WMT EMA 50胜分叉点)",
        "short_name": "北京 astra_18m [分叉R3600/50胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v76_outcome_slots_31m",
        "source_run_id": "v76_outcome_slots_31m",
        "directory": "/root/autoresearch_runs/v76_outcome_slots_31m",
        "label": "北京 v76_outcome_slots_31m [6.3-v2] 31.3M 纯无搜索终局RL+逐敌人槽位共享动力学(收官R360/WMT EMA 174胜·4GPU 176)",
        "short_name": "北京 v76 [6.3-v2 留档174胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v77_outcome_replay_31m",
        "source_run_id": "v77_outcome_replay_31m",
        "directory": "/root/autoresearch_runs/v77_outcome_replay_31m",
        "label": "北京 v77_outcome_replay_31m [6.3-v2] 31.3M 同构建纯碎心RL基线对照(收官R360/WMT EMA 168胜·4面板1322/2048)",
        "short_name": "北京 v77 [6.3-v2 留档168胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v74_outcome_product_31m",
        "source_run_id": "v74_outcome_product_31m",
        "directory": "/root/autoresearch_runs/v74_outcome_product_31m",
        "label": "北京 v74_outcome_product_31m [6.3-v2] 31.7M 主干玩家×动作乘法交互残差(收官R360/WMT EMA 160胜·搜174·D+E 685)",
        "short_name": "北京 v74 [6.3-v2 留档160/D+E685]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v67_outcome_branches_31m",
        "source_run_id": "v67_outcome_branches_31m",
        "directory": "/root/autoresearch_runs/v67_outcome_branches_31m",
        "label": "北京 v67_outcome_branches_31m [6.3-v2] 31.3M 纯碎心RL+events+25%未选动作分支覆盖(收官R360/4GPU NS 164·EMA 162)",
        "short_name": "北京 v67 [6.3-v2 留档164胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v66_outcome_changes_31m",
        "source_run_id": "v66_outcome_changes_31m",
        "directory": "/root/autoresearch_runs/v66_outcome_changes_31m",
        "label": "北京 v66_outcome_changes_31m [6.3-v2] 31.3M 纯碎心RL+新动力学目标events(收官R360/EMA 166胜·D+E 642/搜712)",
        "short_name": "北京 v66 [6.3-v2 留档166胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v60_outcome_memory_31m",
        "source_run_id": "v60_outcome_memory_31m",
        "directory": "/root/autoresearch_runs/v60_outcome_memory_31m",
        "label": "北京 v60_outcome_memory_31m [6.3-v2] 31.3M 纯碎心RL+公开事件记忆+joint512(收官R360/WMT raw 172胜·EMA 155胜)",
        "short_name": "北京 v60 [6.3-v2 留档172胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v59_outcome_temperature_31m",
        "source_run_id": "v59_outcome_temperature_31m",
        "directory": "/root/autoresearch_runs/v59_outcome_temperature_31m",
        "label": "北京 v59_outcome_temperature_31m [6.3-v2] 31.3M 纯碎心RL+全局降温T=0.7(收官R360/WMT EMA 171胜·4GPU 170胜)",
        "short_name": "北京 v59 [6.3-v2 留档171胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v58_outcome_suffix_31m",
        "source_run_id": "v58_outcome_suffix_31m",
        "directory": "/root/autoresearch_runs/v58_outcome_suffix_31m",
        "label": "北京 v58_outcome_suffix_31m [6.3-v2] 31.3M 纯碎心RL+8%随机扰动仅训后缀(收官R360/4GPU EMA 171胜·WMT 169胜)",
        "short_name": "北京 v58 [6.3-v2 留档171胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v57_outcome_rl_31m",
        "source_run_id": "v57_outcome_rl_31m",
        "directory": "/root/autoresearch_runs/v57_outcome_rl_31m",
        "label": "北京 v57_outcome_rl_31m [6.3-v2] 31.3M 纯碎心终局RL(收官R360/WMT EMA 173胜·NS 170胜)",
        "short_name": "北京 v57 [6.3-v2 留档173胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v56_kl_tail_rl_31m",
        "source_run_id": "v56_kl_tail_rl_31m",
        "directory": "/root/autoresearch_runs/v56_kl_tail_rl_31m",
        "label": "北京 v56_kl_tail_rl_31m [6.3-v2] 31.3M KL锚定尾概率RL对照(收官R360/NS 171胜·融合173胜)",
        "short_name": "北京 v56 [6.3-v2 留档]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v55_kl_tail_rl_31m",
        "source_run_id": "v55_kl_tail_rl_31m",
        "directory": "/root/autoresearch_runs/v55_kl_tail_rl_31m",
        "label": "北京 v55_kl_tail_rl_31m [Neon4] 31.3M Gen-1 KL锚定尾概率RL(收官R360/EMA 162胜·Soup 169胜)",
        "short_name": "北京 v55 [Neon4留档]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v53_tail_rl_31m",
        "source_run_id": "v53_tail_rl_31m",
        "directory": "/root/autoresearch_runs/v53_tail_rl_31m",
        "label": "北京 v53_tail_rl_31m [Neon4] 31.3M精确尾概率RL对照(tail_adv=0.75·EMA采样·留档R242/160胜)",
        "short_name": "北京 v53 [Neon4留档]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v50b_rl_31m",
        "source_run_id": "v50b_rl_31m",
        "directory": "/root/autoresearch_runs/v50b_rl_31m",
        "label": "北京 v50b_rl_31m [Neon4] 31.3M扩容常规RL对照(8L512·μP步长lr2e-5/4e-5·留档R372)",
        "short_name": "北京 v50b [Neon4留档]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v50_rl_31m",
        "source_run_id": "v50_rl_31m",
        "directory": "/root/autoresearch_runs/v50_rl_31m",
        "label": "北京 v50_rl_31m [Neon4] 31.3M扩容初版(未缩放LR KL过冲·留档R62对照)",
        "short_name": "北京 v50 [Neon4留档R62]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v49a_ema_heart",
        "source_run_id": "v49a_ema_heart",
        "directory": "/root/autoresearch_runs/v49a_ema_heart",
        "label": "北京 v49a_ema_heart [Neon4] 碎心对齐+EMA采样对照(512e·init自v48iw→留档R123/153胜)",
        "short_name": "北京 v49a [Neon4留档]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v48iw_512",
        "source_run_id": "v48iw_512",
        "parent_run_id": "autoresearch_v48gw_512",
        "directory": "/root/autoresearch_runs/v48iw_512",
        "label": "北京 v48iw_512 [6.3] 纯合规原LR长训(512e×256h·1ep·留档R10800/161胜62.89%)",
        "short_name": "北京 v48iw [6.3留档161胜]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v48h_lr",
        "source_run_id": "v48h_lr",
        "parent_run_id": "autoresearch_v48gw_512",
        "directory": "/root/autoresearch_runs/v48h_lr",
        "label": "北京 v48h_lr [6.3] 纯合规降学习率对照(512e·LR→3.3e-5·接v48gw R9840→留档R10320/159胜)",
        "short_name": "北京 v48h [6.3留档降LR]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v48gw_512",
        "source_run_id": "v48gw_512",
        "parent_run_id": "autoresearch_v48f_512",
        "directory": "/root/autoresearch_runs/v48gw_512",
        "label": "北京 v48gw_512 [6.3] 纯合规单遍PPO加宽长训(512e×256h·接v48f R9360→留档R10320/2.64B)",
        "short_name": "北京 v48gw [6.3留档2.64B]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v48f_512",
        "source_run_id": "v48f_512",
        "parent_run_id": "autoresearch_v48e_one",
        "directory": "/root/autoresearch_runs/v48f_512",
        "label": "北京 v48f_512 [6.3] 纯合规单遍PPO加宽对照(512e×256h=524k/r·接v48e R9120→留档R9360/2.14B)",
        "short_name": "北京 v48f [6.3留档2.14B]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v48e_one",
        "source_run_id": "v48e_one",
        "parent_run_id": "autoresearch_v48d_one",
        "directory": "/root/autoresearch_runs/v48e_one",
        "label": "北京 v48e_one [6.3] 纯合规单遍PPO长训(1ep·16k·LR=6e-5·接v48d R7440→留档R9600/2.14B)",
        "short_name": "北京 v48e [6.3留档2.14B]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v48d_one",
        "source_run_id": "v48d_one",
        "parent_run_id": "autoresearch_v48c_fast",
        "directory": "/root/autoresearch_runs/v48d_one",
        "label": "北京 v48d_one [6.3] 纯合规单遍PPO(1ep·16k·LR→6e-5·接v48c R6720→留档R7440)",
        "short_name": "北京 v48d [6.3留档1.57B]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v48c_fast",
        "source_run_id": "v48c_fast",
        "parent_run_id": "autoresearch_v48b_scale",
        "directory": "/root/autoresearch_runs/v48c_fast",
        "label": "北京 v48c_fast [6.3] 纯合规续训(异步观测+ragged160·接v48b R5340→留档R7200/1.51B)",
        "short_name": "北京 v48c [6.3留档1.5B]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v48b_scale",
        "source_run_id": "v48b_scale",
        "parent_run_id": "autoresearch_v48_public",
        "directory": "/root/autoresearch_runs/v48b_scale",
        "label": "北京 v48b_scale [6.3] 纯合规扩容(无推演·无caux·一步公开转移+32k·接v48 R1920→留档R5340)",
        "short_name": "北京 v48b [6.3留档1B]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v48_public",
        "source_run_id": "v48_public",
        "directory": "/root/autoresearch_runs/v48_public",
        "label": "北京 v48_public [6.3] 纯合规父线(无推演·无caux·一步公开转移·留档R1920)",
        "short_name": "北京 v48 [6.3父线]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v47_transition",
        "source_run_id": "v47_transition",
        "parent_run_id": "autoresearch_v45_base",
        "directory": "/root/autoresearch_runs/v47_transition",
        "label": "北京 v47_transition [6.3] 一步公开观测增量对照(接v45 R1920→R2520)",
        "short_name": "北京 v47 [6.3转移]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v47b_batch",
        "source_run_id": "v47b_batch",
        "parent_run_id": "autoresearch_v45_base",
        "directory": "/root/autoresearch_runs/v47b_batch",
        "label": "北京 v47b_batch [6.3] 32k大批对照(接v45 R1920→R2520)",
        "short_name": "北京 v47b [6.3大批]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v46_asinh",
        "source_run_id": "v46_asinh",
        "parent_run_id": "autoresearch_v45_base",
        "directory": "/root/autoresearch_runs/v46_asinh",
        "label": "北京 v46_asinh [6.3] 无状态asinh压尾对照(接v45 R1920→R2520)",
        "short_name": "北京 v46 [6.3压尾]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v45b_control",
        "source_run_id": "v45b_control",
        "parent_run_id": "autoresearch_v45_base",
        "directory": "/root/autoresearch_runs/v45b_control",
        "label": "北京 v45b_control [6.3] 纯合规小批对照组(接v45 R1920→R2520)",
        "short_name": "北京 v45b [6.3对照]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "autoresearch_v45_base",
        "source_run_id": "v45_base",
        "directory": "/root/autoresearch_runs/v45_base",
        "label": "北京 v45_base [6.3] 纯合规去推演基座(无caux·统一熵·留档R1920)",
        "short_name": "北京 v45 [6.3基座]",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/sts-rl-autoresearch/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v44b_planb_256e256h_mb4k_32k_lr75_mid35_from_r1920",
        "parent_run_id": "stage2_ddp4_v44_ad_tsallis_nocaux_6L256_lr15_128e128h_8k_2ep",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v44b_planb_256e256h_mb4k_32k_lr75_mid35_from_r1920",
        "label": "北京 v44b Plan B 20% MFU(无caux·256e×256h/32k/mb4k·LR→7.5e-5·mid=35%·接R1920)",
        "short_name": "北京 v44b(无caux·PlanB)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v44_ad_tsallis_nocaux_6L256_lr15_128e128h_8k_2ep",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v44_ad_tsallis_nocaux_6L256_lr15_128e128h_8k_2ep",
        "label": "北京 v44 关战斗辅助头重训(caux=0.0+Tsallis q=2·128e×128h/8k·留档R1920)",
        "short_name": "北京 v44(无caux·65k)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v43d_qcap_from_r4320",
        "parent_run_id": "stage2_ddp4_v43d_planb_256e256h_mb8k_32k_from_r2520",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v43d_qcap_from_r4320",
        "label": "北京 v43d R4320无损续训(战斗Q+S双护栏·停R5640/1.02B·EMA HW=44[17.2%] fl=47.15)",
        "short_name": "北京 v43d(停R5640对照)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v43d_planb_256e256h_mb8k_32k_from_r2520",
        "parent_run_id": "stage2_ddp4_v43c_dr8_h256_lr75_from_r1920",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v43d_planb_256e256h_mb8k_32k_from_r2520",
        "label": "北京 v43d R2520无损扩容(方案B·256e×256h[262k]+32k大Batch·R4326 OOM/R4320分支)",
        "short_name": "北京 v43d(R4320分支)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v43c_dr8_h256_lr75_from_r1920",
        "parent_run_id": "stage2_ddp4_v43b_mid35_uses2_from_r1440",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v43c_dr8_h256_lr75_from_r1920",
        "label": "北京 v43c R1920无损热升(DR#8降噪阶梯①·H=256[131k]+LR7.5e-5·停R2601/R2520分支)",
        "short_name": "北京 v43c(停R2601)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v43b_mid35_uses2_from_r1440",
        "parent_run_id": "stage2_ddp4_v43_ad_tsallis_caux_6L256_lr15_128e128h_8k_2ep",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v43b_mid35_uses2_from_r1440",
        "label": "北京 v43b R1440无损热升(中后期在途池35% uses=2·停R1948/R1920分支)",
        "short_name": "北京 v43b(停R1948)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v43_ad_tsallis_caux_6L256_lr15_128e128h_8k_2ep",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v43_ad_tsallis_caux_6L256_lr15_128e128h_8k_2ep",
        "label": "北京 v43 纯全流程父线(Tsallis q=2+combat_aux+LR1.5e-4·停R1503/R1440分支)",
        "short_name": "北京 v43(全流程父线)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v42b_ent010_005_from_r240",
        "parent_run_id": "stage2_ddp4_v42_ad_ladder_6L256_zscore_128e128h_8k_2ep",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v42b_ent010_005_from_r240",
        "label": "北京 v42b AlphaDefect风格纯RL对照(R240无损滑降ent 0.015/0.003·停R1135/留档R960)",
        "short_name": "北京 v42b(停R1135对照)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v42_ad_ladder_6L256_zscore_128e128h_8k_2ep",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v42_ad_ladder_6L256_zscore_128e128h_8k_2ep",
        "label": "北京 v42 AlphaDefect风格初版(ent 0.05/0.01·停R291对照)",
        "short_name": "北京 v42(停R291)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v41b_vstd25_from_r1200",
        "parent_run_id": "stage2_ddp4_v41b_static25_gmac_decoupled_256e_16st_mb2k_nomid_cent08_fl002_8000r",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v41b_vstd25_from_r1200",
        "label": "北京 v41b-vstd25 R1200分支(方案一Critic σ(s)阻尼缩放α=0.25·停R1320对照)",
        "short_name": "北京 v41b-vstd25(停R1320)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v41b_static25_gmac_decoupled_256e_16st_mb2k_nomid_cent08_fl002_8000r",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v41b_static25_gmac_decoupled_256e_16st_mb2k_nomid_cent08_fl002_8000r",
        "label": "北京 v41b 修复战斗熵(c_ent=0.0096+log_floor=0.002)+小批高MFU+解耦Critic(对照停R1266)",
        "short_name": "北京 v41b 对照",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v41_static25_gmac_decoupled_256e_16st_mb2k_nomid_8000r",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v41_static25_gmac_decoupled_256e_16st_mb2k_nomid_8000r",
        "label": "北京 v41 类AlphaDefect小批+关中途续打+Token预算(停R180对照)",
        "short_name": "北京 v41(停R180)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v40_static25_gmac_decoupled_32st_hlfix_mid125_2000r",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v40_static25_gmac_decoupled_32st_hlfix_mid125_2000r",
        "label": "北京 v40 解耦Critic(4L384)+32步+HL冷启动修复(停R10对照)",
        "short_name": "北京 v40(停R10)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v39_static25_gmac_decoupled_16st_mid125_2000r",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v39_static25_gmac_decoupled_16st_mid125_2000r",
        "label": "北京 v39 解耦Critic(4L384)+16步行打散(停R34对照)",
        "short_name": "北京 v39(停R34)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v38_static25_gmac_sr_l1adv_2000r",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v38_static25_gmac_sr_l1adv_2000r",
        "label": "北京 v38 GMAC-SR(λ)+EMA-L1(共享主干·停R315对照)",
        "short_name": "北京 v38(停R315)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v37_static25_l1adv_symlog_mid25_2000r",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v37_static25_l1adv_symlog_mid25_2000r",
        "label": "北京 v37 静态25:1+EMA-L1优势(标量自举·停对照)",
        "short_name": "北京 v37(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v36_static25_symlog_mid25_2000r",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v36_static25_symlog_mid25_2000r",
        "label": "北京 v36 静态25:1心脏(L2优势·停R346对照)",
        "short_name": "北京 v36(停R346)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v35d_from_r480_cont0697_lowslope_262k",
        "parent_run_id": "stage2_ddp4_v35_600m_4L_4096e_64k_ep1_mri_sr125",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v35d_from_r480_cont0697_lowslope_262k",
        "label": "北京 v35d R480连续0.697低斜率+低LR(停R610)",
        "short_name": "北京 v35d(停R610)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v35e_from_r480_exactlr_cont0697_lowslope_262k",
        "parent_run_id": "stage2_ddp4_v35_600m_4L_4096e_64k_ep1_mri_sr125",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v35e_from_r480_exactlr_cont0697_lowslope_262k",
        "label": "北京 v35e R480原LR(2.3e-4)单变量对照(R499 OOM停)",
        "short_name": "北京 v35e 原LR(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v35c_from_r480_pureheart_refkl_262k",
        "parent_run_id": "stage2_ddp4_v35_600m_4L_4096e_64k_ep1_mri_sr125",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v35c_from_r480_pureheart_refkl_262k",
        "label": "北京 v35c R480直切纯心脏+冻结R480教师(停)",
        "short_name": "北京 v35c(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v35b_from_r480_smooth_pureheart_262k",
        "parent_run_id": "stage2_ddp4_v35_600m_4L_4096e_64k_ep1_mri_sr125",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v35b_from_r480_smooth_pureheart_262k",
        "label": "北京 v35b R480连续平滑退火(R496停)",
        "short_name": "北京 v35b(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v35_600m_4L_4096e_64k_ep1_mri_sr125",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v35_600m_4L_4096e_64k_ep1_mri_sr125",
        "label": "北京 v35 1.2B 4Lx384+4096槽+64k→131k→262k+1ep+MRI",
        "short_name": "北京 v35 4L",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v34_600m_512h_512e_16st_ep1_mri_sr125",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v34_600m_512h_512e_16st_ep1_mri_sr125",
        "label": "北京 v34 600M H=512+512槽+16st+1ep(停R420)",
        "short_name": "北京 v34 H512",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v32_600m_128h_ep3_mri_sr125",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v32_600m_128h_ep3_mri_sr125",
        "label": "北京 v32 H=128+3ep+MRI(R120停)",
        "short_name": "北京 v32(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v31_600m_512h_16st_uregfix_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v31_600m_512h_16st_uregfix_ppo",
        "label": "北京 v31 600M(完跑R1144)",
        "short_name": "北京 v31(完)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v30_600m_512h_2048e_slotgrp_cmap_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v30_600m_512h_2048e_slotgrp_cmap_ppo",
        "label": "北京 v30 600M 64步/轮(停R230)",
        "short_name": "北京 v30(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v29_600m_slotgrp_cmap_2048e_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v29_600m_slotgrp_cmap_2048e_ppo",
        "label": "北京 v29 600M H=128(停R240)",
        "short_name": "北京 v29(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v28_600m_shared128_pema_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v28_600m_shared128_pema_ppo",
        "label": "北京 v28 600M 共享128线+PEMA",
        "short_name": "北京 v28 600M",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v27_600m_decoupled_linear_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v27_600m_decoupled_linear_ppo",
        "label": "北京 v27 600M 解耦(停R128)",
        "short_name": "北京 v27(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v26_600m_balanced_meta_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v26_600m_balanced_meta_ppo",
        "label": "北京 v26 600M 共享主干(停R126)",
        "short_name": "北京 v26(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v25b_high_density_ema_pure_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v25b_high_density_ema_pure_ppo",
        "label": "北京 v25b 高频稳态 EMA",
        "short_name": "北京 v25b 高频稳态",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v25_high_density_ema_pure_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v25_high_density_ema_pure_ppo",
        "label": "北京 v25 高频(停R118)",
        "short_name": "北京 v25(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v24_hlgauss_pure_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v24_hlgauss_pure_ppo",
        "label": "北京 v24 HL-Gauss",
        "short_name": "北京 v24 HL-Gauss",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v23_pure_ppo_24h",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v23_pure_ppo_24h",
        "label": "北京 v23 Softplus",
        "short_name": "北京 v23 Softplus",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v2aligned_pure_ppo_24h",
        "directory": "/root/autodl-tmp/sts-rl-2-v22/runs/stage2_ddp4_v2aligned_pure_ppo_24h",
        "label": "北京 v22 四卡纯 PPO",
        "short_name": "北京 v22 纯 PPO",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v22/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
)


def _format_bjt(epoch_sec: float | None) -> str | None:
    if epoch_sec is None or epoch_sec <= 0:
        return None
    return datetime.fromtimestamp(float(epoch_sec), tz=BJT).strftime("%Y-%m-%dT%H:%M")


def sanitize_text(value: str) -> str:
    """Strip credentials, IPv4 addresses, SSH lines, and internal filesystem paths."""
    if _SENSITIVE_RE.search(value) or _SSH_CMD_RE.search(value):
        return "[redacted]"
    cleaned = _IPV4_RE.sub("[ip]", value)
    cleaned = _ABS_PATH_RE.sub("[path]", cleaned)
    return cleaned


def sanitize_public_payload(obj):
    """Recursively sanitize a monitor JSON object before public publication."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_public_payload(item) for item in obj]
    if isinstance(obj, dict):
        out = {}
        for key, val in obj.items():
            # Never emit internal error strings, SSH config, or raw filesystem paths
            if key in ("poll_error", "ssh", "root", "directory", "native_dir", "native_preload", "python"):
                if key == "poll_error":
                    out[key] = None
                continue
            out[key] = sanitize_public_payload(val)
        return out
    return obj


def _ssh_base(host_alias: str, ssh_config: Path) -> list[str]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if ssh_config and ssh_config.is_file():
        cmd.extend(["-F", str(ssh_config)])
    cmd.append(host_alias)
    return cmd


def _detect_start_epoch_remote(host_alias: str, ssh_config: Path, python_bin: str, directories: list[str]) -> dict[str, float | None]:
    """Read earliest training timestamp per run directory in a single SSH call."""
    script = (
        "import json, os\n"
        "from pathlib import Path\n"
        f"dirs = {directories!r}\n"
        "out = {}\n"
        "for d in dirs:\n"
        "    p = Path(d)\n"
        "    if not p.is_dir():\n"
        "        out[d] = None\n"
        "        continue\n"
        "    cands = []\n"
        "    for name in ('launch_manifest.json', 'stage2_r010.pt', 'stage2_r020.pt', 'rounds.jsonl', 'train.log', 'history.json'):\n"
        "        f = p / name\n"
        "        if f.is_file():\n"
        "            st = f.stat()\n"
        "            cands.append(st.st_mtime)\n"
        "    out[d] = min(cands) if cands else p.stat().st_mtime\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [*_ssh_base(host_alias, ssh_config), python_bin, "-"],
        input=script.encode(),
        capture_output=True,
        timeout=25,
    )
    if proc.returncode != 0:
        return {}
    return json.loads(proc.stdout)


def attach_block_samples(run: dict, samples: dict) -> None:
    """Join CPU holdouts by exact run, round and global step, without filling gaps."""
    if samples.get("run_id") != run.get("run_id") or not run.get("run_id"):
        return
    by_round = {r["rollout_round"]: r for r in run.get("rows", [])}
    def integer(x, lo=0):
        return type(x) is int and x >= lo

    def finite(x, hi=100000):
        return type(x) in (float, int) and 0 <= x <= hi

    for group in ("rollout", "transfer"):
        for item in samples.get(group, []):
            row = by_round.get(item.get("round"))
            if (row is None or not integer(item.get("steps"), 1)
                    or row.get("global_timesteps") != item["steps"] or not integer(item.get("games"), 1)):
                continue
            tag = "v2/" + group + "_block_"
            # No unchecked keys or opaque data from the archive reach the public response.
            point = {tag + "games": item["games"]}
            if group == "transfer":
                for model in ("raw", "ema"):
                    for name, high in (("acc", 1), ("mae", 100000)):
                        k = model + "_" + name
                        if finite(item.get(k), high):
                            point[tag + k] = item[k]
                if item["games"] == 32 and len(point) == 5:
                    row.update(point)
                continue
            for prefix in ("", "cf_"):
                n = item.get(prefix + "n")
                if not integer(n, 1):
                    break
                point[tag + prefix + "n"] = n
                for model in ("raw", "ema", "g1", "r7"):
                    k = prefix + model + "_"
                    h, e = item.get(k + "hits"), item.get(k + "mae")
                    if integer(h) and h <= n and finite(e):
                        point[tag + k + "hits"] = h
                        point[tag + k + "acc"] = h / n
                        point[tag + k + "mae"] = e
            if not all(tag + key + "_acc" in point for key in ("raw", "ema", "cf_raw", "cf_ema")):
                continue
            for name in ("fnp", "barricade"):
                if integer(item.get(name)) and item[name] <= item["n"]:
                    point[tag + name + "_rate"] = item[name] / item["n"]
            row.update(point)


def fetch_beijing_run(
    run_spec: dict,
    *,
    host_alias: str = "BJ4-5090",
    ssh_config: Path = DEFAULT_BJ4_SSH_CONFIG,
    start_bjt: str | None = None,
) -> dict:
    """Fetch and project one Beijing Stage 2 run via tools.stage2_monitor."""
    src = inspect.getsource(read_remote)
    script = (
        f"{src}\nimport gzip, json, sys\n"
        f"data = read_remote({run_spec['directory']!r}, rolling_latest={bool(run_spec.get('rolling_latest'))})\n"
        "sys.stdout.buffer.write(gzip.compress(json.dumps(data, separators=(',', ':')).encode(), 1))\n"
    )
    proc = subprocess.run(
        [*_ssh_base(host_alias, ssh_config), run_spec["python"], "-"],
        input=script.encode(),
        capture_output=True,
        timeout=35,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to read {run_spec['run_id']} from {host_alias}")
    raw = json.loads(gzip.decompress(proc.stdout))
    checked_at = time.time()
    ref = {
        "run_id": run_spec["run_id"],
        "label": run_spec["label"],
        "ascension": int(run_spec.get("ascension", 20)),
    }
    if "source_run_id" in run_spec:
        ref["source_run_id"] = run_spec["source_run_id"]
    projected = project(ref, raw)
    if run_spec.get("block_samples"):
        sample_file = Path(__file__).resolve().parents[1] / "research/monitor-8773/ironclad-block-samples.json"
        if sample_file.is_file():
            attach_block_samples(projected, json.loads(sample_file.read_text(encoding="utf8")))
    alive_flags = [bool(r.get("alive")) for r in projected.get("ranks", [])]
    is_running = bool(alive_flags) and any(alive_flags)
    activity = {
        "state": "running" if is_running else "stopped",
        "source": "ranks" if is_running else "archive",
        "checked_at": checked_at,
    }
    projected["training_activity"] = activity
    for key in ("run_aliases", "default_peer"):
        if key in run_spec:
            projected[key] = run_spec[key]
    projected["training_short_name"] = run_spec.get("short_name") or run_spec["label"]
    if start_bjt:
        projected["training_start_bjt"] = start_bjt
    projected["archived"] = not is_running
    projected["inventory_available"] = False
    return projected


def _sample_inventory_rows(all_rows: list[dict], max_rows: int) -> list[dict]:
    """Select up to max_rows with balanced live & completed quotas (wins & high floors first)."""
    if max_rows <= 0 or not all_rows:
        return []
    live = sorted(
        (r for r in all_rows if not r.get("terminal")),
        key=lambda r: (-(r.get("floor") or 0), r.get("rank", 0), r.get("slot", 0)),
    )
    completed = sorted(
        (r for r in all_rows if r.get("terminal")),
        key=lambda r: (
            r.get("result") != "won",
            -(r.get("floor") or 0),
            -(r.get("finished_at") or 0.0),
            r.get("rank", 0),
            r.get("slot", 0),
        ),
    )
    if not completed:
        return live[:max_rows]
    if not live:
        return completed[:max_rows]
    live_quota = max_rows // 2
    term_quota = max_rows - live_quota
    take_live = min(len(live), live_quota)
    take_term = min(len(completed), term_quota)
    rem = max_rows - take_live - take_term
    if rem > 0:
        extra_live = min(len(live) - take_live, rem)
        take_live += extra_live
        rem -= extra_live
    if rem > 0:
        take_term += min(len(completed) - take_term, rem)
    return live[:take_live] + completed[:take_term]


def fetch_beijing_inventory(
    run_spec: dict,
    projected: dict,
    *,
    host_alias: str = "BJ4-5090",
    ssh_config: Path = DEFAULT_BJ4_SSH_CONFIG,
    max_rows: int = 128,
    allow_latest_rolling: bool = False,
) -> dict | None:
    """Extract sanitized on-demand deck/relic inventory snapshot for the latest committed checkpoint."""
    ranks = projected.get("ranks") or []
    saved = min((int(r.get("saved_round") or 0) for r in ranks), default=0)
    rows_list = projected.get("rows") or []
    saved_row = next(
        (r for r in rows_list if int(r.get("rollout_round") or 0) == saved),
        None,
    )
    use_rolling = bool(run_spec.get("rolling_latest"))
    if use_rolling and (not ranks or not rows_list):
        return None
    if not use_rolling and (saved <= 0 or saved_row is None):
        if not allow_latest_rolling or not ranks or not rows_list:
            return None
        use_rolling = True
    world = len(ranks)
    preload = f"export LD_PRELOAD={shlex.quote(run_spec['native_preload'])}\n" if run_spec.get("native_preload") else ""
    native_dir = shlex.quote(run_spec["native_dir"])
    src = inspect.getsource(read_checkpoint_inventories)
    if use_rolling:
        read_expr = (
            "from pathlib import Path as _P\n"
            "import torch; torch.set_num_threads(1)\n"
            "import re as _re\n"
            f"_latest = (_P({run_spec['directory']!r}) / 'latest').resolve()\n"
            "if not _latest.is_dir(): raise FileNotFoundError('latest rolling dir missing')\n"
            "_common = None\n"
            f"for _rk in range({world}):\n"
            "    _rs = {int(_m.group(1)) for _f in (_latest / f'rank{_rk}').glob('stage2_r*.pt') "
            "if (_m := _re.fullmatch(r'stage2_r(\\d+)\\.pt', _f.name))}\n"
            "    _common = _rs if _common is None else (_common & _rs)\n"
            "if not _common: raise FileNotFoundError('no common rolling round')\n"
            f"data = read_checkpoint_inventories(str(_latest), max(_common), {world})\n"
            "_row_path = _latest / 'rounds.jsonl'\n"
            "if _row_path.is_file():\n"
            "    _row = json.loads(_row_path.read_bytes().splitlines()[-1])\n"
            "    if _row['round'] == data['round']: data['global_step'] = _row['global_timesteps']\n"
        )
    else:
        read_expr = f"data = read_checkpoint_inventories({run_spec['directory']!r}, {saved}, {world})\n"
    script = (
        f"{preload}"
        "export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        f"export PYTHONPATH={native_dir}\n"
        f"nice -n 15 {shlex.quote(run_spec['python'])} - <<'PY_INV'\n"
        f"{src}\n"
        "import gzip, json, sys\n"
        f"{read_expr}"
        "sys.stdout.buffer.write(gzip.compress(json.dumps(data, separators=(',', ':')).encode(), compresslevel=1))\n"
        "PY_INV\n"
    )
    proc = subprocess.run(
        [*_ssh_base(host_alias, ssh_config), "bash", "-se"],
        input=script.encode(),
        capture_output=True,
        timeout=90,
    )
    if proc.returncode != 0:
        return None
    data = json.loads(gzip.decompress(proc.stdout))
    snap_round = int(data.get("round") or saved)
    if saved_row is None or int(saved_row.get("rollout_round") or 0) != snap_round:
        saved_row = next(
            (r for r in rows_list if int(r.get("rollout_round") or 0) == snap_round),
            None,
        )
    if saved_row is None and not data.get("global_step"):
        return None
    if saved_row is not None and data.get("global_step", saved_row["global_timesteps"]) != saved_row["global_timesteps"]:
        raise ValueError("rolling snapshot and curve refer to different steps")
    all_rows = data["rows"]
    means = inventory_means(all_rows)
    if saved_row is not None:
        saved_row.update({"v2/inventory_" + k: v for k, v in means.items()})
    sampled = _sample_inventory_rows(all_rows, max_rows)
    total_terminal = sum(1 for r in all_rows if r.get("terminal"))
    total_live = len(all_rows) - total_terminal
    sampled_terminal = sum(1 for r in sampled if r.get("terminal"))
    now = time.time()
    return sanitize_public_payload(
        {
            "schema_version": 2,
            "kind": "v2_training_inventories",
            "run_id": projected["run_id"],
            "label": f"A{projected['ascension']} · {projected['label']}",
            "rollout_round": snap_round,
            "global_step": saved_row["global_timesteps"] if saved_row is not None else data["global_step"],
            "captured_at": data["captured_at"],
            "updated_at": now,
            "present_ranks": list(range(world)),
            "total_ranks": world,
            "complete": True,
            "last_complete_round": snap_round,
            "total_snapshot_slots": len(all_rows),
            # All live slots, before trajectory sampling. A rolling generation
            # can advance beyond the last published curve during collection.
            **({"slot_means": means} if use_rolling else {}),
            "total_live_slots": total_live,
            "total_terminal_slots": total_terminal,
            "rows": sampled,
            "terminal_count": sampled_terminal,
            "checkpoint_snapshot": True,
            "stale": not any(bool(r.get("alive")) for r in ranks),
            "catalog": build_inventory_catalog(sampled, data.get("catalog")),
        }
    )


_ALLOWED_ARCHIVE_TOP_KEYS = frozenset(
    {
        "run_id",
        "label",
        "training_short_name",
        "training_start_bjt",
        "monitor_kind",
        "ascension",
        "iteration_steps",
        "rollout_mode",
        "branch_round",
        "branch_step",
        "updated_at",
        "training_activity",
        "training_curve_scopes",
        "ranks",
        "rows",
    }
)
_ALLOWED_ARCHIVE_ROW_KEYS = frozenset(
    {
        "rollout_round",
        "global_timesteps",
        "ascension",
        "training_source",
        "training_win_scope",
        "training_games",
        "training_wins",
        "training_win_rate",
        "iteration_wall_sec",
        "rollout_sec",
        "backward_sec",
        "sync_sec",
        "checkpoint_sec",
        "optimizer_steps",
        "transitions_global",
        "completed_full_games_global",
        "games_per_rollout_global",
    }
)
_ALLOWED_ARCHIVE_ROW_PREFIXES = ("v2/", "game/", "upper/", "pure_rl/", "episode_rollout/", "sts2/", "token/")
_ALLOWED_RANK_KEYS = frozenset({"rank", "alive", "saved_round", "reported_round"})


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant in history archive: {token}")


def _is_finite_scalar(val) -> bool:
    if val is None or isinstance(val, (bool, int, str)):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _project_archive_row(row: dict) -> dict | None:
    if not isinstance(row, dict):
        return None
    r = row.get("rollout_round")
    if type(r) is not int or r <= 0:
        return None
    out: dict = {}
    for k, v in row.items():
        if not isinstance(k, str):
            continue
        if k not in _ALLOWED_ARCHIVE_ROW_KEYS and not k.startswith(_ALLOWED_ARCHIVE_ROW_PREFIXES):
            continue
        if not _is_finite_scalar(v):
            raise ValueError(f"Non-finite or nested value in archive row field: {k}")
        out[k] = sanitize_text(v) if isinstance(v, str) else v
    return out


def _normalize_archive_rows(raw_rows: list) -> list[dict]:
    by_round: dict[int, dict] = {}
    for raw in raw_rows:
        row = _project_archive_row(raw)
        if row is not None:
            by_round[row["rollout_round"]] = row
    ordered = [by_round[k] for k in sorted(by_round)]
    prev_step: int | None = None
    for row in ordered:
        step = row.get("global_timesteps")
        if step is not None:
            if type(step) is not int or step <= 0:
                raise ValueError("Invalid global_timesteps in archive row")
            if prev_step is not None and step <= prev_step:
                raise ValueError("Non-monotonic global_timesteps in archive rows")
            prev_step = step
    return ordered


def _read_history_file(path: Path) -> dict:
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    data = json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite)
    if not isinstance(data, dict) or not isinstance(data.get("run_id"), str) or not data["run_id"] or not isinstance(data.get("rows"), list):
        raise ValueError(f"Invalid monitor history archive: {path.name}")
    rows = _normalize_archive_rows(data["rows"])
    if not rows:
        raise ValueError(f"Empty monitor history archive: {path.name}")
    filtered: dict = {}
    for key in _ALLOWED_ARCHIVE_TOP_KEYS:
        if key not in data or key in ("rows", "ranks"):
            continue
        val = data[key]
        if key in ("training_activity", "training_curve_scopes"):
            if isinstance(val, dict):
                filtered[key] = sanitize_public_payload(val)
        elif _is_finite_scalar(val):
            filtered[key] = sanitize_text(val) if isinstance(val, str) else val
    ranks = []
    for item in data.get("ranks") or ():
        if isinstance(item, dict):
            ranks.append({k: v for k, v in item.items() if k in _ALLOWED_RANK_KEYS and _is_finite_scalar(v)})
    filtered["ranks"] = ranks
    filtered["rows"] = rows
    return filtered


def _merge_archived_runs(base: dict, incoming: dict) -> dict:
    """Merge two archives for the same run_id, preferring fuller per-round rows while preserving eval points."""
    base_rows = base.get("rows") or []
    inc_rows = incoming.get("rows") or []
    if len(inc_rows) > len(base_rows):
        primary, secondary = dict(incoming), base
    else:
        primary, secondary = dict(base), incoming

    by_round: dict[int, dict] = {row["rollout_round"]: dict(row) for row in primary.get("rows") or []}
    sorted_primary_rounds = sorted(by_round)

    def _step_fits_monotonic(r: int, step: int | None) -> bool:
        if step is None:
            return True
        prev_r = max((k for k in sorted_primary_rounds if k < r), default=None)
        next_r = min((k for k in sorted_primary_rounds if k > r), default=None)
        if prev_r is not None:
            ps = by_round[prev_r].get("global_timesteps")
            if ps is not None and step <= ps:
                return False
        if next_r is not None:
            ns = by_round[next_r].get("global_timesteps")
            if ns is not None and step >= ns:
                return False
        return True

    for row in secondary.get("rows") or []:
        r = row["rollout_round"]
        target = by_round.get(r)
        if target is None:
            if _step_fits_monotonic(r, row.get("global_timesteps")):
                by_round[r] = dict(row)
                sorted_primary_rounds = sorted(by_round)
            continue
        p_step = target.get("global_timesteps")
        s_step = row.get("global_timesteps")
        if p_step is not None and s_step is not None and p_step != s_step:
            continue
        for k, v in row.items():
            if k.startswith("v2/eval_") and v is not None and target.get(k) is None:
                target[k] = v

    primary["rows"] = [by_round[k] for k in sorted(by_round)]
    for meta_key in ("training_start_bjt", "training_short_name", "label", "ascension", "iteration_steps"):
        cur = primary.get(meta_key)
        if (cur is None or cur == "") and secondary.get(meta_key) is not None:
            primary[meta_key] = secondary[meta_key]
    return primary


_EXPERIMENT_META: dict[str, tuple[str, str, str]] = {
    "v2_closed_30r": ("2026-12-04", "WMT v2 闭环", "Wave-WMT v2 闭环 30R（R1038 底座）"),
    "v2_openloop_prior4x2_20r": ("2026-12-04", "WMT v2 开环", "Wave-WMT v2 开环 20R（R1038 底座）"),
    "v22b_closed_b8_s12_30r": ("2026-12-05T03:20", "WMT v22b b8s12", "Wave-WMT v2.2b 闭环 b8/s12 30R"),
    "v22b_closed_b8_s20_30r": ("2026-12-05T03:20", "WMT v22b b8s20", "Wave-WMT v2.2b 闭环 b8/s20 30R"),
    "v22b_closed_b16_s12_w6_30r": ("2026-12-05T03:20", "WMT v22b b16w6", "Wave-WMT v2.2b 闭环 b16/s12/w6 30R"),
    "v22b_closed_b8_s12_qreal005_30r": ("2026-12-05T03:20", "WMT v22b q005", "Wave-WMT v2.2b 闭环 q_real005 30R"),
    "v23_replica_b8_s12_seed9137_30r": ("2026-12-05T05:50", "WMT v23 复现", "Wave-WMT v2.3 复现 seed9137 30R"),
    "v23_w4_k6_b16_s14_60r": ("2026-12-05T06:00", "WMT v23 w4k6", "Wave-WMT v2.3 w4/k6/b16 60R"),
    "v23_deep_w8_k4_b20_loweta_35r": ("2026-12-05T06:30", "WMT v23 deep", "Wave-WMT v2.3 深树 w8/k4 35R"),
    "v23_wide_w6_k6_b24_loweta_35r": ("2026-12-05T06:30", "WMT v23 wide", "Wave-WMT v2.3 宽树 w6/k6 35R"),
    "v24_kl_w4_k6_b16_s14_30r": ("2026-12-05T08:38", "WMT v24-KL w4k6", "Wave-WMT v2.4-KL w4/k6 30R"),
    "v24_kl_deep_w8_k4_b20_35r": ("2026-12-05T09:30", "WMT v24-KL deep", "Wave-WMT v2.4-KL 深树 w8/k4 35R"),
    "v24_kl_wide_w6_k6_b24_35r": ("2026-12-05T10:38", "WMT v24-KL wide", "Wave-WMT v2.4-KL 宽树 w6/k6 35R"),
    "smoke_stage2": ("2026-12-05T08:40", "Stage2 冒烟1", "Stage 2 单卡冒烟 2R"),
    "smoke_stage2_v2": ("2026-12-05T08:45", "Stage2 冒烟2", "Stage 2 v2 单卡冒烟 2R"),
    "smoke_ddp2": ("2026-12-05T11:40", "Stage2 DDP2冒烟", "Stage 2 双卡 DDP2 冒烟 3R"),
    "stage2_scratch60_wmt_kl": ("2026-12-05T08:55", "Stage2 60R WMT", "Stage 2 从零 60R WMT-KL（停 R18）"),
    "stage2_scratch60_nosearch": ("2026-12-05T09:10", "Stage2 60R 无搜", "Stage 2 从零 60R 无搜索（停 R32）"),
    "stage2_v2_scratch80_nosearch": ("2026-12-05T09:54", "Stage2 80R 无搜", "Stage 2 v2 从零 80R 无搜索对照"),
    "stage2_v2_scratch80_wmt_kl": ("2026-12-05T10:49", "Stage2 80R WMT", "Stage 2 v2 从零 80R WMT-KL"),
    "stage2_v2_scratch80_wmt_kl_isppo_s24_g1468": ("2026-12-05T11:22", "Stage2 80R ISPPO", "Stage 2 v2 从零 80R WMT-KL IS-PPO s24"),
    "stage2_v2_scratch80_wmt_kl_loweta_isppo_s16_g1468": ("2026-12-05T11:51", "Stage2 80R 低eta", "Stage 2 v2 从零 80R WMT-KL 低eta IS-PPO"),
    "stage2_ddp2_loweta_isppo_200r": ("2026-12-05T12:00", "双卡 WMT-KL 60R", "北京 pre-v22 双卡 WMT-KL 低eta IS-PPO（R1–R60）"),
    "stage2_ddp2_fork120_wmt_local_200r": ("2026-12-05T14:00", "双卡 R120分叉WMT", "北京 pre-v22 双卡 R120 分叉 WMT（R121–R135）"),
}

_REPORTED_LABELS: dict[str, tuple[str, str]] = {
    "a20heart-v2-silent": ("猎手 Silent(测点)", "agy V2 猎手 Silent（日志测点+R500三模式评测）"),
    "a20heart-v2-defect": ("机器人 Defect(测点)", "agy V2 机器人 Defect（日志测点+R300三模式评测）"),
    "a20heart-v2-watcher": ("观者 Watcher(测点)", "agy V2 观者 Watcher（日志测点+R300三模式评测）"),
    "closed_30r": ("WMT v1 闭环(测点)", "Wave-WMT Stage 1B 闭环 30R（日志测点）"),
    "openloop_30r": ("WMT v1 开环(测点)", "Wave-WMT Stage 1B 开环 30R（日志测点）"),
}


def _apply_eval_dict(row: dict, ev: dict, prefix: str) -> None:
    """Project a frozen evaluation dict into row under prefix (e.g. v2/eval_, v2/eval_search_, v2/eval_adaptive_)."""
    games = ev.get("games")
    if not isinstance(games, int) or games <= 0:
        return
    row[prefix + "games"] = games
    for key in ("act1_clears", "act2_clears", "act3_clears", "heart_wins"):
        val = ev.get(key)
        if isinstance(val, int) and 0 <= val <= games:
            row[prefix + key] = val
            row[prefix + key + "_rate"] = val / games
    for src_k, dst_k in (
        ("avg_floor", "floor"),
        ("floor_p50", "floor_p50"),
        ("avg_reward", "return"),
        ("wall_s", "wall_s"),
        ("avg_nodes", "avg_nodes"),
        ("avg_sim_nodes_per_root", "avg_nodes"),
        ("avg_worlds", "avg_worlds"),
        ("avg_worlds_per_root", "avg_worlds"),
        ("pct_zero", "pct_zero"),
        ("pct_zero_search", "pct_zero"),
        ("flip_pct", "flip_pct"),
        ("commit_flip_rate_pct", "flip_pct"),
    ):
        val = ev.get(src_k)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            row.setdefault(prefix + dst_k, float(val))


def project_experiment_archive(data: dict, *, checked_at: float) -> dict:
    """Project a trainer-format history/experiments/*.json.gz archive into 8773 monitor schema."""
    rid = str(data["run_id"])
    raw_rounds = data.get("rounds") or []
    if not raw_rounds:
        raise ValueError(f"Empty trainer experiment archive: {rid}")
    cfg = data.get("config") or {}
    evals_by_r: dict[int, dict] = {}
    for ev in data.get("evals") or ():
        if isinstance(ev, dict) and isinstance(ev.get("round"), int):
            evals_by_r[ev["round"]] = ev

    world = cfg.get("world_size")
    num_envs = cfg.get("num_envs")
    horizon = cfg.get("horizon")
    step_size = (
        int(world) * int(num_envs) * int(horizon)
        if all(isinstance(v, int) and v > 0 for v in (world, num_envs, horizon))
        else None
    )

    sorted_rds = sorted((r for r in raw_rounds if isinstance(r, dict) and isinstance(r.get("round"), int)), key=lambda x: x["round"])
    contiguous_from_1 = bool(sorted_rds) and [r["round"] for r in sorted_rds] == list(range(1, len(sorted_rds) + 1))
    all_have_ep_n = all(isinstance(r.get("ep_n"), (int, float)) and not isinstance(r.get("ep_n"), bool) for r in sorted_rds)
    # Distinguish Stage 2 pure/hybrid PPO vs Stage 1 Wave-WMT controller runs (different loss denominators!)
    is_stage2 = rid.startswith(("stage2_", "smoke_")) or any(
        any(k in r for k in ("u_pg", "c_pg", "u_vf", "c_vf", "e_vf")) for r in sorted_rds[:3]
    )

    rows: list[dict] = []
    completed = 0
    heart_wins_total = 0
    previous = None
    last_row_steps = step_size
    for rd in sorted_rds:
        n = int(rd["round"])
        row: dict = {
            "rollout_round": n,
            "ascension": 20,
            "training_source": rid,
            "training_win_scope": "v2_heart_completed",
        }
        if is_stage2:
            row["v2/stage2"] = 1
        else:
            row["v2/wmt_stage1"] = 1
        gs = rd.get("global_timesteps")
        if type(gs) is int and gs > 0:
            row["global_timesteps"] = gs
        row_steps = sampling_rows(rd, previous, world, num_envs, last_row_steps)
        previous = rd
        if row_steps is not None:
            last_row_steps = row_steps
            row["v2/sampling_rows"] = row_steps

        games = int(rd["ep_n"]) if isinstance(rd.get("ep_n"), (int, float)) and not isinstance(rd.get("ep_n"), bool) else None
        if games is not None:
            row["training_games"] = games
            if contiguous_from_1 and all_have_ep_n:
                completed += games
                row["v2/completed_total"] = completed
        hw = int(rd["ep_hw"]) if isinstance(rd.get("ep_hw"), (int, float)) and not isinstance(rd.get("ep_hw"), bool) else None
        if hw is not None and games is not None:
            row["training_wins"] = hw
            row["training_win_rate"] = row["v2/heart_win_rate"] = hw / games if games else None
            if contiguous_from_1 and all_have_ep_n:
                heart_wins_total += hw
                row["v2/heart_wins_total"] = heart_wins_total
        if isinstance(rd.get("ep_fl"), (int, float)) and math.isfinite(rd["ep_fl"]):
            row["game/floor_mean"] = float(rd["ep_fl"])
        if games:
            if isinstance(rd.get("ep_reward_sum"), (int, float)) and math.isfinite(rd["ep_reward_sum"]):
                row["v2/mean_return"] = float(rd["ep_reward_sum"]) / games
            elif isinstance(rd.get("ep_reward_mean"), (int, float)) and math.isfinite(rd["ep_reward_mean"]):
                row["v2/mean_return"] = float(rd["ep_reward_mean"])
        for act in (1, 2, 3):
            val = rd.get(f"ep_a{act}")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and games is not None:
                cnt = int(val)
                row[f"v2/act{act}_clears"] = cnt
                row[f"game/act_{act}_won_mean"] = row[f"v2/act{act}_clear_rate"] = cnt / games if games else None

        col_s = rd.get("col_s")
        upd_s = rd.get("upd_s")
        if isinstance(col_s, (int, float)) and math.isfinite(col_s):
            row["rollout_sec"] = float(col_s)
            row["v2/stage2_col_s" if is_stage2 else "v2/wmt_col_s"] = float(col_s)
            if is_stage2 and row_steps and col_s > 0:
                row["v2/stage2_collect_sps"] = row_steps / float(col_s)
        if isinstance(upd_s, (int, float)) and math.isfinite(upd_s):
            row["v2/stage2_upd_s" if is_stage2 else "v2/wmt_upd_s"] = float(upd_s)
        if isinstance(col_s, (int, float)) and isinstance(upd_s, (int, float)) and math.isfinite(col_s + upd_s):
            dur = float(col_s) + float(upd_s)
            row["iteration_wall_sec"] = dur
            if is_stage2 and row_steps and dur > 0:
                row["v2/stage2_sps"] = row_steps / dur
        if isinstance(rd.get("n_steps"), (int, float)) and not isinstance(rd.get("n_steps"), bool):
            row["optimizer_steps"] = int(rd["n_steps"])

        stage2_field_map = (
            ("approx_kl", "v2/stage2_approx_kl"),
            ("clip_frac", "v2/stage2_clip_frac"),
            ("u_pg", "v2/stage2_u_pg"),
            ("c_pg", "v2/stage2_c_pg"),
            ("u_vf", "v2/stage2_u_vf"),
            ("c_vf", "v2/stage2_c_vf"),
            ("e_vf", "v2/stage2_e_vf"),
            ("ent_u", "v2/stage2_ent_u"),
            ("ent_c", "v2/stage2_ent_c"),
            ("ev_u", "v2/stage2_ev_u"),
            ("ev_c", "v2/stage2_ev_c"),
            ("ev_e", "v2/stage2_ev_e"),
            ("ev_sym_u", "v2/stage2_ev_sym_u"),
            ("ev_sym_c", "v2/stage2_ev_sym_c"),
            ("ev_sym_e", "v2/stage2_ev_sym_e"),
            ("u_adv_scale", "v2/stage2_u_adv_scale"),
            ("c_adv_scale", "v2/stage2_c_adv_scale"),
            ("u_adv_std", "v2/stage2_u_adv_std"),
            ("c_adv_std", "v2/stage2_c_adv_std"),
            ("grad_norm", "v2/stage2_grad_norm"),
            ("lr", "v2/stage2_lr"),
            ("eta", "v2/stage2_eta"),
            ("nodes", "v2/stage2_nodes"),
            ("pct_zero", "v2/stage2_pct_zero"),
            ("zero", "v2/stage2_pct_zero"),
            ("w_qft", "v2/stage2_w_qft"),
            ("qft", "v2/stage2_w_qft"),
            ("s_adv", "v2/stage2_s_adv"),
            ("c_dist", "v2/stage2_c_dist"),
            ("c_kl", "v2/stage2_c_dist"),
        )
        wmt_stage1_field_map = (
            ("approx_kl", "v2/wmt_approx_kl"),
            ("pg_loss", "v2/wmt_pg_loss"),
            ("vf_loss", "v2/wmt_vf_loss"),
            ("qf_loss", "v2/wmt_qf_loss"),
            ("ent", "v2/wmt_ent"),
            ("avg_nodes", "v2/wmt_nodes"),
            ("avg_waves", "v2/wmt_waves"),
            ("pct_zero", "v2/wmt_pct_zero"),
            ("flip_pct", "v2/wmt_flip_pct"),
            ("eta", "v2/wmt_eta"),
            ("roots", "v2/wmt_roots"),
            ("max_replay_err", "v2/wmt_max_replay_err"),
        )
        for src_k, dst_k in (stage2_field_map if is_stage2 else wmt_stage1_field_map):
            val = rd.get(src_k)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                row.setdefault(dst_k, float(val))

        if n in evals_by_r:
            ev = evals_by_r[n]
            if isinstance(ev.get("no_search"), dict):
                _apply_eval_dict(row, ev["no_search"], "v2/eval_")
            if isinstance(ev.get("wave_wmt"), dict):
                _apply_eval_dict(row, ev["wave_wmt"], "v2/eval_search_")
            elif "no_search" not in ev and isinstance(ev.get("games"), int):
                # Wave-WMT closed/openloop search evaluation (never conflate with zero-search v2/eval_*)
                _apply_eval_dict(row, ev, "v2/eval_search_")
        rows.append(row)

    start_bjt, short_name, label = _EXPERIMENT_META.get(
        rid,
        ("2026-12-05", rid[:22], f"实验存档 · {rid}"),
    )
    first_r = rows[0]["rollout_round"]
    branch_round = first_r - 1 if first_r > 1 else 0
    return {
        "run_id": rid,
        "label": label,
        "training_short_name": short_name,
        "training_start_bjt": start_bjt,
        "monitor_kind": "v2",
        "ascension": 20,
        "iteration_steps": last_row_steps,
        "rollout_mode": "fixed_steps",
        "branch_round": branch_round,
        "branch_step": 0,
        "archived": True,
        "inventory_available": False,
        "poll_error": None,
        "updated_at": checked_at,
        "training_activity": {"state": "stopped", "source": "archive", "checked_at": checked_at},
        "training_curve_scopes": {"v2_heart_completed": "本轮全部结束局 · 击败心脏"},
        "ranks": [],
        "rows": _normalize_archive_rows(rows),
    }


def _evidence_date(item: dict) -> str:
    dates: list[str] = []
    for key in ("rounds", "evals", "windows", "benchmarks", "probes"):
        for rec in item.get(key) or ():
            ev = str(rec.get("evidence") or "") if isinstance(rec, dict) else ""
            m = re.search(r"(20\d{2}-\d{2}-\d{2})", ev)
            if m:
                dates.append(m.group(1))
    return min(dates) if dates else "2026-12-01"


def project_reported_point_run(item: dict, *, checked_at: float) -> dict | None:
    """Project a round-indexed entry from milestones/reported-points.json into 8773 monitor schema."""
    rid = str(item.get("run_id") or "")
    if not rid:
        return None
    by_r: dict[int, dict] = {}
    for rd in item.get("rounds") or ():
        if not isinstance(rd, dict) or type(rd.get("round")) is not int or rd["round"] <= 0:
            continue
        r = rd["round"]
        row = by_r.setdefault(
            r,
            {
                "rollout_round": r,
                "ascension": 20,
                "training_source": rid,
                "training_win_scope": "v2_heart_completed",
            },
        )
        if isinstance(rd.get("avg_floor"), (int, float)) and math.isfinite(rd["avg_floor"]):
            row["game/floor_mean"] = float(rd["avg_floor"])
        if isinstance(rd.get("mean_return"), (int, float)) and math.isfinite(rd["mean_return"]):
            row["v2/mean_return"] = float(rd["mean_return"])
        if isinstance(rd.get("mean_keys"), (int, float)) and math.isfinite(rd["mean_keys"]):
            row["v2/mean_keys"] = float(rd["mean_keys"])
        for ek in ("ev_all", "ev_all_approx"):
            if isinstance(rd.get(ek), (int, float)) and math.isfinite(rd[ek]):
                row.setdefault("v2/rank0_ev_all", float(rd[ek]))
        if isinstance(rd.get("ev_exit"), (int, float)) and math.isfinite(rd["ev_exit"]):
            row["v2/rank0_ev_exit"] = float(rd["ev_exit"])
        games = rd.get("ep_n") if isinstance(rd.get("ep_n"), int) else rd.get("count")
        if isinstance(games, int) and games >= 0:
            row["training_games"] = games
            hw = rd.get("heart_wins")
            if isinstance(hw, int) and 0 <= hw <= games:
                row["training_wins"] = hw
                row["training_win_rate"] = row["v2/heart_win_rate"] = hw / games if games else None
            for act in (1, 2, 3):
                ac = rd.get(f"act{act}_clears")
                if isinstance(ac, int) and 0 <= ac <= games:
                    row[f"v2/act{act}_clears"] = ac
                    row[f"game/act_{act}_won_mean"] = row[f"v2/act{act}_clear_rate"] = ac / games if games else None
        if isinstance(rd.get("col_s"), (int, float)) and math.isfinite(rd["col_s"]):
            row["v2/stage2_col_s"] = float(rd["col_s"])
            row["rollout_sec"] = float(rd["col_s"])
        if isinstance(rd.get("upd_s"), (int, float)) and math.isfinite(rd["upd_s"]):
            row["v2/stage2_upd_s"] = float(rd["upd_s"])
        if isinstance(rd.get("wall_s"), (int, float)) and math.isfinite(rd["wall_s"]):
            row["iteration_wall_sec"] = float(rd["wall_s"])
        elif isinstance(rd.get("col_s"), (int, float)) and isinstance(rd.get("upd_s"), (int, float)):
            row["iteration_wall_sec"] = float(rd["col_s"]) + float(rd["upd_s"])
        if isinstance(rd.get("avg_nodes"), (int, float)) and math.isfinite(rd["avg_nodes"]):
            row["v2/stage2_nodes"] = float(rd["avg_nodes"])
        if isinstance(rd.get("pct_zero"), (int, float)) and math.isfinite(rd["pct_zero"]):
            row["v2/stage2_pct_zero"] = float(rd["pct_zero"])

    for ev in item.get("evals") or ():
        if not isinstance(ev, dict) or type(ev.get("round")) is not int or ev["round"] <= 0:
            continue
        r = ev["round"]
        row = by_r.setdefault(
            r,
            {
                "rollout_round": r,
                "ascension": 20,
                "training_source": rid,
                "training_win_scope": "v2_heart_completed",
            },
        )
        mode = str(ev.get("mode") or "")
        if mode == "no-search":
            _apply_eval_dict(row, ev, "v2/eval_")
        elif mode.startswith("adaptive"):
            _apply_eval_dict(row, ev, "v2/eval_adaptive_")
        else:
            _apply_eval_dict(row, ev, "v2/eval_search_")

    if not by_r:
        return None
    rows = _normalize_archive_rows([by_r[k] for k in sorted(by_r)])
    short_name, label = _REPORTED_LABELS.get(
        rid,
        (f"{rid[:18]}(测点)", f"早期实验 · {rid}（日志测点）"),
    )
    m_cont = re.match(r"^cont(\d+)_", rid)
    branch_round = int(m_cont.group(1)) if m_cont else 0
    return {
        "run_id": rid,
        "label": label,
        "training_short_name": short_name,
        "training_start_bjt": _evidence_date(item),
        "monitor_kind": "v2",
        "ascension": 20,
        "iteration_steps": None,
        "rollout_mode": "fixed_steps",
        "branch_round": branch_round,
        "branch_step": 0,
        "archived": True,
        "inventory_available": False,
        "poll_error": None,
        "updated_at": checked_at,
        "training_activity": {"state": "stopped", "source": "archive", "checked_at": checked_at},
        "training_curve_scopes": {"v2_heart_completed": "本轮全部结束局 · 击败心脏"},
        "ranks": [],
        "rows": rows,
    }


def _polish_archive_label(run: dict) -> None:
    """Keep full-resolution R1/R2 labels accurate without modifying SHA-256-indexed archive files."""
    rid = run.get("run_id")
    n = len(run.get("rows") or [])
    if rid == "a20heart-v2-r1" and n >= 900:
        run["label"] = f"agy V2 战士 R1（完整逐轮 R1–R{run['rows'][-1]['rollout_round']}）"
    elif rid == "a20heart-v2-r2" and n >= 1000:
        run["label"] = f"agy V2 战士 R2（完整逐轮 R1–R{run['rows'][-1]['rollout_round']}）"


def load_archived_runs(
    history_dirs: tuple[Path, ...] = (DEFAULT_HISTORY_DIR, DEFAULT_LOCAL_HISTORY_DIR),
    *,
    include_experiments: bool = True,
    include_reported_points: bool = True,
) -> list[dict]:
    """Load sanitized static historical run archives (top-level 8773, experiments/, and reported-points)."""
    merged: dict[str, dict] = {}
    for directory in history_dirs:
        if not directory or not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            if not (path.name.endswith(".json") or path.name.endswith(".json.gz")):
                continue
            try:
                data = _read_history_file(path)
            except (OSError, EOFError, ValueError, json.JSONDecodeError, gzip.BadGzipFile, UnicodeDecodeError):
                continue
            rid = str(data["run_id"])
            cleaned = sanitize_public_payload(data)
            cleaned["monitor_kind"] = cleaned.get("monitor_kind") or "v2"
            cleaned["archived"] = True
            cleaned["inventory_available"] = False
            cleaned["poll_error"] = None
            raw_checked = (cleaned.get("training_activity") or {}).get("checked_at")
            checked_at = float(raw_checked) if isinstance(raw_checked, (int, float)) and math.isfinite(raw_checked) else path.stat().st_mtime
            cleaned["training_activity"] = {
                "state": "stopped",
                "source": "archive",
                "checked_at": checked_at,
            }
            cleaned.setdefault("ranks", [])
            cleaned.setdefault("rollout_mode", "fixed_steps")
            cleaned.setdefault("branch_round", 0)
            cleaned.setdefault("branch_step", 0)
            cleaned.setdefault("training_curve_scopes", {"v2_heart_completed": "本轮全部结束局 · 击败心脏"})
            if rid in merged:
                merged[rid] = _merge_archived_runs(merged[rid], cleaned)
            else:
                merged[rid] = cleaned
            _polish_archive_label(merged[rid])

        if include_experiments:
            exp_dir = directory / "experiments"
            if exp_dir.is_dir():
                for path in sorted(exp_dir.iterdir()):
                    if not path.is_file() or not (path.name.endswith(".json") or path.name.endswith(".json.gz")):
                        continue
                    try:
                        raw = path.read_bytes()
                        if path.suffix == ".gz":
                            raw = gzip.decompress(raw)
                        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite)
                        if not isinstance(data, dict) or not data.get("run_id"):
                            continue
                        rid = str(data["run_id"])
                        if rid in merged:
                            continue  # Top-level 8773 format takes precedence
                        proj = sanitize_public_payload(project_experiment_archive(data, checked_at=path.stat().st_mtime))
                        merged[rid] = proj
                    except (OSError, EOFError, ValueError, json.JSONDecodeError, gzip.BadGzipFile, UnicodeDecodeError):
                        continue

        if include_reported_points:
            rp_file = directory / "milestones" / "reported-points.json"
            if rp_file.is_file():
                try:
                    items = json.loads(rp_file.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
                except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
                    items = []
                mtime = rp_file.stat().st_mtime
                if isinstance(items, list):
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        rid = str(item.get("run_id") or "")
                        if not rid or rid in merged:
                            continue
                        try:
                            proj = project_reported_point_run(item, checked_at=mtime)
                        except ValueError:
                            continue
                        if proj is not None:
                            merged[rid] = sanitize_public_payload(proj)
    return list(merged.values())


def _filter_dict_allowlist(rec: dict, allowed_keys: tuple[str, ...]) -> dict:
    out: dict = {}
    for k in allowed_keys:
        if k in rec and _is_finite_scalar(rec[k]):
            v = rec[k]
            out[k] = sanitize_text(v) if isinstance(v, str) else v
    return out


def _compute_round_gaps(rounds: list[int]) -> list[list[int]]:
    gaps: list[list[int]] = []
    for a, b in zip(rounds, rounds[1:]):
        if b > a + 1:
            gaps.append([a + 1, b - 1])
    return gaps


def reconcile_live_and_archived(live_runs: list[dict], archived_runs: list[dict]) -> list[dict]:
    """Reconcile live/cached runs with static archives by run_id without hiding newer archive rounds or archive-only evals."""
    arch_by_id = {r["run_id"]: r for r in archived_runs if isinstance(r, dict) and r.get("run_id")}
    reconciled: list[dict] = []
    seen: set[str] = set()
    for live in live_runs:
        rid = live["run_id"]
        seen.add(rid)
        arch = arch_by_id.get(rid)
        if arch is None:
            reconciled.append(live)
            continue
        merged = _merge_archived_runs(arch, live)
        # Always preserve live operational state, ranks, inventory flag, and live metadata
        for live_key in (
            "training_activity",
            "ranks",
            "archived",
            "inventory_available",
            "label",
            "training_short_name",
            "training_start_bjt",
            "updated_at",
            "poll_error",
        ):
            if live_key in live and live[live_key] is not None:
                merged[live_key] = live[live_key]
        reconciled.append(merged)
    for arch in archived_runs:
        rid = arch.get("run_id")
        if rid and rid not in seen:
            reconciled.append(arch)
    return reconciled


def load_history_catalog(
    history_dir: Path = DEFAULT_HISTORY_DIR,
    *,
    available_runs: list[dict] | None = None,
) -> list[dict]:
    """Build a strictly allowlisted catalog covering every run in history/catalog/index.json."""
    idx_path = history_dir / "catalog" / "index.json"
    if not idx_path.is_file():
        return []
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
        return []

    rp_by_id: dict[str, dict] = {}
    rp_path = history_dir / "milestones" / "reported-points.json"
    if rp_path.is_file():
        try:
            for item in json.loads(rp_path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite):
                if isinstance(item, dict) and item.get("run_id"):
                    rp_by_id[str(item["run_id"])] = item
        except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
            pass

    live_map = {r["run_id"]: r for r in (available_runs or []) if isinstance(r, dict) and r.get("run_id")}
    eval_keys = ("round", "mode", "games", "act1_clears", "act2_clears", "act3_clears", "heart_wins", "avg_floor", "avg_reward", "evidence")
    window_keys = ("first_round", "last_round", "games", "act1_clears", "act2_clears", "act3_clears", "heart_wins", "avg_floor", "evidence")
    bench_keys = ("mode", "wall_s", "steps_per_s", "evidence")
    probe_keys = ("round", "name", "metric", "value", "evidence")
    base_eval_keys = ("games", "heart_wins", "act3_clears", "act2_clears", "act1_clears", "avg_floor", "avg_reward", "pct_zero_search")

    catalog: list[dict] = []
    for entry in idx.get("runs") or ():
        if not isinstance(entry, dict) or not entry.get("run_id"):
            continue
        rid = str(entry["run_id"])
        live = live_map.get(rid)
        mon = entry.get("monitor") or {}
        exp = entry.get("experiment") or {}
        mil = entry.get("milestones") or {}
        if live is not None:
            rows = live.get("rows") or []
            round_nums = [r["rollout_round"] for r in rows if isinstance(r.get("rollout_round"), int)]
            r_first = round_nums[0] if round_nums else None
            r_last = round_nums[-1] if round_nums else None
            n_rows = len(rows)
            state = (live.get("training_activity") or {}).get("state") or "stopped"
            source_kind = "live" if not live.get("archived") else (
                "8773" if mon else ("trainer" if exp else "reported_points")
            )
            label = live.get("label") or rid
            start_bjt = live.get("training_start_bjt")
            gaps = _compute_round_gaps(round_nums) if round_nums else list(mon.get("gaps") or exp.get("gaps") or [])
        else:
            r_first = mon.get("first") or exp.get("first")
            r_last = mon.get("last") or exp.get("last")
            n_rows = int(mon.get("rows") or exp.get("rows") or mil.get("rows") or 0)
            state = "stopped"
            source_kind = "8773" if mon else ("trainer" if exp else "reported_points")
            _, lbl = _REPORTED_LABELS.get(rid, (rid, f"早期实验 · {rid}"))
            label = lbl
            start_bjt = _evidence_date(rp_by_id[rid]) if rid in rp_by_id else None
            gaps = list(mon.get("gaps") or exp.get("gaps") or [])

        rec: dict = {
            "run_id": rid,
            "label": label,
            "training_start_bjt": start_bjt,
            "state": state,
            "source_kind": source_kind,
            "plottable": live is not None and bool(live.get("rows")),
            "rows": n_rows,
            "first_round": r_first,
            "last_round": r_last,
            "gaps": gaps,
            "eval_records": int(mon.get("eval_rounds") or exp.get("eval_records") or mil.get("eval_records") or 0),
        }
        if rid in rp_by_id:
            rp = rp_by_id[rid]
            if rp.get("evals"):
                rec["eval_modes"] = sorted({str(e.get("mode") or "") for e in rp["evals"] if isinstance(e, dict)})
                rec["evals"] = [_filter_dict_allowlist(e, eval_keys) for e in rp["evals"] if isinstance(e, dict)]
            if rp.get("windows"):
                rec["windows"] = [_filter_dict_allowlist(w, window_keys) for w in rp["windows"] if isinstance(w, dict)]
            if rp.get("benchmarks"):
                rec["benchmarks"] = [_filter_dict_allowlist(b, bench_keys) for b in rp["benchmarks"] if isinstance(b, dict)]
            if rp.get("probes"):
                rec["probes"] = [_filter_dict_allowlist(p, probe_keys) for p in rp["probes"] if isinstance(p, dict)]
        elif exp and exp.get("path"):
            epath = history_dir / exp["path"]
            if epath.is_file():
                try:
                    raw = epath.read_bytes()
                    if epath.suffix == ".gz":
                        raw = gzip.decompress(raw)
                    edata = json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite)
                    if isinstance(edata.get("base_eval"), dict):
                        rec["base_eval"] = _filter_dict_allowlist(edata["base_eval"], base_eval_keys)
                except (OSError, EOFError, ValueError, json.JSONDecodeError, gzip.BadGzipFile, UnicodeDecodeError):
                    pass
        catalog.append(sanitize_public_payload(rec))
    return catalog


def stitch_branch_lineage(
    runs: list[dict],
    run_specs: tuple[dict, ...] = DEFAULT_BEIJING_RUNS,
) -> list[dict]:
    """Prepend parent lineage rows (R1..branch_round) onto forked runs and rebase cumulative counters.

    Idempotent: runs whose rows already begin at rollout_round == 1 are returned untouched.
    Supports multi-hop forks recursively with cycle protection.
    """
    parent_map: dict[str, str] = {
        str(spec["run_id"]): str(spec["parent_run_id"])
        for spec in run_specs
        if spec.get("run_id") and spec.get("parent_run_id")
    }
    for run in runs:
        if run.get("run_id") and run.get("parent_run_id"):
            parent_map.setdefault(str(run["run_id"]), str(run["parent_run_id"]))

    by_id: dict[str, dict] = {str(r["run_id"]): r for r in runs if r.get("run_id")}
    resolved: dict[str, dict] = {}
    visiting: set[str] = set()
    _CUM_KEYS = ("v2/completed_total", "v2/heart_wins_total", "v2/truncated_total", "v2/optimizer_updates_total")

    def _resolve(rid: str) -> dict:
        if rid in resolved:
            return resolved[rid]
        run = by_id[rid]
        if rid in visiting:
            return run
        rows = run.get("rows") or []
        parent_id = parent_map.get(rid)
        if not rows or not parent_id or parent_id not in by_id or parent_id == rid:
            resolved[rid] = run
            return run
        first_r = int(rows[0].get("rollout_round") or 0)
        if first_r <= 1:
            resolved[rid] = run
            return run
        declared_br = int(run.get("branch_round") or 0)
        fork_r = declared_br if (0 < declared_br < first_r) else (first_r - 1)
        visiting.add(rid)
        try:
            parent = _resolve(parent_id)
        finally:
            visiting.discard(rid)
        parent_rows = parent.get("rows") or []
        prefix = sorted(
            (dict(r, training_source=rid) for r in parent_rows if 1 <= int(r.get("rollout_round") or 0) <= fork_r),
            key=lambda r: int(r["rollout_round"]),
        )
        if (
            len(prefix) != fork_r
            or int(prefix[0]["rollout_round"]) != 1
            or int(prefix[-1]["rollout_round"]) != fork_r
        ):
            resolved[rid] = run
            return run
        base_last = prefix[-1]
        tail: list[dict] = []
        for r in rows:
            nr = dict(r)
            for k in _CUM_KEYS:
                if k in nr and nr[k] is not None:
                    base_val = base_last.get(k)
                    if base_val is None:
                        nr.pop(k, None)
                    else:
                        nr[k] = int(nr[k]) + int(base_val)
            tail.append(nr)
        stitched = dict(run)
        stitched["rows"] = prefix + tail
        stitched["branch_round"] = fork_r
        if base_last.get("global_timesteps") is not None:
            stitched["branch_step"] = int(base_last["global_timesteps"])
        resolved[rid] = stitched
        return stitched

    return [_resolve(str(r["run_id"])) if r.get("run_id") else r for r in runs]


def _compact_float(val: float) -> int | float:
    """Round finite floats to compact display precision without visible loss."""
    if not math.isfinite(val):
        return 0
    if val == 0.0:
        return 0
    av = abs(val)
    if av >= 100.0:
        out = round(val, 2)
    elif av >= 1.0:
        out = round(val, 4)
    elif av >= 1e-3:
        out = round(val, 5)
    else:
        out = float(f"{val:.4g}")
    return 0 if out == 0.0 else out


def compact_row_values(row: dict) -> dict:
    """Strip None fields and round floats in a monitor row."""
    out: dict = {}
    for k, v in row.items():
        if v is None:
            continue
        if isinstance(v, float):
            if not math.isfinite(v):
                continue
            out[k] = _compact_float(v)
        else:
            out[k] = v
    return out


def _is_special_eval_or_inv_row(row: dict) -> bool:
    return bool(
        (row.get("v2/eval_games") or 0) > 0
        or (row.get("v2/eval_ema_games") or 0) > 0
        or (row.get("v2/eval_search_games") or 0) > 0
        or (row.get("v2/eval_adaptive_games") or 0) > 0
        or (row.get("v2/inventory_slots") or 0) > 0
        or (row.get("v2/rollout_block_games") or 0) > 0
        or (row.get("v2/transfer_block_games") or 0) > 0
    )


def compact_run_rows(
    rows: list[dict],
    *,
    branch_round: int = 0,
    max_dense: int = 480,
    tail_full: int = 120,
) -> list[dict]:
    """Downsample dense prefix rounds for public charts while keeping full tail and all key events.

    Always preserves:
    - First and last rows
    - Last `tail_full` rows at full 1-round resolution (so recent 30/60 windows are exact)
    - Every frozen evaluation and inventory checkpoint row
    - Branch boundary rows and ascension transition rows
    - First rows recording `v2/mean_return` and `v2/card_opportunities`
    """
    n = len(rows)
    if n == 0:
        return []
    if n <= max_dense + tail_full:
        return [compact_row_values(r) for r in rows]

    keep: set[int] = {0, n - 1}
    tail_start = max(0, n - tail_full)
    keep.update(range(tail_start, n))

    prev_asc = None
    seen_return = False
    seen_card_opp = False
    for i, r in enumerate(rows):
        rr = r.get("rollout_round")
        if branch_round and rr in (branch_round, branch_round + 1):
            keep.add(i)
        if _is_special_eval_or_inv_row(r):
            keep.add(i)
        asc = r.get("ascension")
        if asc != prev_asc:
            keep.add(i)
            prev_asc = asc
        if not seen_return and isinstance(r.get("v2/mean_return"), (int, float)) and not isinstance(r.get("v2/mean_return"), bool):
            keep.add(i)
            seen_return = True
        if not seen_card_opp and isinstance(r.get("v2/card_opportunities"), (int, float)) and not isinstance(r.get("v2/card_opportunities"), bool):
            keep.add(i)
            seen_card_opp = True

    if tail_start > 0 and max_dense > 0:
        stride = max(1, tail_start // max_dense)
        keep.update(range(0, tail_start, stride))

    return [compact_row_values(rows[i]) for i in sorted(keep)]


def build_preview_rows(rows: list[dict], *, branch_round: int = 0) -> list[dict]:
    """Extract minimal summary rows (first, last, latest eval, ascension changes) for deferred comparisons."""
    n = len(rows)
    if n == 0:
        return []
    keep: set[int] = {0, n - 1}
    prev_asc = None
    latest_eval_idx: int | None = None
    for i, r in enumerate(rows):
        asc = r.get("ascension")
        if asc != prev_asc:
            keep.add(i)
            prev_asc = asc
        if (r.get("v2/eval_games") or 0) > 0:
            latest_eval_idx = i
        if branch_round and r.get("rollout_round") == branch_round:
            keep.add(i)
    if latest_eval_idx is not None:
        keep.add(latest_eval_idx)
    return [compact_row_values(rows[i]) for i in sorted(keep)]


def split_public_curves_bundle(
    full_curves: dict,
    *,
    max_dense: int = 480,
    tail_full: int = 120,
    defer_threshold: int = 8,
    retain_run_curves: bool = True,
) -> tuple[dict, dict[str, dict]]:
    """Build a slim primary-first curves index plus per-run compacted curve payloads.

    - Primary run and any currently running comparisons keep compacted rows inline (`rows_deferred=False`).
    - Stopped/archived comparisons with > `defer_threshold` rows keep only minimal preview rows inline
      (`rows_deferred=True`) and expose their full compacted series in `run_curves[run_id]`.
    """
    updated_at = full_curves.get("updated_at")
    run_curves: dict[str, dict] = {}

    def _process_run(run: dict, *, keep_inline: bool) -> dict:
        rid = str(run["run_id"])
        orig_rows = run.get("rows") or []
        br = int(run.get("branch_round") or 0)
        compacted = compact_run_rows(orig_rows, branch_round=br, max_dense=max_dense, tail_full=tail_full)
        stable_bytes = json.dumps(
            {"run_id": rid, "branch_round": br, "branch_step": int(run.get("branch_step") or 0), "row_count": len(orig_rows), "rows": compacted},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        rows_rev = hashlib.sha256(stable_bytes).hexdigest()[:12]
        if retain_run_curves:
            run_curves[rid] = {
                "run_id": rid,
                "updated_at": updated_at,
                "branch_round": br,
                "branch_step": int(run.get("branch_step") or 0),
                "row_count": len(orig_rows),
                "rows_rev": rows_rev,
                "rows": compacted,
            }
        out = {k: v for k, v in run.items() if k not in ("rows", "comparisons")}
        out["row_count"] = len(orig_rows)
        out["rows_rev"] = rows_rev
        if keep_inline or len(compacted) <= defer_threshold:
            out["rows"] = compacted
            out["rows_deferred"] = False
        else:
            out["rows"] = build_preview_rows(orig_rows, branch_round=br)
            out["rows_deferred"] = True
        return out

    slim = _process_run(full_curves, keep_inline=True)
    slim_comparisons: list[dict] = []
    for comp in full_curves.get("comparisons") or ():
        is_running = (comp.get("training_activity") or {}).get("state") == "running"
        slim_comparisons.append(_process_run(comp, keep_inline=is_running))
    slim["comparisons"] = slim_comparisons
    return slim, run_curves


def select_default_run(runs: list[dict]) -> dict:
    """Pick latest-started running training; fall back to latest-started archived training."""
    if not runs:
        raise ValueError("No training runs available")

    def _sort_key(run: dict) -> tuple[int, str, int]:
        state = (run.get("training_activity") or {}).get("state")
        is_running = 1 if state == "running" else 0
        start = str(run.get("training_start_bjt") or "")
        rounds = len(run.get("rows") or [])
        return (is_running, start, rounds)

    return max(runs, key=_sort_key)


def build_public_bundle(
    runs: list[dict],
    inventories: dict[str, dict] | None = None,
    history_catalog: list[dict] | None = None,
    *,
    consume_rows: bool = False,
) -> dict:
    """Assemble the top-level 8773-compatible curves payload from projected runs.

    A publisher owning the input can replace rows as it sanitizes them,
    avoiding a second full copy of every expanded experiment.
    """
    inventories = inventories or {}
    enriched = []
    # History may still contain a previous public ID during a live rename.
    replaced = {alias for run in runs for alias in run.get("run_aliases", [])}
    for run in runs:
        if run["run_id"] in replaced:
            continue
        copy = dict(run)
        copy["inventory_available"] = copy["run_id"] in inventories
        enriched.append(copy)
    primary = select_default_run(enriched)
    comparisons = [r for r in enriched if r["run_id"] != primary["run_id"]]
    # Order comparisons newest-started first
    comparisons.sort(key=lambda r: (str(r.get("training_start_bjt") or ""), len(r.get("rows") or [])), reverse=True)
    payload = dict(primary)
    payload["default_monitor_run"] = primary["run_id"]
    payload["comparisons"] = comparisons
    if history_catalog is not None:
        payload["history_catalog"] = history_catalog
    payload["updated_at"] = time.time()
    if not consume_rows:
        return sanitize_public_payload(payload)
    # The top-level dicts are shallow copies. Preserve key order and apply
    # the same sanitizer to every value, including non-row metadata.
    all_runs = [payload, *comparisons]
    owned = []
    for i, run in enumerate(all_runs):
        if isinstance(run.get("rows"), list):
            owned.append((i, run["rows"]))
            run["rows"] = None
    public = sanitize_public_payload(payload)
    clean_runs = [public, *public["comparisons"]]
    for i, rows in owned:
        for j, row in enumerate(rows):
            rows[j] = sanitize_public_payload(row)
        clean_runs[i]["rows"] = rows
    return public


def collect_live_bundle(
    *,
    host_alias: str = "BJ4-5090",
    ssh_config: Path = DEFAULT_BJ4_SSH_CONFIG,
    run_specs: tuple[dict, ...] = DEFAULT_BEIJING_RUNS,
    with_inventories: bool = False,
    max_inventory_rows: int = 128,
) -> tuple[dict, dict[str, dict]]:
    """Collect real runs (and optional latest-checkpoint inventories) from BJ4-5090."""
    starts = _detect_start_epoch_remote(
        host_alias,
        ssh_config,
        run_specs[0]["python"],
        [s["directory"] for s in run_specs],
    )
    projected_runs: list[dict] = []
    inventories: dict[str, dict] = {}
    for spec in run_specs:
        start_bjt = _format_bjt(starts.get(spec["directory"]))
        try:
            proj = fetch_beijing_run(
                spec,
                host_alias=host_alias,
                ssh_config=ssh_config,
                start_bjt=start_bjt,
            )
        except RuntimeError:
            continue
        if with_inventories:
            inv = fetch_beijing_inventory(
                spec,
                proj,
                host_alias=host_alias,
                ssh_config=ssh_config,
                max_rows=max_inventory_rows,
            )
            if inv is not None:
                inventories[proj["run_id"]] = inv
        projected_runs.append(proj)
    projected_runs = reconcile_live_and_archived(projected_runs, load_archived_runs())
    projected_runs = stitch_branch_lineage(projected_runs, run_specs)
    catalog = load_history_catalog(available_runs=projected_runs)
    curves = build_public_bundle(projected_runs, inventories, history_catalog=catalog)
    return curves, inventories


def write_bundle_atomic(out_dir: Path, curves: dict, inventories: dict[str, dict]) -> None:
    """Atomically write curves.json, trajectories/<run_id>.json, and manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    def _atomic_write(path: Path, data: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        # Stream the large history snapshot. Escaped Unicode also keeps
        # Python's JSON input buffer at one byte per character on reload.
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        os.replace(tmp, path)

    for run_id, inv in inventories.items():
        _atomic_write(traj_dir / f"{run_id}.json", inv)
    _atomic_write(out_dir / "curves.json", curves)
    manifest = {
        "updated_at": curves.get("updated_at"),
        "default_monitor_run": curves.get("default_monitor_run"),
        "runs": [
            {
                "run_id": r["run_id"],
                "label": r.get("label"),
                "state": (r.get("training_activity") or {}).get("state"),
                "rounds": int(r.get("row_count") or len(r.get("rows") or [])),
                "inventory_available": bool(r.get("inventory_available")),
            }
            for r in [curves, *curves.get("comparisons", [])]
        ],
    }
    _atomic_write(out_dir / "manifest.json", manifest)


def publish_bundle_http(
    site_url: str,
    key_file: Path,
    curves: dict,
    inventories: dict[str, dict],
    timeout: int = 20,
) -> list[tuple[str, int]]:
    """Publish curves and per-run inventories via authenticated PUT requests."""
    token = key_file.read_text(encoding="utf-8").strip()
    base = site_url.rstrip("/")
    results: list[tuple[str, int]] = []

    def _put(path: str, data: dict) -> int:
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            base + path,
            data=body,
            method="PUT",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status)

    for run_id, inv in inventories.items():
        ep = f"/api/monitor/trajectories/{urllib.parse.quote(run_id, safe='')}"
        results.append((ep, _put(ep, inv)))
    results.append(("/api/monitor/curves", _put("/api/monitor/curves", curves)))
    return results


def _serve_local_preview(bundle_dir: Path, template_root: Path, port: int) -> None:
    """Serve live snapshots against the repo's monitor frontend for desktop/mobile QA."""
    ws_css = (ROOT / "tools/monitor_web/workspace.css").read_text(encoding="utf-8")
    inv_js = (ROOT / "tools/monitor_web/inventory.js").read_text(encoding="utf-8")
    tpl_train = (template_root / "templates/training.html").read_text(encoding="utf-8")
    tpl_traj = (template_root / "templates/trajectories.html").read_text(encoding="utf-8")
    rendered_index = dashboard_html(tpl_train).replace("<body>", '<body data-report-site="true">', 1)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, mime: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            if parsed.path in ("/api/state", "/api/curves", "/api/monitor/curves"):
                p = bundle_dir / "curves.json"
                if not p.is_file():
                    self.send_error(404)
                    return
                self._send(200, p.read_bytes(), "application/json")
                return
            if parsed.path in ("/api/run-curves", "/api/monitor/run-curves"):
                run_id = (query.get("run") or [""])[0]
                if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
                    self.send_error(400)
                    return
                p = bundle_dir / "run-curves" / f"{run_id}.json"
                if not p.is_file():
                    self.send_error(404)
                    return
                self._send(200, p.read_bytes(), "application/json")
                return
            if parsed.path in ("/api/trajectories", "/api/monitor/trajectories"):
                run_id = (query.get("run") or [""])[0]
                if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
                    self.send_error(400)
                    return
                p = bundle_dir / "trajectories" / f"{run_id}.json"
                if not p.is_file():
                    self.send_error(404)
                    return
                self._send(200, p.read_bytes(), "application/json")
                return
            if parsed.path in ("/", "/index.html", "/monitor"):
                self._send(200, rendered_index.encode("utf-8"), "text/html")
                return
            if parsed.path in ("/trajectories", "/trajectories.html"):
                run_id = (query.get("run") or [""])[0]
                back_keys = ("from", "run", "compare", "group", "range", "axis", "q", "y")
                back_q = {k: query[k][0] for k in back_keys if k in query}
                back_href = "/?" + urllib.parse.urlencode(back_q) if back_q else "/"
                data_url = "/api/trajectories?" + urllib.parse.urlencode({"run": run_id})
                page = (
                    tpl_traj.replace('href="/"', 'id="back-curves" href="' + escape(back_href, quote=True) + '"', 1)
                    .replace("'/api/trajectories'", json.dumps(data_url))
                    .replace('"/api/trajectories"', json.dumps(data_url))
                    .replace("</style>", f"</style><style>{ws_css}</style>", 1)
                    .replace("filter();notice(value);", "restoreDeckFilters();filter();notice(value);")
                    .replace("refresh();setInterval", "document.body.dataset.reportSite='true';\n" + inv_js + "\nrefresh();setInterval")
                )
                self._send(200, page.encode("utf-8"), "text/html")
                return
            self.send_error(404)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"Report monitor preview: http://127.0.0.1:{httpd.server_port}/", flush=True)
        httpd.serve_forever()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect, sanitize, and publish STS-RL training monitor snapshots.")
    parser.add_argument("--host", default="BJ4-5090", help="SSH host alias for Beijing training server.")
    parser.add_argument("--ssh-config", type=Path, default=DEFAULT_BJ4_SSH_CONFIG)
    parser.add_argument("--write-dir", type=Path, default=None, help="Directory to write curves.json and trajectories/.")
    parser.add_argument("--publish-site", default=None, help="Report site base URL for authenticated PUT publishing.")
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--with-inventories", action="store_true", help="Also collect latest-checkpoint deck/relic snapshots.")
    parser.add_argument("--max-inventory-rows", type=int, default=128)
    parser.add_argument("--interval", type=int, default=0, help="Repeat every N seconds (0 = single run).")
    parser.add_argument("--serve-dir", type=Path, default=None, help="Serve a local report-site preview from DIR.")
    parser.add_argument("--template-root", type=Path, default=None, help="Directory containing templates/ for --serve-dir.")
    parser.add_argument("--port", type=int, default=18774)
    args = parser.parse_args(argv)

    if args.serve_dir:
        if not args.template_root:
            parser.error("--template-root is required with --serve-dir")
        _serve_local_preview(args.serve_dir, args.template_root, args.port)
        return 0

    while True:
        curves, inventories = collect_live_bundle(
            host_alias=args.host,
            ssh_config=args.ssh_config,
            with_inventories=args.with_inventories,
            max_inventory_rows=args.max_inventory_rows,
        )
        if args.write_dir:
            write_bundle_atomic(args.write_dir, curves, inventories)
        if args.publish_site:
            statuses = publish_bundle_http(args.publish_site, args.key_file, curves, inventories)
            print("Published:", statuses, flush=True)
        summary = [
            f"{r['run_id']}:R{len(r.get('rows') or [])}({(r.get('training_activity') or {}).get('state')})"
            for r in [curves, *curves.get("comparisons", [])]
        ]
        print(f"default={curves['default_monitor_run']} | " + " | ".join(summary), flush=True)
        if args.interval <= 0:
            break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
