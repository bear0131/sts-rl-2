"""Single-game inference and native search inspection in the active trainer's runtime.

The monitor sends this module over its existing SSH connection. Only trusted local
launch metadata and the trainer's committed checkpoints are opened on the worker.
"""

from collections import OrderedDict
from dataclasses import replace
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import sysconfig
import time
import traceback
import zlib

import numpy as np
import torch

from sts2.checkpoint import observation_digest
from sts2.decision.upper_tokens import EXIT
from sts2.game import action_space as A, native_actions as C
from sts2.learning.token_ppo import TokenAgent, TokenConfig, device_obs
from sts2.learning.token_rollout import stacked
from sts2.session import Session
from sts2.token_train import weight_vector


def packed(value):
    return zlib.compress(
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(), 2
    )


def unpacked(value):
    return json.loads(zlib.decompress(value))


def summary(board):
    return {k: board[k] for k in ("act", "floor", "hp", "max_hp", "gold", "room")}


def combat_board(canon, context):
    player = canon["player"]
    return dict(
        context,
        phase="combat",
        turn=canon["turn"],
        hp=player["hp"],
        max_hp=player["max_hp"],
        gold=player["gold"],
        player=player,
        monsters=canon["monsters"],
        hand=canon["hand"],
        piles={k: len(canon[k]) for k in ("draw", "discard", "exhaust")},
    )


def watch_board(env):
    # The former Watch page and the training game share this public canonical.
    thick = env.thick
    canon = thick.obs_canonical()
    g = canon["global"]
    board = {
        k: g[k]
        for k in (
            "act",
            "floor",
            "hp",
            "max_hp",
            "gold",
            "boss",
            "relics",
            "relic_counters",
            "deck",
            "potions",
        )
    }
    board.update(room=thick.gc.cur_room.name, phase=canon["phase"], options=canon.get("options", {}))
    if canon.get("player"):
        board = combat_board(canon, board)
    if getattr(env, "split_targets", False):
        board["split_targets"] = True
        board["pending_target"] = env._pending
    if env._at_combat_exit_anchor():
        board["phase"] = "anchor"
    if board["room"] == "INVALID":
        board["room"] = "NEOW" if board["options"].get("neow") else board["phase"].upper()
    flow = env._sequential_rewards
    if board["phase"] == "combat_reward" and flow is not None:
        board["reward"] = flow.render(env)
    x, y = thick.gc.cur_map_node_x, thick.gc.cur_map_node_y
    board["position"] = [x, y]
    board["options"].pop("full_map", None)
    return board


def action_label(env, aid, board, legal):
    if board["phase"] == "anchor":
        return ["anchor"]
    if board["phase"] == "combat":
        if aid == C.AUTOREGRESSIVE_END:
            return ["end"]
        if board.get("pending_target"):
            return ["target", aid - 1]
        if aid < C.AUTOREGRESSIVE_PICK:
            potion = aid >= C.AUTOREGRESSIVE_POTION
            slot, target = divmod(aid - (C.AUTOREGRESSIVE_POTION if potion else C.AUTOREGRESSIVE_PLAY), 6)
            return ["potion" if potion else "play", slot, None if target == 5 else target]
        if aid < C.AUTOREGRESSIVE_MULTI:
            return ["pick", aid - C.AUTOREGRESSIVE_PICK]
        if aid < C.AUTOREGRESSIVE_STOP:
            return ["multi", aid - C.AUTOREGRESSIVE_MULTI]
        return ["confirm"]
    if board["phase"] == "combat_reward" and env._sequential_rewards:
        label = env._sequential_rewards.describe_action(aid)
        if label:
            return ["text", label]
    action, _ = A.resolve(aid, legal, env._pending, env._phase())
    return list(action) if action is not None else ["text", str(aid)]


def load_world_sampler(run):
    """Older game bindings omit the CPU entry point. Bind the very source used by the CUDA rules."""
    import slaythespire

    if hasattr(slaythespire.BattleContext, "nosl_redeterminize"):
        return slaythespire.BattleContext.nosl_redeterminize
    build = Path(slaythespire.__file__).parent
    entries = (build / "CMakeCache.txt").read_text().splitlines()
    cache = {
        s.split(":", 1)[0]: s.split("=", 1)[1]
        for s in entries
        if s and not s.startswith(("#", "//")) and ":" in s and "=" in s
    }
    game = build.parent / "game"
    inputs = Path(cache["STS_CUDA_INPUTS"]) / "dependency-snapshot/deviceflex141/generated"
    source = b"""#include <algorithm>
#include <pybind11/pybind11.h>
#include "combat/BattleContext.h"
#include "src/sim/search/Nosl.cpp"
PYBIND11_MODULE(sts_watch_world, m) {
    m.def("sample", &sts::search::noslRedeterminize);
}
"""
    library = build / "libsts_game.so"
    tag = hashlib.sha256(
        source
        + (inputs / "src/sim/search/Nosl.cpp").read_bytes()
        + str((build, library.stat().st_mtime_ns, sys.version)).encode()
    ).hexdigest()[:20]
    directory = run.parent / "simulator-cache" / tag
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ("sts_watch_world" + sysconfig.get_config_var("EXT_SUFFIX"))
    if not target.is_file():
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        includes = [game / "include", game / "vendor", inputs, *cache["pybind11_INCLUDE_DIRS"].split(";")]
        subprocess.run(
            [
                cache["CMAKE_CXX_COMPILER"],
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-O2",
                "-fvisibility=hidden",
                *["-I" + str(p) for p in includes],
                "-x",
                "c++",
                "-",
                "-x",
                "none",
                str(library),
                "-Wl,-rpath," + str(build),
                "-o",
                str(tmp),
            ],
            input=source,
            check=True,
            timeout=90,
        )
        tmp.replace(target)
    spec = importlib.util.spec_from_file_location("sts_watch_world", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sample


def clone_world(env, world_seed):
    branch = env.fork_run()
    sample_world(branch.thick.bc, int(world_seed))
    branch._invalidate_backend_cache()
    return branch


def world_rng(words):
    lo, hi, inc_lo, inc_hi = map(int, words)
    pcg = np.random.PCG64(0)
    pcg.state = dict(
        bit_generator="PCG64",
        state=dict(state=lo | hi << 64, inc=inc_lo | inc_hi << 64),
        has_uint32=0,
        uinteger=0,
    )
    return np.random.Generator(pcg)


def draw_action(ids, logits, rng):
    scores = logits[ids].astype(np.float64)
    cdf = np.exp(scores - scores.max()).cumsum()
    return int(ids[np.searchsorted(cdf, rng.random() * cdf[-1], side="right")])


def cpu_search(model, cfg, game, batch, rng, device):
    """The native CPU battle, trained branch policy and pre-reward critic.

    Use the same production action permutation, paired worlds and exact budget.
    Keep the original action tape for every leaf. Inspecting it never resamples.
    """
    from sts2.search.decision import root_request
    from sts2.search.paired_roots import order_request

    env = game.env
    legal = np.flatnonzero(batch["combat_legal"][0])
    boss = bool(batch["combat_is_boss"].any())
    budget = cfg.boss_budget if boss else cfg.normal_budget
    nonce = int(rng.integers(2**63 - 1))
    obs = {k: v[0] for k, v in batch.items()}
    plan = root_request(env, obs, nonce, budget, boss=boss)
    order = order_request(plan, legal, rng.permutation(len(legal)), nonce, budget)
    worlds = plan["worlds"]
    draw_select = int(obs["select_zone"].item()) == 2
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and model.search_bf16):
        prefix = model.student.prepare_prefix(model.teacher.prepare_prefix(device_obs(batch, device), EXIT))
    leaves = []
    values = np.empty(budget, dtype=np.float32)
    for start in range(0, budget, 128):
        lanes = []
        try:
            for j in range(start, min(start + 128, budget)):
                w, a = divmod(j, len(order))
                seed, *pcg = worlds[w]
                branch = clone_world(env, seed)
                aid = int(order[a])
                if draw_select and int(plan["action_bits"][a]) >> 29 == 2:
                    remapped = branch.thick.bc.remap_draw_selection_from(
                        env.thick.bc, int(plan["action_bits"][a])
                    )
                    aid = {b: i for i, b in branch._joint_policy_actions()}[remapped]
                tape = dict(action=int(order[a]), moves=[], world=w)
                leaves.append(tape)
                lanes.append(dict(env=branch, action=aid, rng=world_rng(pcg), tape=tape, j=j))
            active = lanes.copy()
            while active:
                continuing, scoring, cutoffs = [], [], []
                for lane in active:
                    branch, tape = lane["env"], lane["tape"]
                    aid = lane["action"]
                    obs, _, term, trunc, info = branch.step(aid)
                    if trunc or info.get("dead_screen"):
                        raise RuntimeError("搜索链提前中断")
                    tape["moves"].append(aid)
                    lane["obs"] = obs
                    if term:
                        values[lane["j"]] = 0.0
                        tape["end"] = "death"
                    elif branch._at_combat_exit_anchor() or len(tape["moves"]) >= plan["depth_limit"]:
                        tape["end"] = "anchor" if branch._at_combat_exit_anchor() else "cutoff"
                        cutoffs.append(lane)
                    else:
                        continuing.append(lane)
                        ids = np.flatnonzero(obs["combat_legal"])
                        if len(ids) == 1:
                            lane["action"] = int(ids[0])
                        else:
                            lane["ids"] = ids
                            scoring.append(lane)
                for rows, use_value in ((scoring, False), (cutoffs, True)):
                    if not rows:
                        continue
                    tensor = device_obs(stacked([row["obs"] for row in rows]), device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and model.search_bf16):
                        if use_value:
                            result = model.teacher.value(tensor).flatten()
                        else:
                            owners = torch.zeros(len(rows), dtype=torch.long, device=device)
                            result = model.student.branch_logits(model.teacher, prefix, tensor, owners)
                    for lane, output in zip(rows, result.float().cpu().numpy(), strict=True):
                        if use_value:
                            values[lane["j"]] = float(output)
                        else:
                            lane["action"] = draw_action(lane["ids"], output, lane["rng"])
                active = continuing
            for lane in lanes:
                tape = lane["tape"]
                tape["leaf_value"] = float(values[lane["j"]])
                tape["end_digest"] = observation_digest(lane["obs"])
        finally:
            for lane in lanes:
                lane["env"].close()
    if not np.isfinite(values).all():
        raise ValueError("搜索产生非有限叶值")
    buttons = np.resize(order, budget)
    width = batch["combat_legal"].shape[1]
    visits = np.bincount(buttons, minlength=width)
    sums = np.bincount(buttons, weights=values, minlength=width)
    means = np.divide(sums, visits, out=np.zeros(width), where=visits > 0).astype(np.float32)
    return means[None], visits[None], dict(seeds=[int(w[0]) for w in worlds], leaves=leaves)


def load_model(run, rank, number, space):
    directory = run / f"rank{rank}"
    report = json.loads((directory / f"round-{number}.json").read_bytes())
    saved = torch.load(directory / f"checkpoint-{number}.pt", map_location="cpu", weights_only=False)
    sig = saved["signature"]
    if (saved["rank"], saved["round"], sig["run_id"]) != (rank, number, run.name):
        raise RuntimeError("存档身份与请求不一致")
    cfg = replace(TokenConfig(**sig["config"]), slots=1)
    model = TokenAgent.from_checkpoint(space, saved).eval()
    precision = saved.get("precision", {})
    model.rollout_bf16 = precision.get("rollout_teacher", "bfloat16") == "bfloat16"
    model.search_bf16 = precision.get("search_teacher", "bfloat16") == "bfloat16"
    digest = hashlib.sha256(weight_vector(model).numpy()).hexdigest()
    if digest != report["weight_sha256"] or report["run_id"] != run.name or report["round"] != number:
        raise RuntimeError("权重与共同轮报的摘要不一致")
    return model, cfg, digest


@torch.no_grad()
def decide(model, cfg, number, game, obs, seed, index, board):
    device = next(model.parameters()).device
    search_seed, action_seed = np.random.SeedSequence([seed, index]).spawn(2)
    batch = stacked([obs])
    legal = batch["combat_legal"]
    buttons = np.flatnonzero(legal[0]).tolist()
    means, visits = np.zeros_like(legal, np.float32), np.zeros_like(legal, np.int32)
    trace = {}
    # Checkpoint N supplies the policy that would collect rollout N+1.
    if (
        number + 1 >= cfg.anchor_round
        and board["phase"] == "combat"
        and len(buttons) > 1
        and "Runic Dome" not in board["relics"]
    ):
        means, visits, trace = cpu_search(model, cfg, game, batch, np.random.default_rng(search_seed), device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and model.rollout_bf16):
        x = device_obs(batch, device)
        before, value = model.teacher(x)
        logits = before
        if visits.any():
            logits, value = model.teacher(
                dict(
                    x,
                    search_mean=torch.as_tensor(means, device=device),
                    search_seen=torch.as_tensor(visits > 0, device=device),
                )
            )
    prior = before.float().softmax(1)[0].cpu().numpy()
    probs = np.exp(logits.float().log_softmax(1)[0].cpu().numpy().astype(np.float64))
    cdf = probs.cumsum()
    sampled = int((cdf <= np.random.default_rng(action_seed).random() * cdf[-1]).sum())
    semantic = game.env._legal() if board["phase"] not in ("combat", "anchor") else ()
    actions = [
        dict(
            id=a,
            label=action_label(game.env, a, board, semantic),
            prior=float(prior[a]),
            policy=float(probs[a]),
            visits=int(visits[0, a]),
            q=float(means[0, a]) if visits[0, a] else None,
        )
        for a in buttons
    ]
    if sampled not in buttons:
        raise RuntimeError("策略采样越出合法动作")
    result = dict(
        value=float(value.flatten()[0]),
        sampled=sampled,
        actions=actions,
        visits=int(visits.sum()),
        worlds=len(trace.get("seeds", [])),
    )
    return result, trace


class Play:
    def __init__(self, seed, number, *, split_targets=False):
        self.split_targets = split_targets
        self.game = Session(None, split_targets=True) if split_targets else Session(None)
        self.obs = self.game.reset(seed)
        self.seed, self.number = seed, number
        self.nodes, self.actions, self.tapes = [], [], []
        self.tree, self.maps, self.worlds = [], {}, OrderedDict()
        self.done = False
        self.used = time.monotonic()

    def append(self, model, cfg, reward=0.0, done=False):
        board = watch_board(self.game.env)
        if board["act"] not in self.maps:
            x, y = board["position"]
            self.maps[board["act"]] = self.game.env.thick.rmap.full_view(x, y)
        index = len(self.nodes)
        decision, tape = (
            ({}, {})
            if done
            else decide(model, cfg, self.number, self.game, self.obs, self.seed, index, board)
        )
        state = dict(board=board, decision=decision, reward=reward, done=done, index=index)
        self.nodes.append(packed(state))
        self.tree.append(
            dict(
                summary(board),
                phase=board["phase"],
                index=index,
                worlds=decision.get("worlds", 0),
                position=board["position"],
            )
        )
        self.tapes.append(packed(tape) if tape else None)
        self.done = done
        return state

    def cache_world(self, index, world, paths):
        self.worlds[index, world] = packed(paths)
        while len(self.worlds) > 16:
            self.worlds.popitem(last=False)

    def paths(self, index, world):
        key = index, world
        if key not in self.worlds:
            clone = None
            root = self.game
            try:
                if index != len(self.actions):
                    root = clone = Session(None, split_targets=True) if self.split_targets else Session(None)
                    clone.reset(self.seed)
                    for action in self.actions[:index]:
                        clone.step(action)
                tape = unpacked(self.tapes[index])
                paths = []
                for leaf in tape["leaves"]:
                    if leaf["world"] != world:
                        continue
                    branch = clone_world(root.env, tape["seeds"][world])
                    nodes = []
                    try:
                        for aid in leaf["moves"]:
                            obs = branch.step(aid)[0]
                            board = watch_board(branch)
                            nodes.append(dict(board=board, action=aid))
                        if observation_digest(obs) != leaf["end_digest"]:
                            raise RuntimeError("搜索链回放的终点与原始叶节点不一致")
                    finally:
                        branch.close()
                    paths.append(
                        dict(
                            action=leaf["action"], nodes=nodes, leaf_value=leaf["leaf_value"], end=leaf["end"]
                        )
                    )
                self.cache_world(index, world, paths)
            finally:
                if clone:
                    clone.close()
        self.worlds.move_to_end(key)
        return unpacked(self.worlds[key])


class Viewer:
    def __init__(self, run, rank):
        self.run, self.rank = run, rank
        self.games, self.models = {}, {}
        self.active = None

    def activate(self, number, space):
        if number not in self.models:
            self.models[number] = load_model(self.run, self.rank, number, space)
        if self.active != number:
            if self.active in self.models:
                self.models[self.active][0].cpu()
            self.models[number][0].cuda()
            self.active = number
        return self.models[number]

    def cleanup(self):
        now = time.monotonic()
        for key, game in list(self.games.items()):
            if now - game.used > 1800:
                self.games.pop(key).game.close()
        used = {g.number for g in self.games.values()}
        for number in set(self.models) - used:
            del self.models[number]
            if self.active == number:
                self.active = None
        gc.collect()

    def handle(self, msg):
        op = msg["op"]
        if op == "new":
            self.cleanup()
            old = msg.get("game")
            if len(self.games) >= 6 and old not in self.games:
                return 429, {"error": "模拟器已有六局在使用，请稍后再开局"}
            game = Play(msg["seed"], msg["round"])
            try:
                model, cfg, digest = self.activate(game.number, game.game.env.observation_space)
                if getattr(model.teacher, "split_targets", False):
                    game.game.close()
                    game = Play(msg["seed"], msg["round"], split_targets=True)
                game.append(model, cfg)
            except BaseException:
                game.game.close()
                raise
            key = secrets.token_urlsafe(24)
            self.games[key] = game
            if old in self.games:
                self.games.pop(old).game.close()
        else:
            key = msg.get("game")
            game = self.games.get(key)
            if game is None or time.monotonic() - game.used > 1800:
                return 410, {"error": "本局已过期，请重新开局"}
            game.used = time.monotonic()
            model, cfg, digest = self.models[game.number]
        tip = len(game.nodes) - 1
        index = msg.get("index", tip)
        if not 0 <= index <= tip:
            return 400, {"error": "节点不存在"}
        if op == "step":
            if index != tip or game.done:
                return 409, {"error": "主线位置已改变，请回到主线末端"}
            state = unpacked(game.nodes[tip])
            action = msg.get("action", state["decision"]["sampled"])
            if action not in {a["id"] for a in state["decision"]["actions"]}:
                return 400, {"error": "这个动作在当前局面不可用"}
            model, cfg, _ = self.activate(game.number, game.game.env.observation_space)
            saved = game.game.snapshot(game.obs)
            try:
                game.obs, reward, term, trunc, _ = game.game.step(action)
                game.append(model, cfg, reward, term or trunc)
            except BaseException:
                game.obs = game.game.restore(saved)
                raise
            game.actions.append(action)
            tip = index = tip + 1
        state = unpacked(game.nodes[index])
        if op == "world":
            world = msg["world"]
            if not 0 <= world < state["decision"].get("worlds", 0):
                return 400, {"error": "搜索世界编号越界"}
            return 200, dict(index=index, world=world, paths=game.paths(index, world))
        start = msg.get("after", -1) + 1 if op != "new" else 0
        return 200, dict(
            game=key,
            run=self.run.name,
            round=game.number,
            anchor_round=cfg.anchor_round,
            split_targets=game.split_targets,
            digest=digest,
            seed=game.seed,
            tip=tip,
            state=state,
            tree=game.tree[start:],
            taken=game.actions[index] if index < len(game.actions) else None,
            map=game.maps[state["board"]["act"]],
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    sample_world = load_world_sampler(Path(sys.argv[1]))
    service = Viewer(Path(sys.argv[1]), int(sys.argv[2]))
    for line in sys.stdin:
        try:
            status, data = service.handle(json.loads(line))
        except FileNotFoundError:
            status, data = 503, {"error": "共同存档正在轮转，请稍后再开局"}
        except Exception:
            traceback.print_exc(file=sys.stderr)
            status, data = 503, {"error": "本次推理未完成，请重试或查看模拟器日志"}
        print("SIM " + json.dumps([status, data], allow_nan=False, separators=(",", ":")), flush=True)
