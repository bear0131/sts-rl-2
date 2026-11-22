"""Compare combat layouts on the exact same recorded nonforced branch rows."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from sts2.checkpoint import Generation
from sts2.learning.token_ppo import TokenAgent, TokenConfig
from sts2.search.support import state_digest


def capture(source, checkpoint, path, count):
    from sts2.learning.token_rollout import stacked
    from sts2.search.token_search import TokenSearch
    from tools.record_search_actions import restore_games

    if count <= 0:
        raise ValueError("the panel must contain at least one branch decision")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    games, obs = restore_games(Generation(source).rank(ck["rank"]))
    agent = TokenAgent(games[0].env.observation_space).cuda().eval()
    agent.load_state_dict(ck["agent"])
    random = np.random.default_rng()
    random.bit_generator.state = ck["rng"][-2]
    engine = TokenSearch(agent, TokenConfig(), random)
    original = engine.score_student
    rows, owners, memories = defaultdict(list), [], {}
    captured = frames = 0

    class PanelComplete(Exception):
        pass

    def observe(cache, inputs, root):
        nonlocal captured, frames
        frames += 1
        # Sample across root owners and across successive actual search depths.
        n = min(384, len(root), count - captured)
        idx = torch.linspace(0, len(root) - 1, n, device=root.device).long()
        selected = root[idx]
        static = agent.teacher._source_key({k: inputs[k][idx] for k in cache.fields}, cache.fields)
        same = (static == cache.source[selected]).all(1)
        idx, selected = idx[same], selected[same]
        for key, value in inputs.items():
            rows[key].append(value[idx].cpu())
        owners.append(selected.cpu())
        captured += len(idx)
        if captured == count:
            memories.update(
                layers=[(k.cpu(), v.cpu()) for k, v in cache.memory.layers],
                present=cache.memory.present.cpu(),
            )
            raise PanelComplete
        return original(cache, inputs, root)

    engine.score_student = observe
    try:
        engine(games, stacked(obs))
    except PanelComplete:
        pass
    finally:
        engine.close()
        for game in games:
            game.close()
    if captured != count:
        raise ValueError("too few actual search branch decisions for this panel")
    panel = dict(
        obs={k: torch.cat(v) for k, v in rows.items()},
        owners=torch.cat(owners),
        memory=memories,
        frames=frames,
        checkpoint_round=ck["round"],
        rank=ck["rank"],
        weights=state_digest(ck["agent"]),
    )
    with gzip.open(path, "wb", compresslevel=1) as file:
        torch.save(panel, file)
    print(
        json.dumps(
            dict(
                rows=captured,
                rank=ck["rank"],
                frames=frames,
                owners=len(panel["owners"].unique()),
                bytes=path.stat().st_size,
            )
        ),
        flush=True,
    )


class Layout:
    """The same packed two-block kernel can query actions or the existing entity slots."""

    def __init__(self, obs, owners, teacher, student, lower, compact):
        from tools.benchmark_combat_branches import native_layout

        self.obs, self.owners, self.compact = obs, owners, compact
        self.lower, self.student = lower, student
        self.legal = obs["combat_legal"].bool()
        n = len(owners)
        if compact:
            x, present, _, _ = lower.token_inputs(obs)
            kept, query = native_layout(present, obs)
            # Move selected entities to the tail for the last-query kernel. Entity identity is already encoded.
            order = torch.argsort(torch.where(kept, query.long(), 2), dim=1, stable=True)
            keep = kept.gather(1, order)
            self.key_present = present.gather(1, order)[keep].contiguous()
            self.x = x.gather(1, order[..., None].expand_as(x))[keep].bfloat16().contiguous()
            qq = query.sum(1)
            shape = torch.stack((kept.sum(1) - qq, torch.zeros_like(qq), qq), 1)
            self.rows, columns = query.nonzero().T.contiguous()
            self.qmap = torch.zeros((n, 121), dtype=torch.long, device=x.device)
            self.qmap[self.rows, columns] = torch.arange(len(self.rows), device=x.device)
            self.source_map = torch.cat((self.qmap[:, 1:11], self.qmap[:, 16:21]), 1)
            self.unprojected = None
        else:
            decision = teacher.combat_decision(obs)
            groups = decision.groups()
            keep = torch.cat([g.present for g in groups], 1)
            self.unprojected = (
                torch.cat([g.vectors for g in groups], 1)[keep].bfloat16().contiguous()
            )
            self.x = student.input(self.unprojected).contiguous()
            shape = torch.stack([g.present.sum(1) for g in groups], 1)
            self.rows, j = decision.actions.present.nonzero().T.contiguous()
            self.buttons = decision.ids[self.rows, j]
            self.key_present = None
        self.counts = F.pad(shape.int(), (0, 2)).contiguous()
        total, qq = self.counts[:, :3].sum(1).int(), self.counts[:, 2]
        self.starts = (
            torch.stack((total.cumsum(0) - total, qq.cumsum(0) - qq), 1).int().contiguous()
        )
        self.query_count = len(self.rows)
        self.max_t, self.max_q = int(total.max()), int(qq.max())
        self.residual_ids = torch.zeros(
            (self.query_count, 2), dtype=torch.long, device=self.x.device
        )
        self.residual_ids[:, 0] = (self.starts[:, 0] + total - qq - self.starts[:, 1])[
            self.rows
        ] + torch.arange(self.query_count, device=self.x.device)

    def trunk(self, memory, prefix_width, *, project=False):
        import triton
        from sts2.search.packed_student import normalized, _attend

        x = self.student.input(self.unprojected) if project and not self.compact else self.x
        _, norm = normalized(self.student.layers[0].norm1, x)
        for i, layer in enumerate(self.student.layers):
            last = i == len(self.student.layers) - 1
            qkv = layer.qkv(norm)
            h = x.new_empty((self.query_count if last else len(x), layer.width))
            width = self.max_q if last else self.max_t
            _attend[(len(self.owners), triton.cdiv(width, 16), 4)](
                qkv,
                self.counts,
                self.starts,
                self.owners,
                *memory.layers[i],
                memory.present,
                h,
                prefix_width,
                max(16, triton.next_power_of_2(prefix_width + self.max_t)),
                last,
                16,
                4,
                16,
                32,
                self.compact,
                self.key_present,
            )
            x, norm = normalized(layer.norm2, x, layer.mix(h), self.residual_ids if last else None)
            delta = layer.ff2(torch.relu(layer.ff1(norm)))
            if last:
                x = x + delta
            else:
                x, norm = normalized(self.student.layers[i + 1].norm1, x, delta)
        return x

    def logits(self, x):
        if not self.compact:
            out = x.new_full(self.legal.shape, -torch.inf)
            out[self.rows, self.buttons] = self.student.head(x).flatten()
            return out
        from sts2.game import encode

        net = self.lower
        x = net.norm(x)
        state = x[self.qmap[:, 0]]
        pointer = (net.pointer_key(x) * net.pointer_query(state)[self.rows]).sum(-1) * net.config.width**-0.5
        source = torch.cat(
            (
                net.end(state),
                pointer[self.qmap[:, 1:11]],
                pointer[self.qmap[:, 16:21]],
                pointer[self.qmap[:, 25:121]],
            ),
            1,
        )
        logits = net.complete_head(
            source,
            state,
            x[self.source_map],
            x[self.qmap[:, 11:16]],
            self.legal,
            selected=self.obs["select_hand_mask"],
            remaining=(self.obs["pick_remaining"] * encode.PICK_SCALE).round(),
        )
        return logits.masked_fill(~self.legal, -torch.inf)


def timed_graphs(functions, repeats):
    """Alternate whole CUDA graphs and report paired medians and tails on the same device."""
    if repeats <= 0:
        raise ValueError("at least one measured repetition is required")
    graphs, keep = {}, {}
    for label, fn in functions.items():
        keep[label] = fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            keep[label] = fn()
        graphs[label] = graph
    times = defaultdict(list)
    items = list(graphs.items())
    for turn in range(4 + repeats):
        for label, graph in items[turn % len(items) :] + items[: turn % len(items)]:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            if turn >= 4:
                times[label].append(a.elapsed_time(b))
    for graph in graphs.values():
        graph.reset()
    return {
        name: dict(
            p50_ms=float(np.median(nums)), p95_ms=float(np.quantile(nums, 0.95)), samples_ms=nums
        )
        for name, nums in times.items()
    }


def validate_layout(obs, owners, memory, teacher, student, lower, width, compact):
    """Compare the packed kernel and heads with the independent dense PyTorch definitions."""
    from unittest.mock import patch

    layout = Layout(obs, owners, teacher, student, lower, compact)
    actual = layout.logits(layout.trunk(memory, width)).float()
    prefix = memory.rows(owners) if width else None
    if compact:
        x, mask, spans, required = lower.token_inputs(obs)
        x = x.bfloat16()
        allow = mask[:, None, None, :]
        if width:
            allow = torch.cat((prefix.present[:, None, None, :], allow), -1)
        for i, layer in enumerate(student.layers):
            q, k, v = layer.project(x)
            if width:
                k = torch.cat((prefix.layers[i][0], k), 2)
                v = torch.cat((prefix.layers[i][1], v), 2)
            x = layer.attend(x, q, k, v, allow)
        x = lower.norm(x)
        blocks = {name: x[:, lo:hi] for name, (lo, hi) in spans.items()}
        pick = blocks["select"]
        blocks["select"] = (
            F.pad(pick, (0, 0, 0, required.shape[1] - pick.shape[1])) * required[..., None]
        )
        with patch.object(lower, "encode", return_value=(blocks["global"][:, 0], blocks)):
            reference = lower(obs)[0]
    else:
        reference = student(teacher.combat_decision(obs), prefix, action_queries_only=True)
    mask = layout.legal
    torch.testing.assert_close(actual[mask], reference[mask].float(), atol=0.12, rtol=0.035)
    if not torch.equal(actual.isfinite(), mask):
        raise ValueError("GPU action mask differs from the recorded public actions")
    return float((actual[mask] - reference[mask]).abs().max())


@torch.no_grad()
def measure(source, checkpoint, path, repeats, size):
    from sts2.decision.token_distillation import TokenPlayoutStudent
    from sts2.decision.upper_tokens import TokenMemory
    from sts2.policy import restore_policy
    from sts2.session import Session

    with gzip.open(path, "rb") as file:
        data = torch.load(file, map_location="cpu", weights_only=False)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ck["rank"] != data["rank"] or state_digest(ck["agent"]) != data["weights"]:
        raise ValueError("weights do not match the frozen branch panel")
    s = Session(None)
    agent = TokenAgent(s.env.observation_space).cuda().eval()
    s.close()
    agent.load_state_dict(ck["agent"])
    core, _ = restore_policy(source, data["rank"], "cuda", optimizer=False)
    core.eval()
    n = len(data["owners"]) if size is None else size
    if not 1 <= n <= len(data["owners"]):
        raise ValueError("requested size is outside the real recorded panel")
    obs = {k: v[:n].cuda() for k, v in data["obs"].items()}
    owners = data["owners"][:n].cuda()
    memory = TokenMemory(
        [(k.cuda(), v.cuda()) for k, v in data["memory"]["layers"]],
        data["memory"]["present"].cuda(),
    )
    ids, first, inverse = np.unique(owners.cpu().numpy(), return_index=True, return_inverse=True)
    representative = torch.as_tensor(first, device="cuda")
    base = {k: v[representative] for k, v in obs.items()}
    obs["_combat_context"] = core.combat.context_projection(core.run_context(base))[
        torch.as_tensor(inverse, device="cuda")
    ]
    result = dict(
        rows=n,
        source_frames=data["frames"],
        root_owners=len(ids),
        teacher_round=ck["round"],
        rank=ck["rank"],
        device=torch.cuda.get_device_name(),
        repeats=repeats,
        projected_prefix_slots=memory.present.shape[1],
        mean_valid_prefix=float(memory.present[owners].float().sum(1).mean()),
        input_digest=state_digest(dict({k:v[:n] for k,v in data["obs"].items()}, owners=data["owners"][:n])),
        optimizer_updates=0,
        measured_transitions=0,
        measured_game_actions=0,
        measured_leaves=0,
        shapes={},
        timings={},
        dense_max_logit_error={},
        versions=dict(torch=str(torch.__version__)),
    )
    selected = torch.linspace(0, n - 1, min(n, 64), device="cuda").long()
    subset = {k: v[selected] for k, v in obs.items()}
    trained = agent.student.state_dict()
    for ff in ((128, 512) if ck["rank"] == 0 else (512, 128)):
        student = TokenPlayoutStudent(ffn_multiplier=ff // 64).cuda().eval()
        for k, t in student.state_dict().items():
            full = trained[k]
            t.copy_(full[tuple(slice(0, i) for i in t.shape)])
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            arms = {
                name: Layout(obs, owners, agent.teacher, student, core.combat, name == "compact")
                for name in ("compact", "expanded")
            }
            result["shapes"] = {
                name: dict(
                    tokens=len(v.x),
                    queries=v.query_count,
                    mean_tokens=len(v.x) / n,
                    mean_queries=v.query_count / n,
                    legal=int(v.legal.sum()),
                )
                for name, v in arms.items()
            }
            for pref in (
                (0, memory.present.shape[1]) if ck["rank"] == 0 else (memory.present.shape[1], 0)
            ):
                # For zero prefix the kernel only reads dynamic rows; a nonzero prefix uses the exact same owner K/V.
                call = {}
                for name, arm in arms.items():
                    result["dense_max_logit_error"][f"{name}_ff{ff}_prefix{int(bool(pref))}"] = (
                        validate_layout(
                            subset,
                            owners[selected],
                            memory,
                            agent.teacher,
                            student,
                            core.combat,
                            pref,
                            arm.compact,
                        )
                    )
                    h = arm.trunk(memory, pref)
                    out = arm.logits(h)
                    if not torch.equal(out.isfinite(), arm.legal):
                        raise ValueError("structural timing dropped legal logits")
                    call[name + "_trunk"] = lambda arm=arm: arm.trunk(memory, pref)
                    call[name + "_head"] = lambda arm=arm, h=h: arm.logits(h)
                    call[name + "_trunk_head"] = lambda arm=arm: arm.logits(arm.trunk(memory, pref))
                    if not arm.compact:
                        call[name + "_projection_trunk_head"] = lambda arm=arm: arm.logits(
                            arm.trunk(memory, pref, project=True)
                        )
                result["timings"][f"ff{ff}_prefix{int(bool(pref))}"] = timed_graphs(call, repeats)
            del arms, call, arm, h, out
            torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--capture", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--rows", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.capture is not None:
        capture(args.source, args.teacher, args.panel, args.capture)
    else:
        if args.output is None:
            parser.error("supply --output to save timing measurements")
        result = measure(args.source, args.teacher, args.panel, args.repeats, args.rows)
        args.output.write_text(json.dumps(result, allow_nan=False))
        print(json.dumps(dict(rows=result["rows"], shapes=result["shapes"])), flush=True)
