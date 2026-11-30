"""On-policy updates of the shared actor and critic, plus a detached playout student."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from sts2.decision.token_distillation import EntityPlayoutStudent, TokenPlayoutStudent, WholeGameTokenPolicy
from sts2.decision.upper_tokens import EXIT
from sts2.search.precision import full_precision
from .upper_exploration import conditional_logp

POOLED_PILE_LAYOUT = "weighted-card-mean-per-zone-v1"


@dataclass(frozen=True)
class TokenConfig:
    seed: int = 221122
    slots: int = 128
    horizon: int = 768
    batch: int = 49152
    microbatch: int = 192
    epochs: int = 2
    lr: float = 2.5e-5
    clip: float = 0.2
    entropy: float = 0.016
    value_weight: float = 0.5
    max_grad_norm: float = 1.0
    anchor_round: int = 65
    normal_budget: int = 256
    boss_budget: int = 1024
    room_lambda: float = 1.0
    adam_eps: float = 1e-5
    initial_lr: float | None = None
    initial_lr_end_round: int = 64
    combat_return: str = "anchor"
    value_clip: float | None = None
    outer_lambda: float | None = None
    upper_smooth_hot: bool = False

    def __post_init__(self):
        if self.microbatch < 1:
            raise ValueError("microbatch must be positive")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if not np.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not 0 <= self.room_lambda <= 1:
            raise ValueError("room_lambda must be between zero and one")
        if self.outer_lambda is not None and (self.combat_return != "dual-gae" or not 0 <= self.outer_lambda <= 1):
            raise ValueError("outer_lambda requires dual-gae and a value between zero and one")
        if not np.isfinite(self.adam_eps) or self.adam_eps <= 0:
            raise ValueError("adam_eps must be finite and positive")
        if self.initial_lr is not None and (not np.isfinite(self.initial_lr) or self.initial_lr <= 0):
            raise ValueError("initial_lr must be finite and positive")
        if self.initial_lr_end_round < 1:
            raise ValueError("initial_lr_end_round must be positive")
        if self.combat_return not in ("anchor", "room-gae", "dual-gae"):
            raise ValueError("combat_return must be anchor, room-gae or dual-gae")
        if not np.isfinite(self.entropy) or self.entropy < 0:
            raise ValueError("entropy must be finite and nonnegative")
        if self.value_clip is not None and (not np.isfinite(self.value_clip) or self.value_clip <= 0):
            raise ValueError("value_clip must be finite and positive")
        if not 1 <= self.normal_budget <= self.boss_budget <= 100_000:
            raise ValueError("search budgets require 1 <= normal_budget <= boss_budget <= 100000")

    def uses_exit_return(self, number):
        return self.combat_return == "anchor" and number >= self.anchor_round

    def learning_rate(self, number):
        last = self.initial_lr_end_round
        if self.initial_lr is None or number >= last:
            return self.lr
        hold = max(1, last // 2)
        if number <= hold:
            return self.initial_lr
        return self.lr + (self.initial_lr - self.lr) * (last - number) / (last - hold)


class TokenAgent(nn.Module):
    def __init__(self, space, *, pool_student_piles=False, entity_student_depth=None, split_targets=False,
                 policy_hidden=None, shared_hand_slot=False, value_token=False):
        super().__init__()
        self.teacher = WholeGameTokenPolicy(space, split_targets=split_targets, policy_hidden=policy_hidden,
                                            shared_hand_slot=shared_hand_slot, value_token=value_token)
        if split_targets and entity_student_depth is None:
            raise ValueError("the split-target search uses the entity student")
        if pool_student_piles and entity_student_depth is not None:
            raise ValueError("choose one student layout")
        self.student = (EntityPlayoutStudent(space, entity_student_depth, split_targets=split_targets) if entity_student_depth is not None
                        else TokenPlayoutStudent(ffn_multiplier=8, pool_piles=pool_student_piles))
        # The unnormalised sum over many state tokens can otherwise start far outside reward units.
        nn.init.zeros_(self.teacher.value_head[-1].weight)
        nn.init.zeros_(self.teacher.value_head[-1].bias)
        readout = self.teacher.policy_head if policy_hidden is None else self.teacher.policy_head[-1]
        nn.init.normal_(readout.weight, std=0.01)
        nn.init.zeros_(readout.bias)

    @classmethod
    def from_checkpoint(cls, space, checkpoint, *, pool_student_piles=None):
        layout = checkpoint["signature"].get("student_pile_layout")
        if layout not in (None, POOLED_PILE_LAYOUT):
            raise ValueError(f"unsupported token student pile layout {layout!r}")
        if pool_student_piles is None:
            pool_student_piles = layout == POOLED_PILE_LAYOUT
        agent = cls(space, pool_student_piles=pool_student_piles,
                    split_targets=checkpoint["signature"].get("split_targets", False),
                    policy_hidden=checkpoint["signature"].get("policy_hidden"),
                    shared_hand_slot=checkpoint["signature"].get("shared_hand_slot", False),
                    value_token=checkpoint["signature"].get("value_token", False),
                    entity_student_depth=checkpoint["signature"].get("entity_student_depth"))
        agent.load_state_dict(checkpoint["agent"])
        return agent


def screens(obs):
    return np.where(obs["combat_exit_anchor"].any(-1), -1, obs["phase"][..., 0])


def device_obs(obs, device):
    return {k: torch.as_tensor(v, device=device) for k, v in obs.items()}


def value_errors(prediction, target, old_value, clip):
    squared = (prediction - target).square()
    if clip is None:
        zero = squared.new_zeros(())
        return squared, squared, zero, zero
    delta = prediction - old_value
    outside = delta.abs() > clip
    limited = torch.where(outside, old_value + delta.clamp(-clip, clip), prediction)
    limited_error = (limited - target).square()
    return squared, torch.maximum(squared, limited_error), (limited_error > squared).sum(), outside.sum()


def normalize_advantages(values, phase, *, separate=False, exchange=None):
    raw = np.asarray(values, dtype=np.float64).ravel()
    phase = np.asarray(phase).ravel()
    groups = ((phase == EXIT, (phase >= 0) & (phase != EXIT)) if separate
              else (np.ones(len(raw), dtype=bool),))
    moments = {}
    for i, mask in enumerate(groups):
        part = raw[mask]
        moments.update({f"n{i}": len(part), f"sum{i}": part.sum(), f"sq{i}": np.square(part).sum()})
    if exchange:
        moments = exchange.scalars(moments)
    out = np.zeros(len(raw), dtype=np.float32)
    for i, mask in enumerate(groups):
        n = moments[f"n{i}"]
        if n:
            mean = moments[f"sum{i}"] / n
            std = max(0., moments[f"sq{i}"] / n - mean**2) ** .5
            out[mask] = (raw[mask] - mean) / max(std, 1e-8)
    return out


def evaluate_screen(teacher, obs, screen, *, capture=False, distill_pooled=False):
    if screen == EXIT:
        if capture:
            root = teacher._combat(obs, capture=True, distill_pooled=distill_pooled)
            return root.logits, root.value, root
        scores, value = teacher._combat(obs)
    elif screen == -1:
        legal = obs["combat_legal"].bool()
        if (legal.sum(1) != 1).any():
            raise ValueError("anchor must have exactly one real action")
        value = teacher.value(obs, EXIT)
        scores = torch.zeros_like(legal, dtype=value.dtype).masked_fill(
            ~legal, -torch.inf
        )
    else:
        scores, value = super(WholeGameTokenPolicy, teacher).forward(obs, int(screen))
    return scores, value, None


def transformer_matrices(blocks):
    """The four matrix weights per attention block, in optimizer checkpoint order."""
    return [projection.weight for block in blocks
            for projection in (block.qkv, block.mix, block.ff1, block.ff2)]


def token_optimizers(agent, cfg, muon_lr=None):
    return block_optimizers(agent.parameters(), agent.teacher.layers if muon_lr is not None else (),
                            cfg, muon_lr)


def block_optimizers(parameters, blocks, cfg, muon_lr=None):
    """Assign only attention/FFN matrices of the selected blocks to FP32 Muon."""
    matrices = []
    muon = None
    if muon_lr is not None:
        from .muon import Float32Muon

        if not np.isfinite(muon_lr) or muon_lr <= 0:
            raise ValueError("Muon learning rate must be finite and positive")
        matrices = transformer_matrices(blocks)
        muon = Float32Muon(matrices, lr=muon_lr, weight_decay=0., momentum=.95, nesterov=True,
                           ns_steps=5, adjust_lr_fn="match_rms_adamw")
    matrix_ids = {id(p) for p in matrices}
    adam = torch.optim.Adam([p for p in parameters if id(p) not in matrix_ids],
                            lr=cfg.lr, betas=(.9, .999), eps=cfg.adam_eps)
    return adam, muon


def switch_student_matrices(adam, muon, matrices, lr, *, inherit_moments=True):
    """Transfer only the specified matrix weights and their gradient EMAs to FP32 Muon."""
    if muon is None or not np.isfinite(lr) or lr <= 0:
        raise ValueError(
            "expected a checkpoint with a Muon group and a positive student LR"
        )
    matrix_ids = {id(p) for p in matrices}
    selected_ids = [
        id(p)
        for group in adam.param_groups
        for p in group["params"]
        if id(p) in matrix_ids
    ]
    if (
        not matrices
        or len(matrix_ids) != len(matrices)
        or len(selected_ids) != len(matrices)
        or set(selected_ids) != matrix_ids
    ):
        raise ValueError("each selected student matrix must belong to Adam")
    for p in matrices:
        avg = adam.state.get(p, {}).get("exp_avg")
        if (
            p.ndim != 2
            or p.dtype != torch.float32
            or (inherit_moments and (avg is None or avg.shape != p.shape
                                     or avg.dtype != p.dtype or avg.device != p.device))
        ):
            raise ValueError(
                "expected an FP32 student matrix and its saved Adam first moment"
            )
    muon.add_param_group(dict(muon.param_groups[0], params=list(matrices), lr=lr))
    for group in adam.param_groups:
        group["params"] = [p for p in group["params"] if id(p) not in matrix_ids]
    for p in matrices:
        old = adam.state.pop(p, {})
        if inherit_moments:
            muon.state[p]["momentum_buffer"] = old["exp_avg"].detach().clone()


def update_tokens(agent, adam, buf, cfg, exchange, rng, *, loss_gradients=None, muon=None, student_update=None,
                  campfire_trace=None):
    with full_precision(next(agent.parameters()).device):
        return _update_tokens(agent, adam, buf, cfg, exchange, rng, loss_gradients, muon, student_update, campfire_trace)


def _backward_with_retry(agent, accumulate, group, microbatch, observe):
    """Replay just this rank's unsynchronized group if activations exhaust memory."""
    from .loss_gradients import LossGradients

    retries = 0
    while True:
        agent.zero_grad(set_to_none=True)
        audit = LossGradients(agent.teacher) if observe else None
        try:
            totals = accumulate(group, microbatch, audit)
        except torch.OutOfMemoryError:
            if microbatch == 1:
                raise
        else:
            return totals, audit, microbatch, retries
        # Leave the except block before releasing storage held by its traceback.
        del audit
        agent.zero_grad(set_to_none=True)
        if next(agent.parameters()).is_cuda:
            torch.cuda.empty_cache()
        microbatch = max(1, microbatch // 2)
        retries += 1


def student_batch_slices(counts, rank, batch):
    """Interleave ranks by fractional progress, partitioning every root exactly once."""
    progress = [(np.arange(n) + .5) / max(n, 1) for n in counts]
    owners = np.repeat(np.arange(len(counts)), counts)
    owners = owners[np.argsort(np.concatenate(progress), kind="stable")]
    local_positions = np.flatnonzero(owners == rank)
    for left in range(0, len(owners), batch):
        right = min(left + batch, len(owners))
        start, end = np.searchsorted(local_positions, [left, right])
        yield slice(start, end), right - left


def _student_passes(agent, adam, muon, obs, labels, eligible, cfg, exchange, rng, schedule):
    import time

    student, teacher = agent.student, agent.teacher
    rank, world = (exchange.rank, exchange.world_size) if exchange else (0, 1)
    if exchange:
        sizes = exchange.gather(str(len(eligible)).encode())
        counts = [int(sizes[i]) for i in range(world)]
    else:
        counts = [len(eligible)]
    batches = list(student_batch_slices(counts, rank, schedule["batch"]))
    # Preserve the old loss weight per rollout action when batching only eligible roots.
    density = sum(counts) / (len(labels) * world)
    shuffle = np.random.Generator(rng.bit_generator.jumped())
    metrics = Counter()
    sync = 0.
    microbatch = cfg.microbatch
    teacher_was_training = teacher.training
    teacher.eval()
    agent.zero_grad(set_to_none=True)
    try:
        for epoch in range(1, schedule["epochs"] + 1):
            order = shuffle.permutation(eligible)
            for cut, actual_batch in batches:
                def accumulate(group, size, audit):
                    totals = labels.new_zeros(2)
                    for start in range(0, len(group), size):
                        ids = torch.as_tensor(group[start:start+size], device=labels.device)
                        part = {k: v.index_select(0, ids) for k, v in obs.items()}
                        target = labels.index_select(0, ids)
                        if isinstance(student, EntityPlayoutStudent):
                            prefix = teacher.prepare_prefix(part, EXIT)
                            logits = student(part, student._project(prefix))
                            kl, matched = student.policy_divergence(logits, part["combat_legal"].bool(), target)
                        else:
                            with torch.no_grad():
                                root = teacher._combat(part, capture=True, distill_pooled=student.pool_piles)
                            kl, matched = student.distillation_rows(root, target)
                        loss = kl.sum()
                        (loss * (world * density / actual_batch)).backward()
                        totals += torch.stack((loss.detach(), matched.sum()))
                    return totals.tolist()

                totals, _, microbatch, retries = _backward_with_retry(student, accumulate, order[cut], microbatch, False)
                if exchange:
                    t = time.monotonic()
                    exchange.gradients(student)
                    sync += time.monotonic() - t
                nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
                adam.step()
                if muon is not None:
                    muon.step()
                metrics[f"student_pass{epoch}_kl_sum"] += totals[0]
                metrics[f"student_pass{epoch}_matches"] += totals[1]
                metrics[f"student_pass{epoch}_rows"] += len(order[cut])
                metrics["student_optimizer_steps"] += 1
                metrics["student_oom_retries"] += retries
    finally:
        teacher.train(teacher_was_training)
        agent.zero_grad(set_to_none=True)
    metrics["distill_sum"] = metrics["student_pass1_kl_sum"]
    metrics["student_matches"] = metrics["student_pass1_matches"]
    return metrics, sync


def _update_tokens(agent, adam, buf, cfg, exchange, rng, loss_gradients, muon, student_update, campfire_trace=None):
    if not getattr(buf, "on_policy", True):
        raise ValueError("fixed-action replay cannot be used for a PPO update")
    device = next(agent.parameters()).device
    world = exchange.world_size if exchange else 1
    local_group = cfg.batch // world
    phase = screens(buf.obs).ravel()
    rows = len(phase)
    if cfg.batch % world or rows % local_group:
        raise ValueError("global batch must partition the distributed rollout")
    obs = device_obs(
        {k: x.reshape(rows, *x.shape[2:]) for k, x in buf.obs.items()}, device
    )
    old_lp, old_logits, returns, actions = (
        torch.as_tensor(x.reshape(rows, *x.shape[2:]), device=device)
        for x in (buf.logp, buf.behavior, buf.returns, buf.actions)
    )
    advantages = torch.as_tensor(normalize_advantages(buf.advantages, phase,
                                 separate=cfg.combat_return == "dual-gae", exchange=exchange), device=device)
    old_values = (torch.as_tensor(buf.values.reshape(rows), device=device).float()
                  if cfg.value_clip is not None else None)
    hot = (torch.as_tensor(buf.upper_hot.reshape(rows), device=device)
           if cfg.upper_smooth_hot else None)
    trace = None
    if campfire_trace is not None:
        from .campfire_trace import FullHpSmithTrace, REST_SCREEN
        trace = FullHpSmithTrace(agent.teacher, obs, buf, phase, advantages, campfire_trace)
    count = Counter()
    steps = 0
    sync_seconds = 0.0
    import time
    if student_update:
        eligible = np.flatnonzero((phase == EXIT) & (buf.obs["combat_legal"].reshape(rows, -1).sum(1) > 1))
        count, sync_seconds = _student_passes(agent, adam, muon, obs, old_logits, eligible, cfg,
                                              exchange, rng, student_update)

    def accumulate(group, microbatch, audit):
        totals = count.copy()
        if trace is not None:
            trace.pending.clear()  # OOM retries replay this entire optimizer group.
        for screen in np.unique(phase[group]):
            selected = group[phase[group] == screen]
            for start in range(0, len(selected), microbatch):
                ids = torch.as_tensor(
                    selected[start : start + microbatch], device=device
                )
                part = {k: x.index_select(0, ids) for k, x in obs.items()}
                logits, value, root = evaluate_screen(
                    agent.teacher, part, screen, capture=screen == EXIT and not student_update,
                    distill_pooled=agent.student.pool_piles
                )
                distill = torch.zeros((), device=device)
                if root is not None:
                    kl_rows, matched = agent.student.distillation_rows(
                        root, old_logits[ids]
                    )
                    distill = kl_rows.sum()
                legal = part["combat_legal"].bool()
                lp = (conditional_logp(logits, hot[ids]) if hot is not None and screen not in (EXIT, -1)
                      else logits.float().log_softmax(1))
                taken_lp = lp.gather(1, actions[ids, None]).flatten()
                delta = taken_lp - old_lp[ids]
                ratio = delta.exp()
                a = advantages[ids]
                surrogate = torch.minimum(
                    a * ratio, a * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
                )
                policy = -surrogate.sum()
                if trace is not None and trace.events and screen == REST_SCREEN:
                    trace.observe(agent.teacher, selected[start:start+microbatch], -surrogate, ratio, a,
                                  lp, cfg.batch, cfg.clip)
                mse_rows, value_rows, value_clip_active, value_clip_outside = value_errors(
                    value.reshape(-1).float(), returns[ids],
                    old_values[ids] if old_values is not None else None, cfg.value_clip)
                value_loss = value_rows.sum()
                entropy = -(lp.exp() * lp.masked_fill(~legal, 0.0)).sum()
                loss = (
                    policy
                    + cfg.value_weight * value_loss
                    - cfg.entropy * entropy
                    + distill
                ) / local_group
                if audit is not None:
                    audit.accumulate(policy / local_group, cfg.value_weight * value_loss / local_group)
                loss.backward()
                scope = (
                    "lower"
                    if screen == EXIT
                    else ("anchor" if screen == -1 else "upper")
                )
                ent_rows = (legal.sum(1) > 1).sum()
                values = torch.stack(
                    (
                        policy.detach(),
                        mse_rows.detach().sum(),
                        value_loss.detach(),
                        value_clip_active,
                        value_clip_outside,
                        entropy.detach(),
                        ((ratio - 1) - delta).detach().sum(),
                        ((ratio - 1).abs() > cfg.clip).sum(),
                        ent_rows,
                        distill.detach(),
                        matched.sum() if root is not None else ent_rows * 0,
                    )
                ).tolist()
                for key, val in zip(
                    (
                        "policy_sum",
                        "mse_sum",
                        "value_loss_sum",
                        "value_clip_active",
                        "value_clip_outside",
                        "entropy_" + scope,
                        "kl_sum",
                        "clip_sum",
                        "choices_" + scope,
                        "distill_sum",
                        "student_matches",
                    ),
                    values,
                    strict=True,
                ):
                    totals[key] += val
                totals["optimizer_rows"] += len(ids)
        return totals

    microbatch = cfg.microbatch
    for _ in range(cfg.epochs):
        permutation = rng.permutation(rows)
        for offset in range(0, rows, local_group):
            group = permutation[offset : offset + local_group]
            observe = loss_gradients is not None and steps + 1 == cfg.epochs * (rows // local_group)
            count, audit, microbatch, retries = _backward_with_retry(agent, accumulate, group, microbatch, observe)
            count["optimizer_oom_retries"] += retries
            if exchange:
                before = time.monotonic()
                exchange.gradients(agent.teacher if student_update else agent)
                sync_seconds += time.monotonic() - before
            # Student gradients cannot alter the PPO gradient scale through joint clipping.
            if trace is not None:
                trace.before_step(agent.teacher, adam, muon, cfg.max_grad_norm, steps+1)
            for net in (agent.teacher, agent.student):
                norm = nn.utils.clip_grad_norm_(
                    net.parameters(), cfg.max_grad_norm, error_if_nonfinite=True
                )
                if audit is not None and net is agent.teacher:
                    teacher_norm = float(norm)
            adam.step()
            if muon is not None:
                muon.step()
            if trace is not None:
                trace.after_step(agent.teacher)
            if audit is not None:
                clip_factor = min(1.0, cfg.max_grad_norm / (teacher_norm + 1e-6))
                loss_gradients.update(batch=cfg.batch, optimizer_step_in_round=steps + 1,
                                      raw_teacher_l2=teacher_norm, clip_factor=clip_factor,
                                      value_weight=cfg.value_weight, entropy_weight=cfg.entropy,
                                      groups=audit.after_adam(adam, exchange, clip_factor))
                if muon is not None:
                    loss_gradients["attribution_scope"] = "Adam-managed teacher parameters"
            steps += 1
    count["optimizer_microbatch_min"] = microbatch
    if trace is not None:
        trace.finish(agent.teacher)
    return count, steps, sync_seconds
