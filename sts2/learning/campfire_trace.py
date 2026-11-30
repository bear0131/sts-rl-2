"""Measure actual full-HP smith PPO samples and their one-step effect on the cold policy."""

from copy import deepcopy

import numpy as np
import torch

from sts2.game import action_space as A, game_actions, vocab
from sts2.game.encode import FLOOR_SCALE

REST_SCREEN = vocab.PHASE_VOCAB_INDEX["rest"]
REST = A._CAMP + game_actions.CAMPFIRE_OPTIONS["rest"]
SMITH = A._CAMP + game_actions.CAMPFIRE_OPTIONS["smith"]


def cold_logp(teacher, obs):
    # Use the same row grouping for each member of a before/after comparison.
    with torch.no_grad():
        logits, _ = teacher(obs)
        return logits.double().log_softmax(1)[:, SMITH].cpu().numpy()


def shadow_step(teacher, adam, muon, omit, max_norm):
    """Advance a replica from the real optimizer state and globally averaged, unclipped gradient."""
    replica, ad, mu = deepcopy((teacher, adam, muon))
    for source, target, one in zip(teacher.parameters(), replica.parameters(), omit, strict=True):
        if source.grad is not None:
            target.grad = source.grad.detach().clone() if one is None else source.grad.detach() - one
    torch.nn.utils.clip_grad_norm_(replica.parameters(), max_norm, error_if_nonfinite=True)
    ad.step()
    if mu is not None:
        mu.step()
    return replica


class FullHpSmithTrace:
    def __init__(self, teacher, obs, buf, phase, normalized, report):
        legal = buf.obs["combat_legal"].reshape(len(phase), -1)
        full = buf.obs["run_hp"][..., 2].ravel() == 1.
        self.rows = np.flatnonzero((phase == REST_SCREEN) & full & legal[:, REST] & legal[:, SMITH])
        self.obs = {k: v[self.rows] for k,v in obs.items()}
        self.before = self.score(teacher)
        self.events = {}
        self.positions = {}
        self.pending = {}
        self.report = report
        for pos, row in enumerate(self.rows):
            t, slot = np.unravel_index(row, buf.actions.shape)
            if buf.actions[t, slot] != SMITH:
                continue
            self.positions[int(row)] = pos
            self.events[int(row)] = dict(
                step=int(t)+1, slot=int(slot), hot=bool(buf.upper_hot[t, slot]),
                floor=int(round(float(buf.obs["floor"][t,slot,0]) * FLOOR_SCALE)),
                legal_count=int(legal[row].sum()), value=float(buf.values[t,slot]), target=float(buf.returns[t,slot]),
                raw_advantage=float(buf.advantages[t,slot]), advantage=float(normalized[row]),
                behavior_logp=float(buf.logp[t,slot]), cold_logp_before=float(self.before[pos]), updates=[])

    def score(self, teacher):
        if not len(self.rows):
            return np.empty(0)
        return np.concatenate([cold_logp(teacher, {k:v[i:i+64] for k,v in self.obs.items()})
                               for i in range(0,len(self.rows),64)])

    def observe(self, teacher, rows, surrogate, ratio, advantage, lp, batch, clip):
        # Rows and surrogate come from the actual microbatch, before its backward pass.
        for j, row in enumerate(rows):
            if row not in self.events:
                continue
            gradients = torch.autograd.grad(surrogate[j] / batch, tuple(teacher.parameters()),
                                            retain_graph=True, allow_unused=True)
            r, a, prob = float(ratio[j].detach()), float(advantage[j]), float(lp[j, SMITH].detach().exp())
            clipped = (a > 0 and r > 1+clip) or (a < 0 and r < 1-clip)
            self.pending[int(row)] = (gradients, dict(ratio=r, probability=prob, clipped=clipped))

    def before_step(self, teacher, adam, muon, max_norm, number):
        if not self.pending:
            return
        for row, (_, update) in self.pending.items():
            pos = self.positions[row]
            update.update(optimizer_step=number, cold_before=float(cold_logp(teacher, {k:v[pos:pos+1] for k,v in self.obs.items()})[0]))
        try:
            self.compare_updates(teacher, adam, muon, max_norm)
        except torch.OutOfMemoryError:
            for _, update in self.pending.values():
                update["replica_oom"] = True

    def compare_updates(self, teacher, adam, muon, max_norm):
        control = shadow_step(teacher, adam, muon, (None for _ in teacher.parameters()), max_norm)
        for row, (_, update) in self.pending.items():
            pos = self.positions[row]
            one = {k:v[pos:pos+1] for k,v in self.obs.items()}
            update["control"] = float(cold_logp(control, one)[0])
        del control
        for row, (gradients, update) in self.pending.items():
            replica = shadow_step(teacher, adam, muon, gradients, max_norm)
            pos = self.positions[row]
            update["without_sample_policy"] = float(cold_logp(replica, {k:v[pos:pos+1] for k,v in self.obs.items()})[0])
            del replica

    def after_step(self, teacher):
        for row, (_, update) in self.pending.items():
            pos = self.positions[row]
            update["cold_after"] = float(cold_logp(teacher, {k:v[pos:pos+1] for k,v in self.obs.items()})[0])
            self.events[row]["updates"].append(update)
        self.pending.clear()

    def finish(self, teacher):
        after = self.score(teacher)
        for row, event in self.events.items():
            event["cold_logp_after"] = float(after[self.positions[row]])
        delta = after - self.before
        self.report.update(rows=len(after), before_sum=float(np.exp(self.before).sum()), after_sum=float(np.exp(after).sum()),
                           log_change_sum=float(delta.sum()), increased=int((delta>0).sum()), events=list(self.events.values()))
