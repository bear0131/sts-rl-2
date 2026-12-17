"""Stage 1 Frozen-Base Wave-WMT Real-Combat Training, Evaluation & Causal Intervention Prototype.

Freezes a trained V2 TeacherV2 (e.g., R1038 Ironclad A20+Heart champion) for:
  - Upper-game decisions (fixed across all compared search algorithms, per TODO.md)
  - Leak-free RoomPrefixBank Static-KV node encoding (MID_COMBAT + WIN_EXIT)
  - Wave-0 residual prior anchor (`commit_logits = prior_logits.detach() + delta_commit`)

Trains ONLY the lightweight Graph-Aware WorkingMemoryTransformer + WaveWMTHead (~1.8M params)
via exact full-suffix real-outcome PPO (lambda_think = 1.0, immune to lucky-world cherry-picking)
and stall-free dual compute price eta (E[sim_nodes] / E[real_combat_decisions] <= target_budget).

Supports:
  - Closed-loop Wave-WMT (learned STOP/THINK + learned Plackett-Luce Top-K frontier + FORK_WORLD)
  - Open-loop equal-budget control (`--open-loop`: uniform/prior query schedule + learned WMT readout)
  - Built-in pre-update log-prob replay verification
  - Exact 256-seed held-out vanilla A20 whole-game evaluation + Act 1..4 compute allocation telemetry
  - Causal evidence intervention test (flipping tree leaves verifies genuine evidence-driven COMMIT)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sts_v2_native as C
from .evaluate import _make_vec_env, load_v2_checkpoint_agent
from .rollout import RoomPrefixBank, _to_device_dict
from .wmt import (
    NODE_LOSS,
    NODE_MID_COMBAT,
    NODE_ROOT,
    NODE_WIN_EXIT,
    WMTConfig,
    WaveWMTHead,
    WorkingMemoryTransformer,
    compute_anchored_tree_backup,
    compute_kl_tree_backup,
    compute_wave_suffix_advantages,
    plackett_luce_logprob,
    plackett_luce_sample,
    update_budget_dual,
)


class WaveWMTController(nn.Module):
    """Wraps WorkingMemoryTransformer + WaveWMTHead with near-zero initial ΔQ residual."""

    def __init__(self, cfg: WMTConfig, s_adv_init: float = 4.0):
        super().__init__()
        self.cfg = cfg
        self.wmt = WorkingMemoryTransformer(cfg)
        self.head = WaveWMTHead(cfg)
        # Near-zero residual init on adv_head so Round 0 starts identically at frozen Teacher base policy
        # (and empty branches are strictly 0.0!)
        nn.init.normal_(self.head.adv_head.weight, std=0.01)
        nn.init.zeros_(self.head.adv_head.bias)
        # Initialize raw q_gain_scale so softplus(q_gain_scale) == s_adv_init
        raw_s = math.log(math.expm1(max(float(s_adv_init), 1e-3)))
        with torch.no_grad():
            self.head.q_gain_scale.fill_(raw_s)
        # Small near-zero init on edge_score_mlp final layer so prior log_prob guides wave 0 cleanly
        nn.init.normal_(self.head.edge_score_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.head.edge_score_mlp[-1].bias)
        with torch.no_grad():
            self.head.stop_head[-1].bias.copy_(torch.tensor([0.0, 0.3], dtype=torch.float32))


@dataclass
class WaveStepRecord:
    """Compact CPU/FP16 snapshot of one thinking/commit wave for exact node-once PPO replay."""
    n_nodes: int
    budget_ctx: np.ndarray          # [3] float32
    can_think: bool
    gate_forced: bool
    chose_think: bool
    v_old: float
    old_logp: float
    wave_cost: float
    # If STOP:
    chosen_root_act_slot: int = -1
    # If THINK: ragged edge list visible at this wave + chosen Plackett-Luce indices
    edge_node_idx: np.ndarray | None = None      # [M] int16
    edge_legal_idx: np.ndarray | None = None     # [M] int16
    edge_is_new_world: np.ndarray | None = None  # [M] int8
    edge_prior_lp: np.ndarray | None = None      # [M] float32 per-parent normalized log_prob
    chosen_edge_pos: np.ndarray | None = None    # [K] int32 (-1 padded)
    chosen_edge_valid: np.ndarray | None = None  # [K] bool


@dataclass
class RootSearchRecord:
    """Compact frozen-encoder record of one real multi-action combat root's full search tree."""
    step_t: int
    slot_id: int
    n_nodes: int
    n_root_legal: int
    # Unique nodes created for this root (encoded ONCE by frozen TeacherV2)
    node_h: torch.Tensor            # [N, 384] fp16 CPU
    in_edge_emb: torch.Tensor       # [N, 384] fp16 CPU
    node_type: np.ndarray           # [N] int8
    depth: np.ndarray               # [N] int8
    birth_wave: np.ndarray          # [N] int8
    meta_flt: np.ndarray            # [N, 4] float32
    parent_id: np.ndarray           # [N] int16
    root_act_id: np.ndarray         # [N] int16
    world_id: np.ndarray            # [N] int8
    in_prior_prob: np.ndarray       # [N] float32 frozen prior pi_0(a_in | parent)
    # Root legal action embeddings & frozen prior logits
    root_act_emb: torch.Tensor      # [A, 384] fp16 CPU
    root_prior_logits: np.ndarray   # [A] float32
    # Compact per-node action embeddings for nodes that had THINK queries
    node_act_embs: list[torch.Tensor | None]  # len N, each [n_legal_i, 384] fp16 CPU or None
    waves: list[WaveStepRecord] = field(default_factory=list)
    g_real: float = 0.0             # filled after outer real-game GAE!


@torch.no_grad()
def run_wave_wmt_batch(
    env: C.VecStsEnv,
    pool: C.CombatSearchPool,
    prefix_bank: RoomPrefixBank,
    agent: nn.Module,
    ctrl: WaveWMTController,
    slot_ids: np.ndarray,
    *,
    w_max: int,
    k_wave: int,
    eta: float,
    nonce_counter: list[int],
    device: torch.device,
    use_bf16: bool,
    deterministic: bool = False,
    open_loop: bool = False,
    w_min_arr: np.ndarray | None = None,
    record_traces: bool = False,
    step_t: int = 0,
    eval_stats: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[RootSearchRecord]]:
    """Run Wave-WMT search on a batch of active combat slots.

    Returns:
        chosen_action_ids: [B] int32 real combat action IDs to execute in `env`
        root_v_prior: [B] float32 frozen TeacherV2 root value (for stable outer GAE)
        records: list of RootSearchRecord (non-empty only when record_traces=True and n_legal >= 2)
    """
    B = len(slot_ids)
    n_max = pool.max_nodes
    D_enc = 384
    chosen_action_ids = np.zeros(B, dtype=np.int32)
    records: list[RootSearchRecord] = []

    # Generate independent fresh world-0 nonces (pure 64-bit unsigned LCG, zero numpy overflow warnings)
    base_n = nonce_counter[0]
    nonce_counter[0] += B + 1
    mask64 = (1 << 64) - 1
    w0_nonces = np.array(
        [((base_n + i) * 6364136223846793005 + 1442695040888963407) & mask64 for i in range(B)],
        dtype=np.uint64,
    )

    root_obs_np = pool.reset_roots(env, slot_ids, w0_nonces)
    root_n_legal = root_obs_np["n_legal"].astype(np.int32)
    root_legal_ids = root_obs_np["legal_action_id"].astype(np.int32)

    prefix_t = prefix_bank.gather_teacher(slot_ids)
    root_obs_t = _to_device_dict(root_obs_np, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        t_out = agent.teacher.forward_combat_prior(prefix_t, root_obs_t)
        # True zero-search V2 policy uses forward_combat_fusion with zero search_feats!
        sf_zero = torch.zeros(
            (B, t_out["action_hidden"].shape[1], C.SEARCH_FEAT_DIM),
            dtype=t_out["action_hidden"].dtype,
            device=device,
        )
        root_base_logits = agent.teacher.forward_combat_fusion(
            t_out["action_hidden"], t_out["prior_logits"], t_out["root_summary"], sf_zero, t_out["legal_mask"]
        )

    root_h_all = t_out["root_summary"].to(dtype=torch.bfloat16)     # [B, 384]
    root_act_all = t_out["action_hidden"].to(dtype=torch.bfloat16)  # [B, A_max, 384]
    root_prior_all = root_base_logits.float()                       # [B, A_max]
    root_v_all = t_out["value"].float()                             # [B]
    root_v_np = root_v_all.cpu().numpy()

    # Fast-path 1-legal-action roots (zero search!)
    multi_mask = root_n_legal >= 2
    for b in range(B):
        if not multi_mask[b]:
            chosen_action_ids[b] = int(root_legal_ids[b, 0]) if root_n_legal[b] > 0 else 0

    if not multi_mask.any():
        return chosen_action_ids, root_v_np, records

    multi_idx = np.nonzero(multi_mask)[0]
    Bm = len(multi_idx)
    A_max = root_act_all.shape[1]

    # Allocate working-memory buffers ONLY for multi-action roots [Bm, n_max, ...]
    node_h = torch.zeros((Bm, n_max, D_enc), dtype=torch.bfloat16, device=device)
    in_edge = torch.zeros((Bm, n_max, D_enc), dtype=torch.bfloat16, device=device)
    node_type = torch.zeros((Bm, n_max), dtype=torch.long, device=device)
    depth = torch.zeros((Bm, n_max), dtype=torch.long, device=device)
    birth_wave = torch.zeros((Bm, n_max), dtype=torch.long, device=device)
    meta_flt = torch.zeros((Bm, n_max, 4), dtype=torch.bfloat16, device=device)
    parent_id = torch.full((Bm, n_max), -1, dtype=torch.long, device=device)
    root_act_id = torch.full((Bm, n_max), -1, dtype=torch.long, device=device)
    world_id = torch.full((Bm, n_max), -1, dtype=torch.long, device=device)
    in_prior_prob = np.ones((Bm, n_max), dtype=np.float32)

    mi_t = torch.from_numpy(multi_idx).to(device=device, dtype=torch.long)
    node_h[:, 0] = root_h_all[mi_t]
    node_type[:, 0] = NODE_ROOT
    meta_flt[:, 0, 0] = root_v_all[mi_t].to(torch.bfloat16)

    root_act_m = root_act_all[mi_t]       # [Bm, A_max, 384]
    root_prior_m = root_prior_all[mi_t]   # [Bm, A_max]
    root_n_legal_m = root_n_legal[multi_idx]
    root_legal_ids_m = root_legal_ids[multi_idx]
    root_legal_mask_m = (
        torch.arange(A_max, device=device).unsqueeze(0)
        < torch.from_numpy(root_n_legal_m).to(device=device).unsqueeze(1)
    )
    slot_ids_m = slot_ids[multi_idx]

    # Per-root compact action embeddings & per-parent log_probs:
    # node_act_embs[m][ni] -> Tensor[n_leg, 384], node_act_lps[m][ni] -> np.ndarray[n_leg] float32
    root_lp_m = F.log_softmax(root_prior_m.masked_fill(~root_legal_mask_m, -1e9), dim=-1).cpu().numpy()
    node_act_embs: list[list[torch.Tensor | None]] = [
        [root_act_m[m, : int(root_n_legal_m[m])].clone()] for m in range(Bm)
    ]
    node_act_lps: list[list[np.ndarray | None]] = [
        [root_lp_m[m, : int(root_n_legal_m[m])].copy()] for m in range(Bm)
    ]
    root_v_m_np = root_v_all[mi_t].cpu().numpy()
    node_counts = np.ones(Bm, dtype=np.int32)
    world_max = np.zeros(Bm, dtype=np.int32)
    done_m = np.zeros(Bm, dtype=bool)
    waves_taken = np.zeros(Bm, dtype=np.int32)
    nodes_expanded = np.zeros(Bm, dtype=np.int32)
    committed_slot_m = np.full(Bm, -1, dtype=np.int32)

    wave_records_m: list[list[WaveStepRecord]] = [[] for _ in range(Bm)] if record_traces else []
    log_eta_val = math.log(max(eta, 1e-6))

    for w in range(w_max + 1):
        act_m = np.nonzero(~done_m)[0]
        if len(act_m) == 0:
            break
        Ba = len(act_m)
        act_t = torch.from_numpy(act_m).to(device=device, dtype=torch.long)
        n_cur = int(node_counts[act_m].max())

        # Build node_mask [Ba, n_cur]
        nc_t = torch.from_numpy(node_counts[act_m]).to(device=device)
        nmask = torch.arange(n_cur, device=device).unsqueeze(0) < nc_t.unsqueeze(1)

        # Fetch available unexpanded edges from C++ pool for active slots
        act_slots = slot_ids_m[act_m]
        avail = pool.get_available_edges(act_slots, allow_new_world=True)
        e_slot_pos = avail["slot_pos"]
        e_node_idx = avail["node_idx"]
        e_legal_idx = avail["legal_idx"]
        e_world_id = avail["world_id"]
        e_is_nw = avail["is_new_world"]

        # Count available edges per active slot
        edge_counts = np.bincount(e_slot_pos, minlength=Ba) if len(e_slot_pos) > 0 else np.zeros(Ba, dtype=np.int64)
        can_think_np = (w < w_max) & (edge_counts > 0) & (node_counts[act_m] < n_max)
        can_think_t = torch.from_numpy(can_think_np).to(device=device, dtype=torch.bool)

        bctx = torch.empty((Ba, 3), dtype=torch.float32, device=device)
        bctx[:, 0] = float(w) / max(float(w_max), 1.0)
        bctx[:, 1] = nc_t.float() / float(n_max)
        bctx[:, 2] = log_eta_val

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z = ctrl.wmt(
                node_h[act_t, :n_cur],
                in_edge[act_t, :n_cur],
                node_type[act_t, :n_cur],
                depth[act_t, :n_cur],
                birth_wave[act_t, :n_cur],
                meta_flt[act_t, :n_cur],
                parent_id[act_t, :n_cur],
                root_act_id[act_t, :n_cur],
                world_id[act_t, :n_cur],
                nmask,
            )
            gate_logits, val_scalar = ctrl.head.forward_stop_and_value(z, bctx.to(torch.bfloat16), can_think_t)
            delta_commit = ctrl.head.forward_commit_logits(
                z, nmask, root_act_id[act_t, :n_cur], root_act_m[act_t], root_legal_mask_m[act_t]
            )
        gate_logits_f = gate_logits.float()
        commit_logits_f = (root_prior_m[act_t] + delta_commit.float()).masked_fill(~root_legal_mask_m[act_t], -1e9)
        val_np = val_scalar.float().cpu().numpy()

        # Decide STOP vs THINK for each active slot
        gate_logp_all = F.log_softmax(gate_logits_f, dim=-1)
        gate_forced_np = np.zeros(Ba, dtype=bool)
        if open_loop:
            # Open-loop control: fixed wave count = w_min_arr (or w_max if none), no adaptive stopping
            target_w = w_min_arr[multi_idx[act_m]] if w_min_arr is not None else np.full(Ba, w_max, dtype=np.int32)
            chose_think_np = can_think_np & (w < target_w)
            gate_forced_np[:] = True
        else:
            if deterministic:
                chose_think_t = (gate_logits_f[:, 1] > gate_logits_f[:, 0]) & can_think_t
            else:
                gate_probs = F.softmax(gate_logits_f, dim=-1)
                chose_think_t = (torch.rand(Ba, device=device) < gate_probs[:, 1]) & can_think_t
            chose_think_np = chose_think_t.cpu().numpy()
            # Apply uniform warmup minimum wave floor (global across all multi-action combat roots)
            if w_min_arr is not None and not deterministic:
                wmin_a = w_min_arr[multi_idx[act_m]]
                force_t = can_think_np & (w < wmin_a)
                chose_think_np = np.where(force_t, True, chose_think_np)
                gate_forced_np = force_t

        # 1. Handle STOP slots
        stop_local = np.nonzero(~chose_think_np)[0]
        if len(stop_local) > 0:
            sl_t = torch.from_numpy(stop_local).to(device=device, dtype=torch.long)
            cl_stop = commit_logits_f[sl_t]
            c_logp_all = F.log_softmax(cl_stop, dim=-1)
            if deterministic:
                act_choice = cl_stop.argmax(dim=-1)
            else:
                act_choice = torch.distributions.Categorical(logits=cl_stop).sample()
            lp_c = c_logp_all[torch.arange(len(stop_local), device=device), act_choice]
            lp_g_stop = torch.where(
                can_think_t[sl_t] & (~torch.from_numpy(gate_forced_np[stop_local]).to(device=device)),
                gate_logp_all[sl_t, 0],
                torch.zeros_like(lp_c),
            )
            joint_lp_stop = (lp_g_stop + lp_c).cpu().numpy()
            act_choice_np = act_choice.cpu().numpy()

            for k_i, loc_i in enumerate(stop_local):
                m_i = int(act_m[loc_i])
                a_slot = int(act_choice_np[k_i])
                committed_slot_m[m_i] = a_slot
                chosen_action_ids[multi_idx[m_i]] = int(root_legal_ids_m[m_i, a_slot])
                done_m[m_i] = True
                waves_taken[m_i] = w
                if record_traces:
                    wave_records_m[m_i].append(
                        WaveStepRecord(
                            n_nodes=int(node_counts[m_i]),
                            budget_ctx=bctx[loc_i].cpu().numpy(),
                            can_think=bool(can_think_np[loc_i]),
                            gate_forced=bool(gate_forced_np[loc_i]),
                            chose_think=False,
                            v_old=float(val_np[loc_i]),
                            old_logp=float(joint_lp_stop[k_i]),
                            wave_cost=0.0,
                            chosen_root_act_slot=a_slot,
                        )
                    )

        # 2. Handle THINK slots (Plackett-Luce Top-K frontier expansion)
        think_local = np.nonzero(chose_think_np)[0]
        if len(think_local) == 0:
            break

        Bt = len(think_local)
        # Map active slot_pos -> [0..Bt-1]
        loc_to_t = np.full(Ba, -1, dtype=np.int32)
        loc_to_t[think_local] = np.arange(Bt, dtype=np.int32)

        # Filter ragged edges to thinking slots
        keep_e = loc_to_t[e_slot_pos] >= 0
        ke_idx = np.nonzero(keep_e)[0]
        if len(ke_idx) == 0:
            break

        ke_tpos = loc_to_t[e_slot_pos[ke_idx]]   # [E_t] in 0..Bt-1
        ke_loc = e_slot_pos[ke_idx]              # [E_t] in 0..Ba-1
        ke_node = e_node_idx[ke_idx]             # [E_t]
        ke_leg = e_legal_idx[ke_idx]             # [E_t]
        ke_wid = e_world_id[ke_idx]              # [E_t]
        ke_nw = e_is_nw[ke_idx]                  # [E_t]

        # Build packed edge action embeddings [E_t, 384] and per-parent normalized prior log_probs [E_t]
        E_t = len(ke_idx)
        edge_embs_list = [node_act_embs[int(act_m[ke_loc[j]])][int(ke_node[j])][int(ke_leg[j])] for j in range(E_t)]
        edge_act_emb_t = torch.stack(edge_embs_list, dim=0)  # [E_t, 384]
        # Per-parent log_prob residual (comparable across nodes! -0.6 slight offset for opening new world)
        edge_prior_lp_np = np.array(
            [
                float(node_act_lps[int(act_m[ke_loc[j]])][int(ke_node[j])][int(ke_leg[j])])
                - (0.6 if int(ke_nw[j]) == 1 else 0.0)
                for j in range(E_t)
            ],
            dtype=np.float32,
        )
        edge_prior_lp_t = torch.from_numpy(edge_prior_lp_np).to(device=device)

        if open_loop:
            # Strict CRN open-loop schedule:
            # Wave 0 expands top-K root actions in world 0 (ke_nw == 0).
            # Wave >= 1 expands top-K root actions into ONE shared CRN new world per wave (ke_nw == 1).
            ol_valid_np = (ke_node == 0) & (ke_nw == (0 if w == 0 else 1))
            edge_logits_flat = torch.from_numpy(
                np.where(ol_valid_np, edge_prior_lp_np, -1e30).astype(np.float32)
            ).to(device=device)
            edge_valid_flat = torch.from_numpy(ol_valid_np).to(device=device, dtype=torch.bool)
        else:
            eb_t = torch.from_numpy(ke_loc).to(device=device, dtype=torch.long)
            en_t = torch.from_numpy(ke_node).to(device=device, dtype=torch.long)
            enw_t = torch.from_numpy(ke_nw).to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                delta_e = ctrl.head.forward_ragged_edge_logits(z, eb_t, en_t, edge_act_emb_t, enw_t).float()
            edge_logits_flat = edge_prior_lp_t + delta_e
            edge_valid_flat = torch.ones(E_t, dtype=torch.bool, device=device)

        # Scatter ragged edge scores into [Bt, M_max] for exact Plackett-Luce Top-K sampling
        # Note: avail edges are grouped sequentially by slot_pos!
        counts_t = np.bincount(ke_tpos, minlength=Bt)
        offsets_t = np.zeros(Bt + 1, dtype=np.int64)
        np.cumsum(counts_t, out=offsets_t[1:])
        M_max = int(counts_t.max())

        e_logits_pad = torch.full((Bt, M_max), -1e30, dtype=torch.float32, device=device)
        e_valid_pad = torch.zeros((Bt, M_max), dtype=torch.bool, device=device)
        # Compute local column index within each thinking slot
        col_idx = np.arange(E_t, dtype=np.int64) - offsets_t[ke_tpos]
        tpos_t = torch.from_numpy(ke_tpos).to(device=device, dtype=torch.long)
        col_t = torch.from_numpy(col_idx).to(device=device, dtype=torch.long)
        e_logits_pad[tpos_t, col_t] = edge_logits_flat
        e_valid_pad[tpos_t, col_t] = edge_valid_flat

        # Cap K per slot by remaining node room (n_max - node_counts)
        # In open_loop mode, always take deterministic Top-K root actions so World 0 & World 1
        # evaluate the EXACT same paired action set during both training and evaluation!
        if deterministic or open_loop:
            k_eff = min(k_wave, M_max)
            _, topk_idx = torch.topk(e_logits_pad, k=k_eff, dim=-1, sorted=True)
            pos = torch.arange(k_eff, device=device).unsqueeze(0)
            valid_cnt = e_valid_pad.sum(dim=-1, keepdim=True)
            chosen_valid = pos < valid_cnt
            chosen_pos = torch.where(chosen_valid, topk_idx, torch.full_like(topk_idx, -1))
            if k_eff < k_wave:
                chosen_pos = torch.cat([chosen_pos, torch.full((Bt, k_wave - k_eff), -1, dtype=torch.long, device=device)], dim=-1)
                chosen_valid = torch.cat([chosen_valid, torch.zeros((Bt, k_wave - k_eff), dtype=torch.bool, device=device)], dim=-1)
            lp_edges = plackett_luce_logprob(e_logits_pad, e_valid_pad, chosen_pos, chosen_valid)
        else:
            chosen_pos, chosen_valid, lp_edges = plackett_luce_sample(e_logits_pad, e_valid_pad, k_wave)

        # Also enforce room limit `node_counts + j < n_max` cleanly
        room_t = torch.from_numpy(n_max - node_counts[act_m[think_local]]).to(device=device).unsqueeze(1)
        pos_k = torch.arange(k_wave, device=device).unsqueeze(0)
        chosen_valid = chosen_valid & (pos_k < room_t)
        chosen_pos = torch.where(chosen_valid, chosen_pos, torch.full_like(chosen_pos, -1))
        if not open_loop:
            lp_edges = plackett_luce_logprob(e_logits_pad, e_valid_pad, chosen_pos, chosen_valid)

        tl_t = torch.from_numpy(think_local).to(device=device, dtype=torch.long)
        lp_g_think = torch.where(
            ~torch.from_numpy(gate_forced_np[think_local]).to(device=device),
            gate_logp_all[tl_t, 1],
            torch.zeros_like(lp_edges),
        )
        joint_lp_think = (lp_g_think + (torch.zeros_like(lp_edges) if open_loop else lp_edges)).cpu().numpy()

        chosen_pos_np = chosen_pos.cpu().numpy()
        chosen_valid_np = chosen_valid.cpu().numpy()

        # Build flat C++ expand_batch query arrays
        q_slots = []
        q_m_idx = []
        q_parents = []
        q_legals = []
        q_wids = []
        q_nws = []
        q_nonces = []
        q_in_embs = []
        q_in_probs = []
        per_t_qcount = np.zeros(Bt, dtype=np.int32)

        for ti in range(Bt):
            loc_i = int(think_local[ti])
            m_i = int(act_m[loc_i])
            sid = int(slot_ids_m[m_i])
            off = int(offsets_t[ti])
            cnt = 0
            # CRN contract: all open_new_world=1 queries for the same (slot, wave) share ONE world & nonce!
            wave_nw_nonce: int | None = None
            for j in range(k_wave):
                if not chosen_valid_np[ti, j]:
                    continue
                g_e = off + int(chosen_pos_np[ti, j])
                q_slots.append(sid)
                q_m_idx.append(m_i)
                p_ni = int(ke_node[g_e])
                l_li = int(ke_leg[g_e])
                q_parents.append(p_ni)
                q_legals.append(l_li)
                q_wids.append(int(ke_wid[g_e]))
                is_nw = int(ke_nw[g_e])
                q_nws.append(is_nw)
                if is_nw:
                    if wave_nw_nonce is None:
                        nc_val = nonce_counter[0]
                        nonce_counter[0] += 1
                        wave_nw_nonce = ((nc_val * 6364136223846793005 + 1442695040888963407) & mask64)
                    q_nonces.append(wave_nw_nonce)
                else:
                    q_nonces.append(0)
                q_in_embs.append(node_act_embs[m_i][p_ni][l_li])
                q_in_probs.append(math.exp(float(node_act_lps[m_i][p_ni][l_li])))
                cnt += 1
            per_t_qcount[ti] = cnt

        Q = len(q_slots)
        if Q == 0:
            break

        exp_res = pool.expand_batch(
            env,
            slot_ids=np.array(q_slots, dtype=np.int32),
            parent_nodes=np.array(q_parents, dtype=np.int32),
            legal_indices=np.array(q_legals, dtype=np.int32),
            world_ids=np.array(q_wids, dtype=np.int32),
            open_new_world=np.array(q_nws, dtype=np.int8),
            world_nonces=np.array(q_nonces, dtype=np.uint64),
            wave_idx=w + 1,
        )

        # Encode newly created MID_COMBAT nodes in 1 batched TeacherV2 call
        mid_q_idx = exp_res["mid_query_idx"]
        mid_h_map: dict[int, tuple[torch.Tensor, torch.Tensor, np.ndarray, float, int]] = {}
        if len(mid_q_idx) > 0:
            mid_slots = exp_res["mid_slots"]
            mid_pref = prefix_bank.gather_teacher(mid_slots)
            mid_obs_t = _to_device_dict(exp_res["mid_obs"], device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                m_out = agent.teacher.forward_combat_prior(mid_pref, mid_obs_t)
                sf_zm = torch.zeros(
                    (len(mid_q_idx), m_out["action_hidden"].shape[1], C.SEARCH_FEAT_DIM),
                    dtype=m_out["action_hidden"].dtype,
                    device=device,
                )
                m_base_l = agent.teacher.forward_combat_fusion(
                    m_out["action_hidden"], m_out["prior_logits"], m_out["root_summary"], sf_zm, m_out["legal_mask"]
                )
            m_sum = m_out["root_summary"].to(torch.bfloat16)
            m_act = m_out["action_hidden"].to(torch.bfloat16)
            m_lp = F.log_softmax(m_base_l.float().masked_fill(~m_out["legal_mask"], -1e9), dim=-1).cpu().numpy()
            m_val = m_out["value"].float().cpu().numpy()
            m_nleg = exp_res["mid_obs"]["n_legal"]
            for idx_k, q_i in enumerate(mid_q_idx):
                nl = int(m_nleg[idx_k])
                mid_h_map[int(q_i)] = (m_sum[idx_k], m_act[idx_k, :nl].clone(), m_lp[idx_k, :nl].copy(), float(m_val[idx_k]), nl)

        # Encode newly created WIN_EXIT nodes in 1 batched TeacherV2.forward_exit call
        exit_q_idx = exp_res["exit_query_idx"]
        exit_h_map: dict[int, tuple[torch.Tensor, float]] = {}
        if len(exit_q_idx) > 0:
            exit_slots = exp_res["exit_slots"]
            exit_pref = prefix_bank.gather_teacher(exit_slots)
            exit_obs_t = _to_device_dict(exp_res["exit_obs"], device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                e_vmean, e_hval = agent.teacher.forward_exit(exit_pref, exit_obs_t, return_hidden=True)
            e_hval_bf = e_hval.to(torch.bfloat16)
            e_v_np = e_vmean.float().cpu().numpy()
            for idx_k, q_i in enumerate(exit_q_idx):
                exit_h_map[int(q_i)] = (e_hval_bf[idx_k], float(e_v_np[idx_k]))

        # Insert new nodes into working memory tensors
        new_nids = exp_res["new_node_ids"]
        new_types = exp_res["node_types"]
        new_pids = exp_res["parent_nodes"]
        new_wids = exp_res["world_ids"]
        new_rslots = exp_res["root_action_slots"]
        new_depths = exp_res["depths"]
        new_asteps = exp_res["atomic_steps"]

        actual_added_m = np.zeros(Bm, dtype=np.int32)
        for q_i in range(Q):
            nid = int(new_nids[q_i])
            if nid < 0 or nid >= n_max:
                continue
            m_i = q_m_idx[q_i]
            nt = int(new_types[q_i])
            in_edge[m_i, nid] = q_in_embs[q_i]
            node_type[m_i, nid] = nt
            depth[m_i, nid] = int(new_depths[q_i])
            birth_wave[m_i, nid] = w + 1
            parent_id[m_i, nid] = int(new_pids[q_i])
            root_act_id[m_i, nid] = int(new_rslots[q_i])
            world_id[m_i, nid] = int(new_wids[q_i])
            in_prior_prob[m_i, nid] = q_in_probs[q_i]
            world_max[m_i] = max(world_max[m_i], int(new_wids[q_i]) + 1)
            astep_norm = min(float(new_asteps[q_i]) / 8.0, 2.0)

            # NOTE: meta_flt is strictly immutable after node birth (zero future-wave leakage!):
            # dim 0 = node v_est, dim 1 = immutable contrastive delta (v_est - v_root),
            # dim 2 = is_terminal, dim 3 = atomic_steps / 8.0
            v_root_i = float(root_v_m_np[m_i])
            if nt == NODE_MID_COMBAT and q_i in mid_h_map:
                h_v, act_v, lp_v, v_est, _ = mid_h_map[q_i]
                node_h[m_i, nid] = h_v
                meta_flt[m_i, nid, 0] = v_est
                meta_flt[m_i, nid, 1] = v_est - v_root_i
                meta_flt[m_i, nid, 2] = 0.0
                meta_flt[m_i, nid, 3] = astep_norm
                while len(node_act_embs[m_i]) <= nid:
                    node_act_embs[m_i].append(None)
                    node_act_lps[m_i].append(None)
                node_act_embs[m_i][nid] = act_v
                node_act_lps[m_i][nid] = lp_v
            elif nt == NODE_WIN_EXIT and q_i in exit_h_map:
                h_v, v_est = exit_h_map[q_i]
                node_h[m_i, nid] = h_v
                meta_flt[m_i, nid, 0] = v_est
                meta_flt[m_i, nid, 1] = v_est - v_root_i
                meta_flt[m_i, nid, 2] = 1.0
                meta_flt[m_i, nid, 3] = astep_norm
                while len(node_act_embs[m_i]) <= nid:
                    node_act_embs[m_i].append(None)
                    node_act_lps[m_i].append(None)
            else:
                # NODE_LOSS
                node_h[m_i, nid] = 0.0
                meta_flt[m_i, nid, 0] = 0.0
                meta_flt[m_i, nid, 1] = -v_root_i
                meta_flt[m_i, nid, 2] = 1.0
                meta_flt[m_i, nid, 3] = astep_norm
                while len(node_act_embs[m_i]) <= nid:
                    node_act_embs[m_i].append(None)
                    node_act_lps[m_i].append(None)

            node_counts[m_i] = max(node_counts[m_i], nid + 1)
            actual_added_m[m_i] += 1
            nodes_expanded[m_i] += 1

        # Record THINK wave steps AFTER knowing actual_added_m (honest cost accounting!)
        if record_traces:
            for ti in range(Bt):
                loc_i = int(think_local[ti])
                m_i = int(act_m[loc_i])
                off = int(offsets_t[ti])
                cnt_e = int(counts_t[ti])
                wave_records_m[m_i].append(
                    WaveStepRecord(
                        n_nodes=int(node_counts[m_i] - actual_added_m[m_i]),
                        budget_ctx=bctx[loc_i].cpu().numpy(),
                        can_think=True,
                        gate_forced=bool(gate_forced_np[loc_i]),
                        chose_think=True,
                        v_old=float(val_np[loc_i]),
                        old_logp=float(joint_lp_think[ti]),
                        wave_cost=float(actual_added_m[m_i]),
                        edge_node_idx=ke_node[off : off + cnt_e].astype(np.int16).copy(),
                        edge_legal_idx=ke_leg[off : off + cnt_e].astype(np.int16).copy(),
                        edge_is_new_world=ke_nw[off : off + cnt_e].astype(np.int8).copy(),
                        edge_prior_lp=edge_prior_lp_np[off : off + cnt_e].copy(),
                        chosen_edge_pos=chosen_pos_np[ti].astype(np.int32).copy(),
                        chosen_edge_valid=chosen_valid_np[ti].copy(),
                    )
                )

    # Telemetry tracking (including per-Act compute allocation ramp!)
    if eval_stats is not None:
        prior_arg = root_prior_m.argmax(dim=-1).cpu().numpy()
        eval_stats["multi_roots"] += Bm
        eval_stats["zero_search_roots"] += int((waves_taken == 0).sum())
        eval_stats["total_waves"] += int(waves_taken.sum())
        eval_stats["total_sim_nodes"] += int(nodes_expanded.sum())
        eval_stats["total_worlds"] += int(np.maximum(world_max, 1).sum())
        searched = waves_taken > 0
        eval_stats["searched_roots"] += int(searched.sum())
        if searched.any():
            eval_stats["commit_flips_on_searched"] += int((committed_slot_m[searched] != prior_arg[searched]).sum())
        if "act_roots" in eval_stats:
            for m_i in range(Bm):
                info = env.slot_info(int(slot_ids_m[m_i]))
                act_k = max(1, min(4, int(info.get("act", 1))))
                eval_stats["act_roots"][act_k] += 1
                eval_stats["act_nodes"][act_k] += int(nodes_expanded[m_i])
                if waves_taken[m_i] == 0:
                    eval_stats["act_zero"][act_k] += 1

    # Pack RootSearchRecords to compact CPU BF16 for exact rollout/PPO log-prob parity
    if record_traces:
        node_h_cpu = node_h.cpu()
        in_edge_cpu = in_edge.cpu()
        ntype_cpu = node_type.cpu().numpy()
        depth_cpu = depth.cpu().numpy()
        bwave_cpu = birth_wave.cpu().numpy()
        mflt_cpu = meta_flt.float().cpu().numpy()
        pid_cpu = parent_id.cpu().numpy()
        rid_cpu = root_act_id.cpu().numpy()
        wid_cpu = world_id.cpu().numpy()
        ract_cpu = root_act_m.cpu()
        rprior_cpu = root_prior_m.cpu().numpy()

        for m_i in range(Bm):
            nn_i = int(node_counts[m_i])
            nl_i = int(root_n_legal_m[m_i])
            act_list_cpu = [
                (t.cpu() if t is not None else None)
                for t in node_act_embs[m_i][:nn_i]
            ]
            records.append(
                RootSearchRecord(
                    step_t=step_t,
                    slot_id=int(slot_ids_m[m_i]),
                    n_nodes=nn_i,
                    n_root_legal=nl_i,
                    node_h=node_h_cpu[m_i, :nn_i].clone(),
                    in_edge_emb=in_edge_cpu[m_i, :nn_i].clone(),
                    node_type=ntype_cpu[m_i, :nn_i].astype(np.int8).copy(),
                    depth=depth_cpu[m_i, :nn_i].astype(np.int8).copy(),
                    birth_wave=bwave_cpu[m_i, :nn_i].astype(np.int8).copy(),
                    meta_flt=mflt_cpu[m_i, :nn_i].copy(),
                    parent_id=pid_cpu[m_i, :nn_i].astype(np.int16).copy(),
                    root_act_id=rid_cpu[m_i, :nn_i].astype(np.int16).copy(),
                    world_id=wid_cpu[m_i, :nn_i].astype(np.int8).copy(),
                    in_prior_prob=in_prior_prob[m_i, :nn_i].copy(),
                    root_act_emb=ract_cpu[m_i, :nl_i].clone(),
                    root_prior_logits=rprior_cpu[m_i, :nl_i].copy(),
                    node_act_embs=act_list_cpu,
                    waves=wave_records_m[m_i],
                )
            )

    return chosen_action_ids, root_v_np, records


def ppo_update_wmt(
    ctrl: WaveWMTController,
    optimizer: torch.optim.Optimizer,
    records: list[RootSearchRecord],
    *,
    eta: float,
    k_wave: int,
    device: torch.device,
    use_bf16: bool,
    open_loop: bool = False,
    epochs: int = 3,
    minibatch_roots: int = 256,
    clip_eps: float = 0.2,
    value_coef: float = 1.0,
    ent_coef_gate: float = 0.015,
    ent_coef_commit: float = 0.004,
    ent_coef_edge: float = 0.01,
    q_real_weight: float = 0.0,
    backup_mode: str = "kl_prior",
    kl_backup_beta: float = 10.0,
    verify_logp_replay: bool = False,
    grad_sync_fn: Any = None,
    max_steps_per_epoch: int | None = None,
    adv_norm_fn: Any = None,
    rng_seed: int = 12345,
) -> dict[str, float]:
    """Node-once, wave-batched PPO update over full-suffix real-outcome advantages."""
    R = len(records)
    if R == 0:
        return {"roots": 0}

    # 1. Precompute exact full-suffix real-outcome returns & advantages per root
    # (lambda_think = 1.0, zero lucky-world local-TD leakage!)
    # Normalize advantages strictly over active PG samples (excludes masked open-loop THINK waves!)
    all_pg_advs = []
    root_suffix_rets: list[np.ndarray] = []
    root_advs: list[np.ndarray] = []
    for rec in records:
        T_w = len(rec.waves)
        costs = torch.tensor([[ws.wave_cost for ws in rec.waves]], dtype=torch.float32)
        v_old = torch.tensor([[ws.v_old for ws in rec.waves]], dtype=torch.float32)
        wmask = torch.ones((1, T_w), dtype=torch.bool)
        g_t = torch.tensor([rec.g_real], dtype=torch.float32)
        sret, adv = compute_wave_suffix_advantages(g_t, costs, v_old, wmask, eta=eta)
        sret_np = sret[0].numpy()
        adv_np = adv[0].numpy()
        root_suffix_rets.append(sret_np)
        root_advs.append(adv_np)
        for wi_idx, ws in enumerate(rec.waves):
            if (not open_loop) or (not ws.chose_think):
                all_pg_advs.append(float(adv_np[wi_idx]))

    flat_adv = np.array(all_pg_advs, dtype=np.float32) if all_pg_advs else np.zeros(1, dtype=np.float32)
    if adv_norm_fn is not None:
        adv_mean, adv_std = adv_norm_fn(flat_adv)
    else:
        adv_mean = float(flat_adv.mean())
        adv_std = float(flat_adv.std()) + 1e-6

    ctrl.train()
    rng = np.random.default_rng(rng_seed)
    tot_pg, tot_vf, tot_qfr, tot_qft, tot_ent, tot_kl, n_mb = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    max_replay_err = 0.0

    for ep in range(epochs):
        perm = rng.permutation(R)
        steps_ep = 0
        for start in range(0, R, minibatch_roots):
            if max_steps_per_epoch is not None and steps_ep >= max_steps_per_epoch:
                break
            mb_idx = perm[start : start + minibatch_roots]
            B = len(mb_idx)
            if B < 8:
                continue

            # Find max dimensions in this minibatch
            N_max = max(records[i].n_nodes for i in mb_idx)
            A_max = max(records[i].n_root_legal for i in mb_idx)
            W_max_mb = max(len(records[i].waves) for i in mb_idx)

            # Pack node tensors ONCE per minibatch -> GPU
            node_h = torch.zeros((B, N_max, 384), dtype=torch.bfloat16 if use_bf16 else torch.float32)
            in_edge = torch.zeros((B, N_max, 384), dtype=node_h.dtype)
            ntype = torch.zeros((B, N_max), dtype=torch.long)
            depth = torch.zeros((B, N_max), dtype=torch.long)
            bwave = torch.zeros((B, N_max), dtype=torch.long)
            mflt = torch.zeros((B, N_max, 4), dtype=node_h.dtype)
            pid = torch.full((B, N_max), -1, dtype=torch.long)
            rid = torch.full((B, N_max), -1, dtype=torch.long)
            wid = torch.full((B, N_max), -1, dtype=torch.long)
            ract_emb = torch.zeros((B, A_max, 384), dtype=node_h.dtype)
            rprior = torch.full((B, A_max), -1e9, dtype=torch.float32)
            rleg_mask = torch.zeros((B, A_max), dtype=torch.bool)

            for b, ri in enumerate(mb_idx):
                rec = records[ri]
                n = rec.n_nodes
                a = rec.n_root_legal
                node_h[b, :n] = rec.node_h.to(node_h.dtype)
                in_edge[b, :n] = rec.in_edge_emb.to(node_h.dtype)
                ntype[b, :n] = torch.from_numpy(rec.node_type.astype(np.int64))
                depth[b, :n] = torch.from_numpy(rec.depth.astype(np.int64))
                bwave[b, :n] = torch.from_numpy(rec.birth_wave.astype(np.int64))
                mflt[b, :n] = torch.from_numpy(rec.meta_flt).to(node_h.dtype)
                pid[b, :n] = torch.from_numpy(rec.parent_id.astype(np.int64))
                rid[b, :n] = torch.from_numpy(rec.root_act_id.astype(np.int64))
                wid[b, :n] = torch.from_numpy(rec.world_id.astype(np.int64))
                ract_emb[b, :a] = rec.root_act_emb.to(node_h.dtype)
                rprior[b, :a] = torch.from_numpy(rec.root_prior_logits)
                rleg_mask[b, :a] = True

            node_h = node_h.to(device)
            in_edge = in_edge.to(device)
            ntype = ntype.to(device)
            depth = depth.to(device)
            bwave = bwave.to(device)
            mflt = mflt.to(device)
            pid = pid.to(device)
            rid = rid.to(device)
            wid = wid.to(device)
            ract_emb = ract_emb.to(device)
            rprior = rprior.to(device)
            rleg_mask = rleg_mask.to(device)

            # Accumulate losses with independent denominators (Codex Catch #2 + v2.2 separate real/tree MSE!)
            pg_sum = torch.zeros((), dtype=torch.float32, device=device)
            vf_sum = torch.zeros((), dtype=torch.float32, device=device)
            qfr_sum = torch.zeros((), dtype=torch.float32, device=device)
            qft_sum = torch.zeros((), dtype=torch.float32, device=device)
            ent_sum = torch.zeros((), dtype=torch.float32, device=device)
            kl_sum = torch.zeros((), dtype=torch.float32, device=device)
            wave_count_total = 0
            vf_count_total = 0
            qfr_count_total = 0
            qft_count_total = 0

            for w in range(W_max_mb):
                # Select roots that executed wave w
                active_b = [b for b, ri in enumerate(mb_idx) if w < len(records[ri].waves)]
                if not active_b:
                    continue
                Ba = len(active_b)
                ab_t = torch.tensor(active_b, dtype=torch.long, device=device)
                ws_list = [records[mb_idx[b]].waves[w] for b in active_b]
                nw_arr = [ws.n_nodes for ws in ws_list]
                n_cur = max(nw_arr)

                nc_t = torch.tensor(nw_arr, dtype=torch.long, device=device)
                nmask = torch.arange(n_cur, device=device).unsqueeze(0) < nc_t.unsqueeze(1)
                bctx = torch.from_numpy(np.stack([ws.budget_ctx for ws in ws_list], axis=0)).to(device=device, dtype=node_h.dtype)
                can_think_t = torch.tensor([ws.can_think for ws in ws_list], dtype=torch.bool, device=device)
                gate_forced_t = torch.tensor([ws.gate_forced for ws in ws_list], dtype=torch.bool, device=device)
                chose_think_t = torch.tensor([ws.chose_think for ws in ws_list], dtype=torch.bool, device=device)
                old_lp_t = torch.tensor([ws.old_logp for ws in ws_list], dtype=torch.float32, device=device)
                ret_t = torch.tensor([float(root_suffix_rets[mb_idx[b]][w]) for b in active_b], dtype=torch.float32, device=device)
                adv_t = torch.tensor(
                    [(float(root_advs[mb_idx[b]][w]) - adv_mean) / adv_std for b in active_b],
                    dtype=torch.float32,
                    device=device,
                )

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z = ctrl.wmt(
                        node_h[ab_t, :n_cur],
                        in_edge[ab_t, :n_cur],
                        ntype[ab_t, :n_cur],
                        depth[ab_t, :n_cur],
                        bwave[ab_t, :n_cur],
                        mflt[ab_t, :n_cur],
                        pid[ab_t, :n_cur],
                        rid[ab_t, :n_cur],
                        wid[ab_t, :n_cur],
                        nmask,
                    )
                    gate_logits, _, val_logits = ctrl.head.forward_stop_and_value(z, bctx, can_think_t, return_logits=True)

                # Value loss with independent vf_count_total denominator!
                vf_loss_w = ctrl.head.value_head.loss(val_logits, ret_t)
                vf_sum = vf_sum + vf_loss_w.sum()
                vf_count_total += Ba

                gate_lp_all = F.log_softmax(gate_logits.float(), dim=-1)
                gate_p_all = gate_lp_all.exp()
                gate_ent = -(gate_p_all * gate_lp_all).sum(dim=-1)

                new_lp_w = torch.zeros(Ba, dtype=torch.float32, device=device)
                ent_w = torch.zeros(Ba, dtype=torch.float32, device=device)

                # STOP subset
                stop_pos = [i for i, ws in enumerate(ws_list) if not ws.chose_think]
                if stop_pos:
                    sp_t = torch.tensor(stop_pos, dtype=torch.long, device=device)
                    ab_stop = ab_t[sp_t]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        d_commit, adv_pred, has_branch = ctrl.head.forward_commit_and_q(
                            z[sp_t], nmask[sp_t], rid[ab_stop, :n_cur], ract_emb[ab_stop], rleg_mask[ab_stop]
                        )
                    c_logits = (rprior[ab_stop] + d_commit.float()).masked_fill(~rleg_mask[ab_stop], -1e9)
                    c_lp_all = F.log_softmax(c_logits, dim=-1)
                    c_p_all = c_lp_all.exp()
                    c_ent = -(c_p_all * torch.where(rleg_mask[ab_stop], c_lp_all, torch.zeros_like(c_lp_all))).sum(dim=-1)
                    chosen_a = torch.tensor([ws_list[i].chosen_root_act_slot for i in stop_pos], dtype=torch.long, device=device)
                    s_arange = torch.arange(len(stop_pos), device=device)
                    lp_c = c_lp_all[s_arange, chosen_a]
                    use_gate = can_think_t[sp_t] & (~gate_forced_t[sp_t]) & (not open_loop)
                    lp_g = torch.where(use_gate, gate_lp_all[sp_t, 0], torch.zeros_like(lp_c))
                    new_lp_w[sp_t] = lp_g + lp_c
                    ent_w[sp_t] = ent_coef_commit * c_ent + torch.where(use_gate, ent_coef_gate * gate_ent[sp_t], torch.zeros_like(c_ent))

                    # Precision ΔQ(M_W, a) = Q(M_W, a) - V_root MSE supervision (v2.2, scaled 10x -> MSE*100):
                    # (1) Real-outcome unbiased anchor on executed action a_chosen (only if it has_branch!)
                    dv_real_list = [
                        float(records[mb_idx[active_b[i]]].g_real) - float(records[mb_idx[active_b[i]]].meta_flt[0, 0])
                        for i in stop_pos
                    ]
                    dv_real_t = torch.tensor(dv_real_list, dtype=torch.float32, device=device)
                    hb_chosen = has_branch[s_arange, chosen_a]
                    if hb_chosen.any():
                        err_real = 10.0 * (adv_pred[s_arange, chosen_a][hb_chosen] - dv_real_t[hb_chosen])
                        qfr_sum = qfr_sum + (err_real * err_real).sum()
                        qfr_count_total += int(hb_chosen.sum().item())

                    # (2) Multi-ply anchored tree backup (equal-world mean at root, bottom-up per-node backup!)
                    qt_row, qt_act, qt_tgt = [], [], []
                    for si, loc_i in enumerate(stop_pos):
                        rec_i = records[mb_idx[active_b[loc_i]]]
                        n_i = ws_list[loc_i].n_nodes
                        if n_i <= 1:
                            continue
                        n_leg_nodes = [
                            (int(t.shape[0]) if t is not None else 0)
                            for t in rec_i.node_act_embs[:n_i]
                        ]
                        if backup_mode == "kl_prior":
                            dv_map = compute_kl_tree_backup(
                                n_i,
                                rec_i.n_root_legal,
                                rec_i.parent_id[:n_i],
                                rec_i.root_act_id[:n_i],
                                rec_i.depth[:n_i],
                                rec_i.node_type[:n_i],
                                rec_i.meta_flt[:n_i, 0],
                                n_leg_nodes,
                                rec_i.in_prior_prob[:n_i],
                                beta=kl_backup_beta,
                            )
                        else:
                            dv_map = compute_anchored_tree_backup(
                                n_i,
                                rec_i.n_root_legal,
                                rec_i.parent_id[:n_i],
                                rec_i.root_act_id[:n_i],
                                rec_i.depth[:n_i],
                                rec_i.meta_flt[:n_i, 0],
                                n_leg_nodes,
                            )
                        for ra_i, dv_val in dv_map.items():
                            qt_row.append(si)
                            qt_act.append(ra_i)
                            qt_tgt.append(dv_val)
                    if qt_row:
                        qr_t = torch.tensor(qt_row, dtype=torch.long, device=device)
                        qa_t = torch.tensor(qt_act, dtype=torch.long, device=device)
                        qt_t = torch.tensor(qt_tgt, dtype=torch.float32, device=device)
                        err_tree = 10.0 * (adv_pred[qr_t, qa_t] - qt_t)
                        qft_sum = qft_sum + (err_tree * err_tree).sum()
                        qft_count_total += len(qt_row)

                # THINK subset (only in closed-loop mode)
                think_pos = [i for i, ws in enumerate(ws_list) if ws.chose_think]
                if think_pos and not open_loop:
                    tp_t = torch.tensor(think_pos, dtype=torch.long, device=device)
                    Bt = len(think_pos)
                    # Build packed ragged edges for thinking roots in this wave
                    eb_list, en_list, enw_list, eemb_list, elp_list = [], [], [], [], []
                    counts_e = []
                    for ti, loc_i in enumerate(think_pos):
                        ws = ws_list[loc_i]
                        rec = records[mb_idx[active_b[loc_i]]]
                        assert ws.edge_node_idx is not None and ws.edge_legal_idx is not None and ws.edge_is_new_world is not None
                        M_i = len(ws.edge_node_idx)
                        counts_e.append(M_i)
                        eb_list.append(np.full(M_i, loc_i, dtype=np.int64))
                        en_list.append(ws.edge_node_idx.astype(np.int64))
                        enw_list.append(ws.edge_is_new_world.astype(np.int64))
                        elp_list.append(ws.edge_prior_lp if ws.edge_prior_lp is not None else np.zeros(M_i, dtype=np.float32))
                        for j in range(M_i):
                            emb_j = rec.node_act_embs[int(ws.edge_node_idx[j])]
                            assert emb_j is not None
                            eemb_list.append(emb_j[int(ws.edge_legal_idx[j])])

                    eb_t = torch.from_numpy(np.concatenate(eb_list)).to(device=device, dtype=torch.long)
                    en_t = torch.from_numpy(np.concatenate(en_list)).to(device=device, dtype=torch.long)
                    enw_t = torch.from_numpy(np.concatenate(enw_list)).to(device=device, dtype=torch.long)
                    elp_t = torch.from_numpy(np.concatenate(elp_list)).to(device=device, dtype=torch.float32)
                    eemb_t = torch.stack(eemb_list, dim=0).to(device=device, dtype=node_h.dtype)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        delta_e_flat = ctrl.head.forward_ragged_edge_logits(z, eb_t, en_t, eemb_t, enw_t).float()
                    e_logits_flat = elp_t + delta_e_flat

                    M_max = max(counts_e)
                    e_pad = torch.full((Bt, M_max), -1e30, dtype=torch.float32, device=device)
                    ev_pad = torch.zeros((Bt, M_max), dtype=torch.bool, device=device)
                    pos_off = 0
                    for ti, M_i in enumerate(counts_e):
                        e_pad[ti, :M_i] = e_logits_flat[pos_off : pos_off + M_i]
                        ev_pad[ti, :M_i] = True
                        pos_off += M_i

                    cpos_t = torch.from_numpy(np.stack([ws_list[i].chosen_edge_pos for i in think_pos])).to(device=device, dtype=torch.long)
                    cval_t = torch.from_numpy(np.stack([ws_list[i].chosen_edge_valid for i in think_pos])).to(device=device, dtype=torch.bool)
                    lp_e = plackett_luce_logprob(e_pad, ev_pad, cpos_t, cval_t)

                    # Edge policy entropy (first-pick entropy as clean regularizer)
                    e_lp1 = F.log_softmax(e_pad, dim=-1)
                    e_p1 = e_lp1.exp()
                    e_ent = -(e_p1 * torch.where(ev_pad, e_lp1, torch.zeros_like(e_lp1))).sum(dim=-1)

                    use_gate = ~gate_forced_t[tp_t]
                    lp_g = torch.where(use_gate, gate_lp_all[tp_t, 1], torch.zeros_like(lp_e))
                    new_lp_w[tp_t] = lp_g + lp_e
                    ent_w[tp_t] = ent_coef_edge * e_ent + torch.where(use_gate, ent_coef_gate * gate_ent[tp_t], torch.zeros_like(e_ent))

                # Skip policy gradient on open-loop THINK waves (only STOP/COMMIT & Critic train in open-loop)
                pg_mask = (~chose_think_t) if open_loop else torch.ones(Ba, dtype=torch.bool, device=device)
                if pg_mask.any():
                    diff_lp = (new_lp_w - old_lp_t)[pg_mask]
                    if verify_logp_replay and ep == 0 and start == 0:
                        max_replay_err = max(max_replay_err, float(diff_lp.abs().max().item()))
                    ratio = diff_lp.clamp(-10.0, 10.0).exp()
                    adv_m = adv_t[pg_mask]
                    surr1 = ratio * adv_m
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_m
                    pg_sum = pg_sum - torch.minimum(surr1, surr2).sum()
                    ent_sum = ent_sum + ent_w[pg_mask].sum()
                    kl_sum = kl_sum + ((ratio - 1.0) - diff_lp).sum().detach()
                    wave_count_total += int(pg_mask.sum().item())

            if wave_count_total == 0:
                continue

            # Independent denominators for PG (per-root), VF (per-wave), Q_real (optional), and Q_tree (1.0x)
            vf_term = vf_sum / float(max(vf_count_total, 1))
            qfr_term = qfr_sum / float(qfr_count_total) if qfr_count_total > 0 else torch.zeros((), device=device)
            qft_term = qft_sum / float(qft_count_total) if qft_count_total > 0 else torch.zeros((), device=device)
            loss = (
                (pg_sum / float(B))
                + value_coef * vf_term
                + float(q_real_weight) * qfr_term
                + 1.0 * qft_term
                - (ent_sum / float(B))
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_sync_fn is not None:
                grad_sync_fn(ctrl)
            torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
            optimizer.step()
            steps_ep += 1

            tot_pg += float((pg_sum / float(B)).item())
            tot_vf += float(vf_term.item())
            tot_qfr += float(qfr_term.item())
            tot_qft += float(qft_term.item())
            tot_ent += float((ent_sum / float(B)).item())
            tot_kl += float((kl_sum / float(max(wave_count_total, 1))).item())
            n_mb += 1

    ctrl.eval()
    return {
        "roots": R,
        "pg_loss": tot_pg / max(n_mb, 1),
        "vf_loss": tot_vf / max(n_mb, 1),
        "qf_real_loss": tot_qfr / max(n_mb, 1),
        "qf_tree_loss": tot_qft / max(n_mb, 1),
        "s_adv": float(F.softplus(ctrl.head.q_gain_scale.float()).item()),
        "ent": tot_ent / max(n_mb, 1),
        "approx_kl": tot_kl / max(n_mb, 1),
        "max_replay_err": max_replay_err,
    }


@torch.no_grad()
def evaluate_wmt_whole_game(
    agent: nn.Module,
    ctrl: WaveWMTController,
    *,
    games: int,
    slots: int,
    seed: int,
    ascension: int,
    w_max: int,
    k_wave: int,
    eta: float,
    device: torch.device,
    use_bf16: bool,
    open_loop: bool = False,
    fixed_waves: int | None = None,
    num_threads: int = 16,
) -> dict[str, Any]:
    """Strict vanilla A20 whole-game evaluation on frozen held-out seeds with frozen upper policy."""
    t0 = time.perf_counter()
    rcfg = C.RewardConfig()
    rcfg.enable_act4 = True
    rcfg.force_last_chance_keys = True
    rcfg.heavenly_punishment = False  # ALWAYS strict vanilla rules on eval!

    slots = min(int(slots), int(games))
    env = _make_vec_env(slots, ascension=ascension, base_seed=seed, num_threads=num_threads, reward_config=rcfg, character="ironclad")
    pool = C.CombatSearchPool(slots, max_nodes=1 + max(w_max, 1) * k_wave + 2, max_worlds=6, max_forced_chain=8)
    prefix_bank = RoomPrefixBank(slots, device)

    next_seed = seed + slots
    active_mask = np.ones(slots, dtype=bool)
    done_records = []
    nonce_counter = [987654321]
    stats = {
        "multi_roots": 0,
        "zero_search_roots": 0,
        "searched_roots": 0,
        "total_waves": 0,
        "total_sim_nodes": 0,
        "total_worlds": 0,
        "commit_flips_on_searched": 0,
        "act_roots": {1: 0, 2: 0, 3: 0, 4: 0},
        "act_nodes": {1: 0, 2: 0, 3: 0, 4: 0},
        "act_zero": {1: 0, 2: 0, 3: 0, 4: 0},
    }
    w_min_eval = np.full(slots, fixed_waves, dtype=np.int32) if fixed_waves is not None else None

    while len(done_records) < games:
        phases, versions, _, _, _ = env.get_phases_and_versions()
        actions = np.full(slots, -1, dtype=np.int32)
        actions[active_mask & (phases == C.PHASE_EXIT_ANCHOR)] = 0

        upper_slots = np.nonzero((phases == C.PHASE_UPPER) & active_mask)[0].astype(np.int32)
        combat_slots = np.nonzero((phases == C.PHASE_COMBAT) & active_mask)[0].astype(np.int32)

        if len(upper_slots) > 0:
            u_obs = env.encode_upper_batch(upper_slots)
            u_t = _to_device_dict(u_obs, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                u_out = agent.teacher.forward_upper(u_t)
            u_choice = u_out["logits"].float().argmax(dim=-1).cpu().numpy()
            for k, sid in enumerate(upper_slots):
                actions[sid] = int(u_obs["legal_action_id"][k, int(u_choice[k])])

        if len(combat_slots) > 0:
            prefix_bank.sync_slots(env, agent, combat_slots, versions, use_bf16)
            c_acts, _, _ = run_wave_wmt_batch(
                env, pool, prefix_bank, agent, ctrl, combat_slots,
                w_max=w_max, k_wave=k_wave, eta=eta, nonce_counter=nonce_counter,
                device=device, use_bf16=use_bf16, deterministic=True,
                open_loop=open_loop, w_min_arr=w_min_eval, record_traces=False,
                eval_stats=stats,
            )
            actions[combat_slots] = c_acts

        _, dones, truncs, _, _ = env.step_all(actions, False)
        ended = np.nonzero(active_mask & ((dones != 0) | (truncs != 0)))[0]
        if len(ended) > 0:
            completed = env.drain_completed()
            for ep in completed:
                if len(done_records) < games:
                    done_records.append(ep)
            for s in ended:
                if next_seed < seed + games:
                    env.reset_slot(int(s), next_seed)
                    next_seed += 1
                else:
                    active_mask[s] = False

    wall_s = time.perf_counter() - t0
    done_records = done_records[:games]
    floors = np.array([e["end_floor"] for e in done_records], dtype=np.float32)
    rews = np.array([e["total_reward"] for e in done_records], dtype=np.float32)
    mr = max(stats["multi_roots"], 1)
    sr = max(stats["searched_roots"], 1)
    act_breakdown = {}
    for a_k in (1, 2, 3, 4):
        ar = max(stats["act_roots"][a_k], 1)
        act_breakdown[f"act{a_k}"] = {
            "roots": stats["act_roots"][a_k],
            "avg_nodes": stats["act_nodes"][a_k] / ar,
            "pct_zero": 100.0 * stats["act_zero"][a_k] / ar,
        }
    return {
        "games": len(done_records),
        "heart_wins": int(sum(e["heart_win"] for e in done_records)),
        "act3_clears": int(sum(e["act3_clear"] for e in done_records)),
        "act2_clears": int(sum(1 for e in done_records if e["end_act"] >= 3)),
        "act1_clears": int(sum(1 for e in done_records if e["end_act"] >= 2)),
        "avg_floor": float(floors.mean()),
        "floor_p50": float(np.median(floors)),
        "avg_reward": float(rews.mean()),
        "multi_roots": stats["multi_roots"],
        "pct_zero_search": 100.0 * stats["zero_search_roots"] / mr,
        "avg_waves_per_root": stats["total_waves"] / mr,
        "avg_sim_nodes_per_root": stats["total_sim_nodes"] / mr,
        "avg_worlds_per_root": stats["total_worlds"] / mr,
        "commit_flip_rate_pct": 100.0 * stats["commit_flips_on_searched"] / sr,
        "act_breakdown": act_breakdown,
        "wall_s": wall_s,
        "per_seed": [
            {"seed": int(e["seed"]), "hw": int(e["heart_win"]), "a3": int(e["act3_clear"]), "fl": int(e["end_floor"]), "rew": float(e["total_reward"])}
            for e in done_records
        ],
    }


@torch.no_grad()
def run_causal_intervention_check(
    ctrl: WaveWMTController,
    records: list[RootSearchRecord],
    device: torch.device,
    use_bf16: bool,
    max_samples: int = 256,
) -> dict[str, float]:
    """Perturb leaf outcomes (flip node_type WIN_EXIT<->LOSS & v_est 0.9<->0.0) on real trees
    and verify that Wave-WMT genuinely changes its COMMIT decision in response to search evidence."""
    cands = [r for r in records if r.n_nodes >= 2][:max_samples]
    if not cands:
        return {"n_tested": 0, "argmax_flip_pct": 0.0, "mean_prob_l1": 0.0}

    flips = 0
    l1_sum = 0.0
    ctrl.eval()
    for rec in cands:
        n = rec.n_nodes
        a = rec.n_root_legal
        nh = rec.node_h.unsqueeze(0).to(device=device, dtype=torch.bfloat16 if use_bf16 else torch.float32)
        ie = rec.in_edge_emb.unsqueeze(0).to(device=device, dtype=nh.dtype)
        nt = torch.from_numpy(rec.node_type.astype(np.int64)).unsqueeze(0).to(device)
        dp = torch.from_numpy(rec.depth.astype(np.int64)).unsqueeze(0).to(device)
        bw = torch.from_numpy(rec.birth_wave.astype(np.int64)).unsqueeze(0).to(device)
        mf = torch.from_numpy(rec.meta_flt).unsqueeze(0).to(device=device, dtype=nh.dtype)
        pi = torch.from_numpy(rec.parent_id.astype(np.int64)).unsqueeze(0).to(device)
        ri = torch.from_numpy(rec.root_act_id.astype(np.int64)).unsqueeze(0).to(device)
        wi = torch.from_numpy(rec.world_id.astype(np.int64)).unsqueeze(0).to(device)
        nm = torch.ones((1, n), dtype=torch.bool, device=device)
        ra = rec.root_act_emb.unsqueeze(0).to(device=device, dtype=nh.dtype)
        rp = torch.from_numpy(rec.root_prior_logits).unsqueeze(0).to(device)
        rl = torch.ones((1, a), dtype=torch.bool, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z1 = ctrl.wmt(nh, ie, nt, dp, bw, mf, pi, ri, wi, nm)
            c1 = rp + ctrl.head.forward_commit_logits(z1, nm, ri, ra, rl).float()
        p1 = F.softmax(c1, dim=-1)
        top_a = int(c1.argmax(dim=-1).item())

        # Counterfactual: poison all nodes under `top_a` to LOSS (v_est=0) and boost another branch to WIN_EXIT (v_est=1.2)
        nt2 = nt.clone()
        mf2 = mf.clone()
        nh2 = nh.clone()
        v_root_0 = float(rec.meta_flt[0, 0])
        for ni in range(1, n):
            if int(rec.root_act_id[ni]) == top_a:
                nt2[0, ni] = NODE_LOSS
                mf2[0, ni, 0] = 0.0
                mf2[0, ni, 1] = -v_root_0
                mf2[0, ni, 2] = 1.0
                nh2[0, ni] = 0.0
            else:
                nt2[0, ni] = NODE_WIN_EXIT
                mf2[0, ni, 0] = 1.2
                mf2[0, ni, 1] = 1.2 - v_root_0
                mf2[0, ni, 2] = 1.0

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z2 = ctrl.wmt(nh2, ie, nt2, dp, bw, mf2, pi, ri, wi, nm)
            c2 = rp + ctrl.head.forward_commit_logits(z2, nm, ri, ra, rl).float()
        p2 = F.softmax(c2, dim=-1)
        if int(c2.argmax(dim=-1).item()) != top_a:
            flips += 1
        l1_sum += float((p1 - p2).abs().sum().item())

    return {
        "n_tested": len(cands),
        "argmax_flip_pct": 100.0 * flips / len(cands),
        "mean_prob_l1": l1_sum / len(cands),
    }


@torch.no_grad()
def run_probe_ceiling(
    agent: nn.Module,
    *,
    games: int,
    slots: int,
    seed: int,
    ascension: int,
    mode: str,  # "prior_4x2" | "prior_4x2_blend" | "prior_4x4" | "uniform_8"
    device: torch.device,
    use_bf16: bool,
    num_threads: int = 16,
) -> dict[str, Any]:
    """Zero-training realizable-gain ceiling diagnostic on strict vanilla A20 held-out seeds.

    Tests how much real whole-game A20+Heart win-rate lives inside 8 or 16 nodes of
    CombatSearchPool + frozen R1038 TeacherV2 BEFORE training any neural readout/pointer!
    """
    t0 = time.perf_counter()
    rcfg = C.RewardConfig()
    rcfg.enable_act4 = True
    rcfg.force_last_chance_keys = True
    rcfg.heavenly_punishment = False

    slots = min(int(slots), int(games))
    env = _make_vec_env(slots, ascension=ascension, base_seed=seed, num_threads=num_threads, reward_config=rcfg, character="ironclad")
    n_worlds = 4 if mode == "prior_4x4" else 2
    k_cands = 4
    pool = C.CombatSearchPool(slots, max_nodes=1 + k_cands * n_worlds + 2, max_worlds=max(n_worlds, 2), max_forced_chain=8)
    prefix_bank = RoomPrefixBank(slots, device)

    next_seed = seed + slots
    active_mask = np.ones(slots, dtype=bool)
    done_records = []
    nonce_c = 555666777
    mask64 = (1 << 64) - 1
    rng = np.random.default_rng(seed + 99)
    tot_roots, tot_nodes, tot_flips = 0, 0, 0

    while len(done_records) < games:
        phases, versions, _, _, _ = env.get_phases_and_versions()
        actions = np.full(slots, -1, dtype=np.int32)
        actions[active_mask & (phases == C.PHASE_EXIT_ANCHOR)] = 0

        u_slots = np.nonzero((phases == C.PHASE_UPPER) & active_mask)[0].astype(np.int32)
        c_slots = np.nonzero((phases == C.PHASE_COMBAT) & active_mask)[0].astype(np.int32)

        if len(u_slots) > 0:
            uo = env.encode_upper_batch(u_slots)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                uc = agent.teacher.forward_upper(_to_device_dict(uo, device))["logits"].float().argmax(dim=-1).cpu().numpy()
            for k, sid in enumerate(u_slots):
                actions[sid] = int(uo["legal_action_id"][k, int(uc[k])])

        if len(c_slots) > 0:
            prefix_bank.sync_slots(env, agent, c_slots, versions, use_bf16)
            Bc = len(c_slots)
            w0_n = np.array([((nonce_c + i) * 6364136223846793005 + 1442695040888963407) & mask64 for i in range(Bc)], dtype=np.uint64)
            nonce_c += Bc + 1
            robs = pool.reset_roots(env, c_slots, w0_n)
            rnleg = robs["n_legal"].astype(np.int32)
            rleg_ids = robs["legal_action_id"].astype(np.int32)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                po = agent.teacher.forward_combat_prior(prefix_bank.gather_teacher(c_slots), _to_device_dict(robs, device))
                sfz = torch.zeros((Bc, po["action_hidden"].shape[1], C.SEARCH_FEAT_DIM), dtype=po["action_hidden"].dtype, device=device)
                base_l = agent.teacher.forward_combat_fusion(po["action_hidden"], po["prior_logits"], po["root_summary"], sfz, po["legal_mask"]).float()
            base_l_np = base_l.cpu().numpy()
            v_root_np = po["value"].float().cpu().numpy()

            # Fast-path 1-legal-action slots
            multi = np.nonzero(rnleg >= 2)[0]
            for b in range(Bc):
                if rnleg[b] < 2:
                    actions[c_slots[b]] = int(rleg_ids[b, 0]) if rnleg[b] > 0 else 0

            if len(multi) > 0:
                tot_roots += len(multi)
                # Build queries: for each multi-action root, pick up to k_cands root actions and test across n_worlds
                cand_lists: list[list[int]] = []
                for bi in multi:
                    nl = int(rnleg[bi])
                    if mode == "uniform_8":
                        cands = rng.choice(nl, size=min(k_cands, nl), replace=False).tolist()
                    else:
                        cands = np.argsort(-base_l_np[bi, :nl])[: min(k_cands, nl)].tolist()
                    cand_lists.append(cands)

                # Expand wave by wave across worlds w_idx = 0..n_worlds-1 (common random numbers across actions!)
                val_sums = [{} for _ in range(len(multi))]
                val_cnts = [{} for _ in range(len(multi))]
                for wi in range(n_worlds):
                    q_slots, q_p, q_l, q_w, q_nw, q_non, q_mi = [], [], [], [], [], [], []
                    # First open world wi on candidate 0, then test remaining candidates in SAME world wi!
                    # Split into 2 sub-batches when wi > 0 so world wi exists for candidates 1..3!
                    sub_batches = [([0], True), (list(range(1, k_cands)), False)] if wi > 0 else [(list(range(k_cands)), False)]
                    for cand_pos_list, is_open in sub_batches:
                        q_slots, q_p, q_l, q_w, q_nw, q_non, q_mi = [], [], [], [], [], [], []
                        for mi_i, bi in enumerate(multi):
                            cands = cand_lists[mi_i]
                            sid = int(c_slots[bi])
                            for cp in cand_pos_list:
                                if cp >= len(cands):
                                    continue
                                q_slots.append(sid)
                                q_p.append(0)
                                q_l.append(int(cands[cp]))
                                q_w.append(-1 if is_open else wi)
                                q_nw.append(1 if is_open else 0)
                                if is_open:
                                    q_non.append(((nonce_c * 6364136223846793005 + 1442695040888963407) & mask64))
                                    nonce_c += 1
                                else:
                                    q_non.append(0)
                                q_mi.append((mi_i, int(cands[cp])))
                        if not q_slots:
                            continue
                        tot_nodes += len(q_slots)
                        er = pool.expand_batch(
                            env,
                            slot_ids=np.array(q_slots, dtype=np.int32),
                            parent_nodes=np.array(q_p, dtype=np.int32),
                            legal_indices=np.array(q_l, dtype=np.int32),
                            world_ids=np.array(q_w, dtype=np.int32),
                            open_new_world=np.array(q_nw, dtype=np.int8),
                            world_nonces=np.array(q_non, dtype=np.uint64),
                            wave_idx=wi + 1,
                        )
                        q_vals = np.zeros(len(q_slots), dtype=np.float32)
                        mq = er["mid_query_idx"]
                        if len(mq) > 0:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                mv = agent.teacher.forward_combat_prior(
                                    prefix_bank.gather_teacher(er["mid_slots"]), _to_device_dict(er["mid_obs"], device)
                                )["value"].float().cpu().numpy()
                            q_vals[mq] = mv
                        eq = er["exit_query_idx"]
                        if len(eq) > 0:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                ev_m = agent.teacher.forward_exit(
                                    prefix_bank.gather_teacher(er["exit_slots"]), _to_device_dict(er["exit_obs"], device)
                                )
                            q_vals[eq] = ev_m.float().cpu().numpy()
                        for qi, (mi_i, l_act) in enumerate(q_mi):
                            if int(er["new_node_ids"][qi]) >= 0:
                                val_sums[mi_i][l_act] = val_sums[mi_i].get(l_act, 0.0) + float(q_vals[qi])
                                val_cnts[mi_i][l_act] = val_cnts[mi_i].get(l_act, 0) + 1

                # Choose best covered root action
                for mi_i, bi in enumerate(multi):
                    nl = int(rnleg[bi])
                    prior_best = int(np.argmax(base_l_np[bi, :nl]))
                    if not val_cnts[mi_i]:
                        choice = prior_best
                    elif mode == "prior_4x2_blend":
                        scores = base_l_np[bi, :nl].copy()
                        # Blend mean 1-ply value delta with base logits ONLY on covered candidates
                        for a_idx, cnt in val_cnts[mi_i].items():
                            mean_v = val_sums[mi_i][a_idx] / cnt
                            scores[a_idx] += 12.0 * (mean_v - float(v_root_np[bi]))
                        choice = int(np.argmax(scores))
                    else:
                        # Pure argmax over covered candidates by mean_world(v_leaf)
                        best_a, best_v = prior_best, -1e9
                        for a_idx, cnt in val_cnts[mi_i].items():
                            mv = val_sums[mi_i][a_idx] / cnt
                            if mv > best_v:
                                best_v = mv
                                best_a = a_idx
                        choice = best_a
                    if choice != prior_best:
                        tot_flips += 1
                    actions[c_slots[bi]] = int(rleg_ids[bi, choice])

        _, dones, truncs, _, _ = env.step_all(actions, False)
        ended = np.nonzero(active_mask & ((dones != 0) | (truncs != 0)))[0]
        if len(ended) > 0:
            for ep in env.drain_completed():
                if len(done_records) < games:
                    done_records.append(ep)
            for s in ended:
                if next_seed < seed + games:
                    env.reset_slot(int(s), next_seed)
                    next_seed += 1
                else:
                    active_mask[s] = False

    done_records = done_records[:games]
    floors = np.array([e["end_floor"] for e in done_records], dtype=np.float32)
    rews = np.array([e["total_reward"] for e in done_records], dtype=np.float32)
    return {
        "mode": mode,
        "games": len(done_records),
        "heart_wins": int(sum(e["heart_win"] for e in done_records)),
        "act3_clears": int(sum(e["act3_clear"] for e in done_records)),
        "act2_clears": int(sum(1 for e in done_records if e["end_act"] >= 3)),
        "avg_floor": float(floors.mean()),
        "floor_p50": float(np.median(floors)),
        "avg_reward": float(rews.mean()),
        "avg_nodes_per_root": tot_nodes / max(tot_roots, 1),
        "flip_pct": 100.0 * tot_flips / max(tot_roots, 1),
        "wall_s": time.perf_counter() - t0,
        "per_seed": [
            {"seed": int(e["seed"]), "hw": int(e["heart_win"]), "a3": int(e["act3_clear"]), "fl": int(e["end_floor"]), "rew": float(e["total_reward"])}
            for e in done_records
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 Frozen-Base Wave-WMT Training & Evaluation")
    ap.add_argument("checkpoint", help="Frozen base V2 checkpoint (e.g. R1038)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--warmup-rounds", type=int, default=8)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=256)
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--w-max", type=int, default=4)
    ap.add_argument("--k-wave", type=int, default=4)
    ap.add_argument("--target-budget", type=float, default=6.0, help="Target avg sim nodes per multi-action combat root")
    ap.add_argument("--eta-init", type=float, default=0.0005)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--eval-games", type=int, default=256)
    ap.add_argument("--eval-seed", type=int, default=20261201)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--open-loop", action="store_true", help="Equal-budget open-loop query control")
    ap.add_argument("--open-loop-waves", type=int, default=2)
    ap.add_argument("--combat-exit-anchor", action="store_true", default=False, help="Optional A/B: anchor combat GAE at PHASE_EXIT_ANCHOR V_exit (default False = original whole-game GAE)")
    ap.add_argument("--ent-coef-commit", type=float, default=0.0, help="Entropy bonus on COMMIT logits (default 0.0 to avoid entropy-flattening bias on frozen base prior)")
    ap.add_argument("--ent-coef-gate", type=float, default=0.015, help="Entropy bonus on STOP/THINK gate")
    ap.add_argument("--ent-coef-edge", type=float, default=0.01, help="Entropy bonus on Plackett-Luce edge pointer")
    ap.add_argument("--s-adv-init", type=float, default=10.0, help="Initial non-negative COMMIT readout temperature s_adv")
    ap.add_argument("--q-real-weight", type=float, default=0.0, help="Weight on noisy G_real - V_root MSE vs clean tree backup MSE (default 0.0)")
    ap.add_argument("--backup-mode", type=str, default="kl_prior", choices=["kl_prior", "anchored_max"], help="Multi-ply tree backup operator (default kl_prior)")
    ap.add_argument("--kl-backup-beta", type=float, default=10.0, help="Soft-Bellman inverse temperature beta for kl_prior backup")
    ap.add_argument("--global-memory-readout", action="store_true", default=False, help="Enable 1468bf8 cross-branch global working-memory readout (zero-mean, empty-tree gated)")
    ap.add_argument("--eval-only-ckpt", type=str, default="", help="Load a saved wmt_rXXX.pt and run whole-game eval on --eval-seed then exit")
    ap.add_argument("--probe-ceiling", action="store_true", help="Run zero-training 8/16-node realizable-gain ceiling probe on 256 seeds and exit")
    ap.add_argument("--d-wmt", type=int, default=256)
    ap.add_argument("--l-wmt", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")

    agent, ckpt_meta, _, _ = load_v2_checkpoint_agent(Path(args.checkpoint), device)
    agent.eval()
    for p in agent.parameters():
        p.requires_grad_(False)

    wcfg = WMTConfig(
        d_model=args.d_wmt,
        n_layers=args.l_wmt,
        n_heads=8,
        ffn_dim=int(args.d_wmt * 2.65),
        max_nodes=1 + args.w_max * args.k_wave + 2,
        global_memory_readout=bool(args.global_memory_readout),
    )
    ctrl = WaveWMTController(wcfg, s_adv_init=args.s_adv_init).to(device)
    scale_params = [ctrl.head.q_gain_scale]
    other_params = [p for p in ctrl.parameters() if p is not ctrl.head.q_gain_scale]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": scale_params, "lr": args.lr * 10.0, "weight_decay": 0.0},
        ]
    )

    n_params = sum(p.numel() for p in ctrl.parameters())
    print(
        f"[Wave-WMT Stage1] loaded frozen base {args.checkpoint} | WMT params={n_params:,} | "
        f"open_loop={args.open_loop} | W_max={args.w_max} K={args.k_wave} B={args.target_budget} | "
        f"ent_commit={args.ent_coef_commit} ent_gate={args.ent_coef_gate} ent_edge={args.ent_coef_edge}",
        flush=True,
    )

    if args.eval_only_ckpt:
        ckpt_wmt = torch.load(args.eval_only_ckpt, map_location=device, weights_only=False)
        ck_obs_v = ckpt_wmt.get("obs_version")
        if ck_obs_v is not None and int(ck_obs_v) != int(C.OBS_VERSION):
            raise RuntimeError(
                f"Stage1 eval-only obs_version mismatch for {args.eval_only_ckpt}: "
                f"checkpoint has v{ck_obs_v}, native is v{int(C.OBS_VERSION)}."
            )
        unknown_w = sorted(k for k in ckpt_wmt.get("wcfg", {}) if k not in WMTConfig.__dataclass_fields__)
        if unknown_w:
            raise RuntimeError(
                f"Stage1 eval-only schema mismatch for {args.eval_only_ckpt}: obsolete WMTConfig keys {unknown_w}."
            )
        ctrl = WaveWMTController(WMTConfig(**ckpt_wmt["wcfg"]), s_adv_init=args.s_adv_init).to(device)
        ctrl.load_state_dict(ckpt_wmt["ctrl"], strict=True)
        eval_eta = float(ckpt_wmt.get("eta", args.eta_init))
        ev = evaluate_wmt_whole_game(
            agent, ctrl, games=args.eval_games, slots=128, seed=args.eval_seed,
            ascension=20, w_max=args.w_max, k_wave=args.k_wave, eta=eval_eta,
            device=device, use_bf16=use_bf16, open_loop=args.open_loop,
            fixed_waves=(args.open_loop_waves if args.open_loop else None),
            num_threads=args.num_threads,
        )
        ev["ckpt"] = args.eval_only_ckpt
        ev["eval_seed"] = args.eval_seed
        ab = ev["act_breakdown"]
        act_str = " ".join(
            f"A{k}:{ab[f'act{k}']['avg_nodes']:.1f}n/{ab[f'act{k}']['pct_zero']:.0f}%z"
            for k in (1, 2, 3, 4) if ab[f"act{k}"]["roots"] > 0
        )
        print(
            f"[EVAL-ONLY seed={args.eval_seed}] HW={ev['heart_wins']}/{ev['games']} ({100*ev['heart_wins']/ev['games']:.2f}%) "
            f"A3={ev['act3_clears']} A2={ev['act2_clears']} fl={ev['avg_floor']:.2f} p50={ev['floor_p50']:.0f} "
            f"rew={ev['avg_reward']:.4f} | nodes={ev['avg_sim_nodes_per_root']:.2f} worlds={ev['avg_worlds_per_root']:.2f} "
            f"zero={ev['pct_zero_search']:.1f}% flip={ev['commit_flip_rate_pct']:.1f}% wall={ev['wall_s']:.1f}s | {act_str}",
            flush=True,
        )
        out_path = os.path.join(args.out_dir, f"eval_seed{args.eval_seed}.json")
        with open(out_path, "w") as f:
            json.dump(ev, f, indent=2)
        return

    # 0. Baseline eval at Round 0 (exact COMMIT@0 = frozen R1038 no-search!)
    base_eval = evaluate_wmt_whole_game(
        agent, ctrl, games=args.eval_games, slots=128, seed=args.eval_seed,
        ascension=20, w_max=0, k_wave=args.k_wave, eta=0.0, device=device,
        use_bf16=use_bf16, num_threads=args.num_threads,
    )
    print(f"[EVAL BASE COMMIT@0] HW={base_eval['heart_wins']}/{base_eval['games']} A3={base_eval['act3_clears']} A2={base_eval['act2_clears']} fl={base_eval['avg_floor']:.2f} p50={base_eval['floor_p50']:.0f} rew={base_eval['avg_reward']:.4f} wall={base_eval['wall_s']:.1f}s", flush=True)

    if args.probe_ceiling:
        probe_out = {"base_commit0": base_eval, "modes": {}}
        for pmode in ["uniform_8", "prior_4x2", "prior_4x2_blend", "prior_4x4"]:
            pr = run_probe_ceiling(
                agent, games=args.eval_games, slots=128, seed=args.eval_seed,
                ascension=20, mode=pmode, device=device, use_bf16=use_bf16,
                num_threads=args.num_threads,
            )
            probe_out["modes"][pmode] = {k: v for k, v in pr.items() if k != "per_seed"}
            probe_out["modes"][pmode]["per_seed"] = pr["per_seed"]
            print(
                f"[PROBE {pmode:15s}] HW={pr['heart_wins']}/{pr['games']} ({100*pr['heart_wins']/pr['games']:.2f}%) "
                f"A3={pr['act3_clears']} A2={pr['act2_clears']} fl={pr['avg_floor']:.2f} p50={pr['floor_p50']:.0f} "
                f"rew={pr['avg_reward']:.4f} | nodes={pr['avg_nodes_per_root']:.2f} flip={pr['flip_pct']:.1f}% wall={pr['wall_s']:.1f}s",
                flush=True,
            )
        with open(os.path.join(args.out_dir, "probe_ceiling.json"), "w") as f:
            json.dump(probe_out, f, indent=2)
        return

    # Training env (completely disjoint seeds from eval_seed=20261201!)
    rcfg = C.RewardConfig()
    rcfg.enable_act4 = True
    rcfg.force_last_chance_keys = True
    rcfg.heavenly_punishment = True
    env = _make_vec_env(args.num_envs, ascension=20, base_seed=args.seed, num_threads=args.num_threads, reward_config=rcfg, character="ironclad")
    pool = C.CombatSearchPool(args.num_envs, max_nodes=1 + args.w_max * args.k_wave + 2, max_worlds=6, max_forced_chain=8)
    prefix_bank = RoomPrefixBank(args.num_envs, device)

    # Fast staggered no-search pre-roll so training slots immediately span Act 1..4 from Round 1!
    t_pre0 = time.perf_counter()
    stagger_steps = np.array([(i * 11) % 320 for i in range(args.num_envs)], dtype=np.int32)
    max_stag = int(stagger_steps.max())
    for st_i in range(max_stag):
        act_pre = stagger_steps > st_i
        phases_p, vers_p, _, _, _ = env.get_phases_and_versions()
        acts_p = np.full(args.num_envs, -1, dtype=np.int32)
        acts_p[act_pre & (phases_p == C.PHASE_EXIT_ANCHOR)] = 0
        u_p = np.nonzero(act_pre & (phases_p == C.PHASE_UPPER))[0].astype(np.int32)
        c_p = np.nonzero(act_pre & (phases_p == C.PHASE_COMBAT))[0].astype(np.int32)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if len(u_p) > 0:
                uo = env.encode_upper_batch(u_p)
                uc = agent.teacher.forward_upper(_to_device_dict(uo, device))["logits"].float().argmax(dim=-1).cpu().numpy()
                for k_u, sid_u in enumerate(u_p):
                    acts_p[sid_u] = int(uo["legal_action_id"][k_u, int(uc[k_u])])
            if len(c_p) > 0:
                prefix_bank.sync_slots(env, agent, c_p, vers_p, use_bf16)
                co = env.encode_combat_batch(c_p)
                po = agent.teacher.forward_combat_prior(prefix_bank.gather_teacher(c_p), _to_device_dict(co, device))
                sfz = torch.zeros((len(c_p), po["action_hidden"].shape[1], C.SEARCH_FEAT_DIM), dtype=po["action_hidden"].dtype, device=device)
                cl = agent.teacher.forward_combat_fusion(po["action_hidden"], po["prior_logits"], po["root_summary"], sfz, po["legal_mask"])
                cc = cl.float().argmax(dim=-1).cpu().numpy()
                for k_c, sid_c in enumerate(c_p):
                    acts_p[sid_c] = int(co["legal_action_id"][k_c, int(cc[k_c])])
        env.step_all(acts_p, True)
    env.drain_completed()
    print(f"[Wave-WMT Stage1] staggered pre-roll ({max_stag} steps) done in {time.perf_counter() - t_pre0:.1f}s", flush=True)

    eta = float(args.eta_init)
    nonce_counter = [1234567]
    rng_np = np.random.default_rng(args.seed + 7)
    history = {"base_eval": base_eval, "rounds": [], "evals": []}

    for r in range(1, args.rounds + 1):
        t_r0 = time.perf_counter()
        B = args.num_envs
        H = args.horizon

        rew_buf = np.zeros((H, B), dtype=np.float32)
        done_buf = np.zeros((H, B), dtype=bool)
        val_buf = np.zeros((H, B), dtype=np.float32)
        phase_buf = np.zeros((H, B), dtype=np.int8)
        all_records: list[RootSearchRecord] = []
        r_stats = {
            "multi_roots": 0, "zero_search_roots": 0, "searched_roots": 0,
            "total_waves": 0, "total_sim_nodes": 0, "total_worlds": 0,
            "commit_flips_on_searched": 0,
        }
        cur_eta = 0.0 if r <= args.warmup_rounds else eta
        ctrl.eval()

        for t in range(H):
            phases, versions, _, _, _ = env.get_phases_and_versions()
            phase_buf[t] = phases
            actions = np.zeros(B, dtype=np.int32)
            v_step = np.zeros(B, dtype=np.float32)

            upper_slots = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
            combat_slots = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
            exit_slots = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)

            if len(upper_slots) > 0:
                u_obs = env.encode_upper_batch(upper_slots)
                u_t = _to_device_dict(u_obs, device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u_out = agent.teacher.forward_upper(u_t)
                u_choice = u_out["logits"].float().argmax(dim=-1).cpu().numpy()
                for k, sid in enumerate(upper_slots):
                    actions[sid] = int(u_obs["legal_action_id"][k, int(u_choice[k])])
                v_step[upper_slots] = u_out["value"].float().cpu().numpy()

            if len(exit_slots) > 0:
                prefix_bank.sync_slots(env, agent, exit_slots, versions, use_bf16)
                e_pref = prefix_bank.gather_teacher(exit_slots)
                e_obs = _to_device_dict(env.encode_exit_batch(exit_slots), device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    e_v = agent.teacher.forward_exit(e_pref, e_obs)
                v_step[exit_slots] = e_v.float().cpu().numpy()

            if len(combat_slots) > 0:
                prefix_bank.sync_slots(env, agent, combat_slots, versions, use_bf16)
                if args.open_loop:
                    w_min_arr = np.full(B, args.open_loop_waves, dtype=np.int32)
                elif r <= args.warmup_rounds:
                    # Global uniform minimum wave floor across all multi-action combat roots
                    w_min_arr = rng_np.integers(0, min(args.w_max, 2) + 1, size=B, dtype=np.int32)
                else:
                    w_min_arr = None

                c_acts, c_v, recs = run_wave_wmt_batch(
                    env, pool, prefix_bank, agent, ctrl, combat_slots,
                    w_max=args.w_max, k_wave=args.k_wave, eta=cur_eta,
                    nonce_counter=nonce_counter, device=device, use_bf16=use_bf16,
                    deterministic=False, open_loop=args.open_loop,
                    w_min_arr=w_min_arr, record_traces=True, step_t=t,
                    eval_stats=r_stats,
                )
                actions[combat_slots] = c_acts
                v_step[combat_slots] = c_v
                all_records.extend(recs)

            rews, dones, truncs, _, _ = env.step_all(actions, True)
            rew_buf[t] = rews
            done_buf[t] = (dones != 0) | (truncs != 0)
            val_buf[t] = v_step

        # Bootstrap final value for outer GAE
        phases_end, versions_end, _, _, _ = env.get_phases_and_versions()
        v_next = np.zeros(B, dtype=np.float32)
        u_end = np.nonzero(phases_end == C.PHASE_UPPER)[0].astype(np.int32)
        c_end = np.nonzero(phases_end == C.PHASE_COMBAT)[0].astype(np.int32)
        e_end = np.nonzero(phases_end == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if len(u_end) > 0:
                v_next[u_end] = agent.teacher.forward_upper(_to_device_dict(env.encode_upper_batch(u_end), device))["value"].float().cpu().numpy()
            if len(c_end) > 0:
                prefix_bank.sync_slots(env, agent, c_end, versions_end, use_bf16)
                v_next[c_end] = agent.teacher.forward_combat_prior(prefix_bank.gather_teacher(c_end), _to_device_dict(env.encode_combat_batch(c_end), device))["value"].float().cpu().numpy()
            if len(e_end) > 0:
                prefix_bank.sync_slots(env, agent, e_end, versions_end, use_bf16)
                ev_end = agent.teacher.forward_exit(prefix_bank.gather_teacher(e_end), _to_device_dict(env.encode_exit_batch(e_end), device))
                v_next[e_end] = ev_end.float().cpu().numpy()

        # Real-outcome GAE returns:
        # When combat_exit_anchor=True, combat steps bootstrap cleanly at PHASE_EXIT_ANCHOR (V_exit
        # already includes exit settlement reward!) with lam_combat=0.95 — cutting 30-floor noise
        # while staying 100% grounded in real independent combat outcomes!
        gae_lam = 0.95 if args.combat_exit_anchor else 0.985
        g_real_buf = np.zeros((H, B), dtype=np.float32)
        last_gae = np.zeros(B, dtype=np.float32)
        for t in range(H - 1, -1, -1):
            not_done = (~done_buf[t]).astype(np.float32)
            nv_t = v_next if t == H - 1 else val_buf[t + 1]
            next_phase = phases_end if t == H - 1 else phase_buf[t + 1]
            delta = rew_buf[t] + not_done * nv_t - val_buf[t]
            if args.combat_exit_anchor:
                # Stop propagating future upper/next-room variance across PHASE_EXIT_ANCHOR boundary!
                cont = not_done * (next_phase != C.PHASE_EXIT_ANCHOR).astype(np.float32)
            else:
                cont = not_done
            last_gae = delta + gae_lam * cont * last_gae
            g_real_buf[t] = last_gae + val_buf[t]

        for rec in all_records:
            rec.g_real = float(g_real_buf[rec.step_t, rec.slot_id])

        t_col = time.perf_counter() - t_r0
        t_u0 = time.perf_counter()
        upd = ppo_update_wmt(
            ctrl, opt, all_records,
            eta=cur_eta, k_wave=args.k_wave, device=device, use_bf16=use_bf16,
            open_loop=args.open_loop,
            ent_coef_gate=args.ent_coef_gate,
            ent_coef_commit=args.ent_coef_commit,
            ent_coef_edge=args.ent_coef_edge,
            q_real_weight=args.q_real_weight,
            backup_mode=args.backup_mode,
            kl_backup_beta=args.kl_backup_beta,
            verify_logp_replay=(r == 1),
        )
        if r == 1 and upd["max_replay_err"] > 0.03:
            raise RuntimeError(f"Log-prob replay check FAILED: max_replay_err={upd['max_replay_err']:.4f} > 0.03")
        t_upd = time.perf_counter() - t_u0

        mr = max(r_stats["multi_roots"], 1)
        avg_nodes = r_stats["total_sim_nodes"] / mr
        avg_worlds = r_stats["total_worlds"] / mr
        pct_z = 100.0 * r_stats["zero_search_roots"] / mr
        avg_w = r_stats["total_waves"] / mr
        flip_r = 100.0 * r_stats["commit_flips_on_searched"] / max(r_stats["searched_roots"], 1)

        # Stall-free dual budget update AFTER warmup!
        if r > args.warmup_rounds and not args.open_loop:
            eta = update_budget_dual(eta, avg_nodes, args.target_budget, lr=0.12, eta_min=1e-6, eta_max=0.05)

        eps = env.drain_completed()
        ep_hw = sum(e["heart_win"] for e in eps)
        ep_a3 = sum(e["act3_clear"] for e in eps)
        ep_fl = float(np.mean([e["end_floor"] for e in eps])) if eps else 0.0

        row = {
            "round": r, "col_s": t_col, "upd_s": t_upd, "roots": len(all_records),
            "avg_nodes": avg_nodes, "avg_worlds": avg_worlds, "avg_waves": avg_w, "pct_zero": pct_z,
            "flip_pct": flip_r, "eta": cur_eta, "ep_n": len(eps), "ep_hw": ep_hw,
            "ep_a3": ep_a3, "ep_fl": ep_fl, **upd,
        }
        history["rounds"].append(row)
        print(
            f"[R{r:03d}] col={t_col:.1f}s upd={t_upd:.1f}s roots={len(all_records)} | "
            f"nodes={avg_nodes:.2f} worlds={avg_worlds:.2f} waves={avg_w:.2f} zero={pct_z:.1f}% flip={flip_r:.1f}% eta={cur_eta:.5f} | "
            f"ep={len(eps)} hw={ep_hw} a3={ep_a3} fl={ep_fl:.1f} | "
            f"vf={upd['vf_loss']:.3f} qfr={upd['qf_real_loss']:.3f} qft={upd['qf_tree_loss']:.4f} s_adv={upd['s_adv']:.2f} kl={upd['approx_kl']:.4f}"
            + (f" replay_err={upd['max_replay_err']:.2e}" if r == 1 else ""),
            flush=True,
        )

        if r % args.eval_every == 0 or r == args.rounds:
            ev = evaluate_wmt_whole_game(
                agent, ctrl, games=args.eval_games, slots=128, seed=args.eval_seed,
                ascension=20, w_max=args.w_max, k_wave=args.k_wave, eta=eta,
                device=device, use_bf16=use_bf16, open_loop=args.open_loop,
                fixed_waves=(args.open_loop_waves if args.open_loop else None),
                num_threads=args.num_threads,
            )
            ci = run_causal_intervention_check(ctrl, all_records, device, use_bf16)
            ev["round"] = r
            ev["causal_intervention"] = ci
            history["evals"].append(ev)
            ab = ev["act_breakdown"]
            act_str = " ".join(
                f"A{k}:{ab[f'act{k}']['avg_nodes']:.1f}n/{ab[f'act{k}']['pct_zero']:.0f}%z"
                for k in (1, 2, 3, 4) if ab[f"act{k}"]["roots"] > 0
            )
            print(
                f"  >>> [EVAL R{r:03d}] HW={ev['heart_wins']}/{ev['games']} ({100*ev['heart_wins']/ev['games']:.2f}%) "
                f"A3={ev['act3_clears']} A2={ev['act2_clears']} fl={ev['avg_floor']:.2f} p50={ev['floor_p50']:.0f} "
                f"rew={ev['avg_reward']:.4f} | nodes={ev['avg_sim_nodes_per_root']:.2f} worlds={ev['avg_worlds_per_root']:.2f} "
                f"zero={ev['pct_zero_search']:.1f}% flip={ev['commit_flip_rate_pct']:.1f}% wall={ev['wall_s']:.1f}s | "
                f"CAUSAL flip={ci['argmax_flip_pct']:.1f}% L1={ci['mean_prob_l1']:.3f} | {act_str}",
                flush=True,
            )
            torch.save({"round": r, "wcfg": wcfg.__dict__, "ctrl": ctrl.state_dict(), "eta": eta}, os.path.join(args.out_dir, f"wmt_r{r:03d}.pt"))
            with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
