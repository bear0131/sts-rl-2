"""Wave-Frontier Working-Memory Tree Search (Wave-WMT) neural core & RL math primitives.

Implements:
1. Graph-topology-aware WorkingMemoryTransformer with 7 pure structural attention biases
   (self, parent, child, ancestor depth-bucketed, descendant depth-bucketed,
   same_root_branch, same_world — strictly permutation-invariant to world IDs).
2. WaveWMTHead: unified STOP/THINK gate, tree-informed root COMMIT readout (smoothly
   reduces to zero-search intuition at wave w=0), ragged-packed Plackett-Luce Top-K
   without-replacement frontier pointer (avoiding dense [B, N, 385, d] VRAM bloat),
   and working-memory HL-Gauss value head.
3. Full-suffix real-outcome advantage (lambda_think = 1.0, immune to lucky-world
   cherry-picking / local-TD clipping bias) and stall-free Lagrangian budget dual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hl_gauss import HLGaussHead
from .model import FastRMSNorm


# Node outcome types inside Working Memory
NODE_ROOT = 0
NODE_MID_COMBAT = 1
NODE_WIN_EXIT = 2
NODE_LOSS = 3
NUM_NODE_TYPES = 4


@dataclass
class WMTConfig:
    d_model: int = 256
    n_layers: int = 2
    n_heads: int = 8
    ffn_dim: int = 680
    d_node_in: int = 384
    d_act_in: int = 384
    max_nodes: int = 36
    max_depth_emb: int = 16
    max_wave_emb: int = 16
    hl_bins: int = 51
    hl_sigma_ratio: float = 0.75
    global_memory_readout: bool = False


def compute_graph_relation_bias_ids(
    parent_id: torch.Tensor,
    root_act_id: torch.Tensor,
    world_id: torch.Tensor,
    node_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute pairwise pure-structural relation tensors for [B, N] working-memory trees.

    All relations are strictly invariant to world_id relabeling (uses only equality
    `world_id[i] == world_id[j]`, never raw world IDs).

    Args:
        parent_id: [B, N] long, parent index in [0, N-1] or -1 for root(s).
        root_act_id: [B, N] long, root action branch id >= 0 or -1 for root.
        world_id: [B, N] long, world equivalence class >= 0 or -1 for shared root.
        node_mask: [B, N] bool, True for active nodes.

    Returns:
        dir_rel: [B, N, N] long in [0..10]:
            0: none
            1: self (i == j)
            2: j is parent of i (dist 1)
            3..6: j is ancestor of i at distance 2, 3, 4, 5+
            7: j is child of i (dist 1)
            8..10: j is descendant of i at distance 2, 3, 4+
        same_branch: [B, N, N] bool (same non-negative root_act_id)
        same_world: [B, N, N] bool (same non-negative world_id)
    """
    B, N = parent_id.shape
    device = parent_id.device

    valid_pair = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)

    # Walk parent pointers up to max_hops=8 to build exact ancestor distance matrix [B, N, N]
    # anc_dist[b, i, j] = hop distance from i up to ancestor j (0 if not ancestor)
    anc_dist = torch.zeros((B, N, N), dtype=torch.long, device=device)
    cur = parent_id.clone()
    node_idx = torch.arange(N, device=device).view(1, N)
    batch_idx = torch.arange(B, device=device).view(B, 1)

    for hop in range(1, min(N, 12)):
        has_p = (cur >= 0) & (cur < N) & node_mask
        if not has_p.any():
            break
        safe_cur = cur.clamp(0, N - 1)
        # Only set if not already reached (DAG/tree safety)
        already = anc_dist[batch_idx, node_idx, safe_cur] > 0
        set_mask = has_p & (~already)
        if set_mask.any():
            b_sel, i_sel = set_mask.nonzero(as_tuple=True)
            j_sel = safe_cur[b_sel, i_sel]
            anc_dist[b_sel, i_sel, j_sel] = hop
        # Advance cur -> parent[cur]
        next_cur = parent_id[batch_idx, safe_cur]
        cur = torch.where(has_p, next_cur, torch.full_like(cur, -1))

    desc_dist = anc_dist.transpose(1, 2)

    dir_rel = torch.zeros((B, N, N), dtype=torch.long, device=device)
    # Descendant buckets (7..10)
    dir_rel = torch.where(desc_dist == 1, torch.full_like(dir_rel, 7), dir_rel)
    dir_rel = torch.where(desc_dist == 2, torch.full_like(dir_rel, 8), dir_rel)
    dir_rel = torch.where(desc_dist == 3, torch.full_like(dir_rel, 9), dir_rel)
    dir_rel = torch.where(desc_dist >= 4, torch.full_like(dir_rel, 10), dir_rel)
    # Ancestor buckets (2..6)
    dir_rel = torch.where(anc_dist == 1, torch.full_like(dir_rel, 2), dir_rel)
    dir_rel = torch.where(anc_dist == 2, torch.full_like(dir_rel, 3), dir_rel)
    dir_rel = torch.where(anc_dist == 3, torch.full_like(dir_rel, 4), dir_rel)
    dir_rel = torch.where(anc_dist == 4, torch.full_like(dir_rel, 5), dir_rel)
    dir_rel = torch.where(anc_dist >= 5, torch.full_like(dir_rel, 6), dir_rel)
    # Self (1)
    dir_rel = torch.where(eye, torch.ones_like(dir_rel), dir_rel)
    dir_rel = torch.where(valid_pair, dir_rel, torch.zeros_like(dir_rel))

    same_branch = (
        valid_pair
        & (root_act_id.unsqueeze(2) >= 0)
        & (root_act_id.unsqueeze(2) == root_act_id.unsqueeze(1))
    )
    same_world = (
        valid_pair
        & (world_id.unsqueeze(2) >= 0)
        & (world_id.unsqueeze(2) == world_id.unsqueeze(1))
    )
    return dir_rel, same_branch, same_world


class WMTBlock(nn.Module):
    """Pre-RMSNorm Transformer block with additive per-head graph topology attention bias."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = FastRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = FastRMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, D]
            attn_bias: [B, H, N, N] float additive bias (with -inf on masked keys)
        """
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, N, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.out_proj(attn_out)

        h2 = self.norm2(x)
        gate, up = self.w_gate_up(h2).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x


class WorkingMemoryTransformer(nn.Module):
    """Graph-aware bidirectional Working-Memory Transformer over M_w = {v_0, ..., v_{N-1}}."""

    def __init__(self, cfg: WMTConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        H = cfg.n_heads

        self.node_in_proj = nn.Linear(cfg.d_node_in, D, bias=False)
        self.edge_in_proj = nn.Linear(cfg.d_act_in, D, bias=False)
        self.node_type_emb = nn.Embedding(NUM_NODE_TYPES, D)
        self.depth_emb = nn.Embedding(cfg.max_depth_emb, D)
        self.wave_emb = nn.Embedding(cfg.max_wave_emb, D)
        # Optional scalar value/prior summary per node: [v_est, v_est - v_root, is_terminal, atomic_steps_norm]
        self.meta_flt_proj = nn.Linear(4, D, bias=False)
        # Dedicated high-resolution projection + learnable gain for standardized node dv = v_est - v_root
        # so tiny +/-0.008 action-value deltas are never drowned by 384-d node_h (~norm 20)!
        self.dv_proj = nn.Sequential(
            nn.Linear(4, D),
            nn.SiLU(),
            nn.Linear(D, D, bias=False),
        )
        self.dv_gain = nn.Parameter(torch.tensor(1.0))
        self.in_norm = FastRMSNorm(D)

        # Learned additive per-head graph topology biases
        self.dir_rel_bias = nn.Embedding(11, H)
        self.same_branch_bias = nn.Parameter(torch.zeros(H))
        self.same_world_bias = nn.Parameter(torch.zeros(H))

        self.blocks = nn.ModuleList(
            [WMTBlock(D, H, cfg.ffn_dim) for _ in range(cfg.n_layers)]
        )
        self.out_norm = FastRMSNorm(D)

        self._init_weights()

    def _init_weights(self) -> None:
        for emb in (self.node_type_emb, self.depth_emb, self.wave_emb, self.dir_rel_bias):
            nn.init.normal_(emb.weight, std=0.02)
        scale = 1.0 / math.sqrt(2.0 * max(self.cfg.n_layers, 1))
        for blk in self.blocks:
            nn.init.normal_(blk.out_proj.weight, std=0.02 * scale)
            nn.init.normal_(blk.w_down.weight, std=0.02 * scale)

    def forward(
        self,
        node_h: torch.Tensor,
        in_edge_emb: torch.Tensor,
        node_type: torch.Tensor,
        depth: torch.Tensor,
        birth_wave: torch.Tensor,
        node_meta_flt: torch.Tensor,
        parent_id: torch.Tensor,
        root_act_id: torch.Tensor,
        world_id: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            node_h: [B, N, d_node_in] semantic board encodings
            in_edge_emb: [B, N, d_act_in] incoming action embedding (zeros for root)
            node_type: [B, N] long in [0..3]
            depth: [B, N] long >= 0
            birth_wave: [B, N] long >= 0
            node_meta_flt: [B, N, 4] float (e.g., [node_v_est, has_child, is_terminal, atomic_steps_norm])
            parent_id, root_act_id, world_id: [B, N] long
            node_mask: [B, N] bool
        Returns:
            z: [B, N, d_model] updated working-memory node representations
        """
        B, N, _ = node_h.shape
        dv = node_meta_flt[..., 1:2].float()
        is_term = node_meta_flt[..., 2:3].float()
        dv_feats = torch.cat(
            [dv * 20.0, torch.tanh(dv * 20.0), (dv * 100.0).clamp(-5.0, 5.0), is_term],
            dim=-1,
        ).to(node_meta_flt.dtype)
        x = (
            self.node_in_proj(node_h)
            + self.edge_in_proj(in_edge_emb)
            + self.node_type_emb(node_type.clamp(0, NUM_NODE_TYPES - 1))
            + self.depth_emb(depth.clamp(0, self.cfg.max_depth_emb - 1))
            + self.wave_emb(birth_wave.clamp(0, self.cfg.max_wave_emb - 1))
            + self.meta_flt_proj(node_meta_flt)
            + self.dv_gain.to(node_h.dtype) * self.dv_proj(dv_feats)
        )
        x = self.in_norm(x)
        x = x * node_mask.unsqueeze(-1).to(x.dtype)

        dir_rel, same_branch, same_world = compute_graph_relation_bias_ids(
            parent_id, root_act_id, world_id, node_mask
        )
        # [B, N, N, H] -> [B, H, N, N]
        bias = self.dir_rel_bias(dir_rel)
        bias = bias + same_branch.unsqueeze(-1).to(bias.dtype) * self.same_branch_bias
        bias = bias + same_world.unsqueeze(-1).to(bias.dtype) * self.same_world_bias
        bias = bias.permute(0, 3, 1, 2).contiguous().to(x.dtype)

        # Mask out inactive keys cleanly (keep self-attention finite for padded rows to avoid NaN)
        key_valid = node_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]
        eye = torch.eye(N, dtype=torch.bool, device=x.device).view(1, 1, N, N)
        allow = key_valid | eye
        bias = bias.masked_fill(~allow, torch.finfo(x.dtype).min)

        for blk in self.blocks:
            x = blk(x, bias)

        z = self.out_norm(x) * node_mask.unsqueeze(-1).to(x.dtype)
        return z


class WaveWMTHead(nn.Module):
    """Decision & Value heads reading out from WorkingMemoryTransformer states z: [B, N, D]."""

    def __init__(self, cfg: WMTConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        # 1. STOP vs THINK gate (2 logits or 1 scalar stop logit)
        self.budget_ctx_proj = nn.Linear(3, D, bias=False)  # [wave_frac, nodes_frac, log_eta]
        self.stop_head = nn.Sequential(
            FastRMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, 2),  # index 0 = STOP, index 1 = THINK
        )

        # 2. Tree-Informed Root COMMIT Readout + Tree-Conditioned Action-Value Head Q(M_w, a)
        # Each root action a attends to all memory nodes belonging to root_act_id == a.
        # STRICT EMPTY-BRANCH ZERO-GATING: whenever a root action has NO simulated tree
        # evidence (has_branch == False, including wave w=0), its tree correction is
        # identically 0.0 — making it mathematically impossible to perturb base policy
        # without genuine search evidence!
        self.root_act_proj = nn.Linear(cfg.d_act_in, D, bias=False)
        self.branch_q_proj = nn.Linear(D, D, bias=False)
        self.branch_k_proj = nn.Linear(D, D, bias=False)
        self.branch_v_proj = nn.Linear(D, D, bias=False)
        self.branch_trunk = nn.Sequential(
            FastRMSNorm(3 * D),
            nn.SiLU(),
            nn.Linear(3 * D, D, bias=False),
            FastRMSNorm(D),
            nn.SiLU(),
        )
        # Precision continuous scalar tree-advantage residual head: predicts ΔQ(M_w, a) = Q(M_w, a) - V_root.
        # Zero bin-quantization error, zero OOD q0_scalar subtraction, zero coverage bias!
        self.adv_head = nn.Linear(D, 1)
        # Learnable non-negative readout temperature s_adv = F.softplus(q_gain_scale) >= 0.
        # Init ~3.98 -> softplus(3.98) ~= 4.0 so calibrated ΔQ immediately provides meaningful signed gain.
        self.q_gain_scale = nn.Parameter(torch.tensor(3.98))

        # Optional 1468bf8 cross-branch global working-memory readout (zero-mean across legal actions,
        # strictly 0.0 when tree is empty, allowing evidence on branch A to lift/suppress unexplored action B!)
        if cfg.global_memory_readout:
            self.global_q_proj = nn.Linear(D, D, bias=False)
            self.global_k_proj = nn.Linear(D, D, bias=False)
            self.global_v_proj = nn.Linear(D, D, bias=False)
            self.global_trunk = nn.Sequential(
                FastRMSNorm(3 * D),
                nn.SiLU(),
                nn.Linear(3 * D, D, bias=False),
                FastRMSNorm(D),
                nn.SiLU(),
            )
            self.global_delta_head = nn.Linear(D, 1)
            nn.init.normal_(self.global_delta_head.weight, std=0.01)
            nn.init.zeros_(self.global_delta_head.bias)

        # 3. Ragged Frontier Edge Pointer (node z_i + edge action emb + new_world flag)
        self.edge_act_proj = nn.Linear(cfg.d_act_in, D, bias=False)
        self.new_world_emb = nn.Embedding(2, D)
        self.edge_score_mlp = nn.Sequential(
            FastRMSNorm(2 * D),
            nn.SiLU(),
            nn.Linear(2 * D, D, bias=False),
            FastRMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, 1),
        )

        # 4. Working-Memory HL-Gauss Value Critic V(M_w)
        self.value_head = HLGaussHead(D, D, n_bins=cfg.hl_bins, sigma_ratio=cfg.hl_sigma_ratio)

    def forward_stop_and_value(
        self,
        z: torch.Tensor,
        budget_ctx: torch.Tensor,
        can_think: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z: [B, N, D]
            budget_ctx: [B, 3] float
            can_think: [B] bool (False when wave == W_max or no expandable edges remain)
        Returns:
            gate_logits: [B, 2] (0=STOP, 1=THINK; THINK masked to -1e9 if ~can_think)
            val_logits: [B, hl_bins]
            val_scalar: [B] expected scalar value
        """
        z0 = z[:, 0, :]
        ctx = z0 + self.budget_ctx_proj(budget_ctx)
        gate_logits = self.stop_head(ctx)
        neg_inf = torch.full_like(gate_logits[:, 1], -1e9)
        think_logit = torch.where(can_think, gate_logits[:, 1], neg_inf)
        gate_logits = torch.stack([gate_logits[:, 0], think_logit], dim=-1)

        val_logits = self.value_head.forward_logits(z0)
        val_scalar, _ = self.value_head.expectation_and_std(val_logits)
        return gate_logits, val_logits, val_scalar

    def forward_commit_and_q(
        self,
        z: torch.Tensor,
        node_mask: torch.Tensor,
        root_act_id: torch.Tensor,
        root_act_emb: torch.Tensor,
        root_legal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute coverage-unbiased, strictly tree-gated COMMIT delta logits and ΔQ_theta(M_w, a).

        Returns:
            delta_logits: [B, A] float (IDENTICALLY 0.0 on unexplored actions & empty tree; -1e9 on illegal)
            adv_pred: [B, A] float continuous tree-advantage residual ΔQ_theta(M_w, a) = Q(M_w, a) - V_root
            has_branch: [B, A] bool indicating which root actions have simulated tree evidence
        """
        B, N, D = z.shape
        A = root_act_emb.shape[1]
        z0 = z[:, 0, :]  # [B, D]
        a_h = self.root_act_proj(root_act_emb)  # [B, A, D]

        # Branch-specific attention pooling: action a attends to nodes with root_act_id == a
        q = self.branch_q_proj(a_h + z0.unsqueeze(1))  # [B, A, D]
        k = self.branch_k_proj(z)  # [B, N, D]
        v = self.branch_v_proj(z)  # [B, N, D]
        scores = torch.bmm(q, k.transpose(1, 2)) * (D ** -0.5)  # [B, A, N]

        a_arange = torch.arange(A, device=z.device).view(1, A, 1)
        match = (root_act_id.unsqueeze(1) == a_arange) & node_mask.unsqueeze(1)
        has_branch_3d = match.any(dim=-1, keepdim=True)  # [B, A, 1]
        has_branch = has_branch_3d.squeeze(-1)  # [B, A]

        safe_scores = scores.masked_fill(~match, -1e9)
        attn = torch.softmax(safe_scores, dim=-1)
        attn = torch.where(has_branch_3d, attn, torch.zeros_like(attn))
        branch_ctx = torch.bmm(attn, v)  # [B, A, D]

        z0_exp = z0.unsqueeze(1).expand(B, A, D)
        h_tree = self.branch_trunk(torch.cat([z0_exp, a_h, branch_ctx], dim=-1))  # [B, A, D]

        # Continuous scalar tree-advantage residual ΔQ_theta(M_w, a) = Q(M_w, a) - V_root
        adv_pred = self.adv_head(h_tree).squeeze(-1).float()
        adv_pred = torch.where(has_branch, adv_pred, torch.zeros_like(adv_pred))

        # Pure signed calibrated readout (Codex Peer Review #A):
        # Detach adv_pred in COMMIT so MSE cleanly calibrates unbiased ΔQ while PPO fits s_adv >= 0!
        s_adv = F.softplus(self.q_gain_scale.float())
        delta_logits = torch.where(has_branch, s_adv * adv_pred.detach(), torch.zeros_like(adv_pred))

        if self.cfg.global_memory_readout:
            # 1468bf8 cross-branch global readout: every legal action attends over ALL simulated nodes (N > 1),
            # strictly zeroed on empty tree (M_0) and zero-mean centered across legal actions (zero coverage bias!).
            sim_mask = node_mask.clone()
            sim_mask[:, 0] = False
            has_tree = sim_mask.any(dim=-1, keepdim=True)  # [B, 1]
            gq = self.global_q_proj(a_h + z0.unsqueeze(1))  # [B, A, D]
            gk = self.global_k_proj(z)                      # [B, N, D]
            gv = self.global_v_proj(z)                      # [B, N, D]
            gscores = torch.bmm(gq, gk.transpose(1, 2)) * (D ** -0.5)
            gscores = gscores.masked_fill(~sim_mask.unsqueeze(1), -1e9)
            gattn = torch.softmax(gscores, dim=-1)
            gattn = torch.where(has_tree.unsqueeze(-1), gattn, torch.zeros_like(gattn))
            gctx = torch.bmm(gattn, gv)
            h_glob = self.global_trunk(torch.cat([z0_exp, a_h, gctx], dim=-1))
            g_raw = self.global_delta_head(h_glob).squeeze(-1).float()
            # Zero-mean center across legal actions so global residual can ONLY shift relative preferences
            leg_f = root_legal_mask.float()
            g_mean = (g_raw * leg_f).sum(dim=-1, keepdim=True) / leg_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            g_centered = torch.where(has_tree, g_raw - g_mean, torch.zeros_like(g_raw))
            delta_logits = delta_logits + g_centered

        delta_logits = delta_logits.masked_fill(~root_legal_mask, -1e9)
        return delta_logits, adv_pred, has_branch

    def forward_commit_logits(
        self,
        z: torch.Tensor,
        node_mask: torch.Tensor,
        root_act_id: torch.Tensor,
        root_act_emb: torch.Tensor,
        root_legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Backwards-compatible wrapper returning strictly tree-gated COMMIT delta logits."""
        delta_logits, _, _ = self.forward_commit_and_q(
            z, node_mask, root_act_id, root_act_emb, root_legal_mask
        )
        return delta_logits

    def forward_ragged_edge_logits(
        self,
        z: torch.Tensor,
        edge_batch_idx: torch.Tensor,
        edge_node_idx: torch.Tensor,
        edge_act_emb: torch.Tensor,
        edge_is_new_world: torch.Tensor,
    ) -> torch.Tensor:
        """Score a 1D packed ragged list of candidate frontier edges (zero dense bloat).

        Args:
            z: [B, N, D]
            edge_batch_idx: [E] long in [0..B-1]
            edge_node_idx: [E] long in [0..N-1]
            edge_act_emb: [E, d_act_in]
            edge_is_new_world: [E] long in {0, 1}
        Returns:
            edge_logits: [E] float
        """
        node_z = z[edge_batch_idx, edge_node_idx]  # [E, D]
        act_h = self.edge_act_proj(edge_act_emb) + self.new_world_emb(edge_is_new_world)
        fused = torch.cat([node_z, act_h], dim=-1)  # [E, 2*D]
        return self.edge_score_mlp(fused).squeeze(-1)


# ---------------------------------------------------------------------------
# Exact Plackett-Luce Top-K Without-Replacement Sampling & Log-Prob Replay
# ---------------------------------------------------------------------------


def plackett_luce_sample(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    k: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample up to k distinct valid indices per row via exact Plackett-Luce (Gumbel-Top-K).

    Args:
        logits: [B, M] float
        valid_mask: [B, M] bool
        k: max selections per row
    Returns:
        chosen_idx: [B, k] long (-1 for padded slots when valid_count < k)
        chosen_valid: [B, k] bool
        joint_logp: [B] exact log P(e_1, ..., e_m | logits, valid_mask)
    """
    B, M = logits.shape
    device = logits.device
    k_eff = min(k, M)

    # Draw standard Gumbel noise: -log(-log(U))
    u = torch.empty((B, M), device=device, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
    gumbel = -torch.log(-torch.log(u))
    perturbed = logits.float() + gumbel
    perturbed = perturbed.masked_fill(~valid_mask, -1e30)

    _, topk_idx = torch.topk(perturbed, k=k_eff, dim=-1, sorted=True)  # [B, k_eff]
    valid_counts = valid_mask.sum(dim=-1, keepdim=True)  # [B, 1]
    pos = torch.arange(k_eff, device=device).view(1, k_eff)
    chosen_valid = pos < valid_counts
    chosen_idx = torch.where(chosen_valid, topk_idx, torch.full_like(topk_idx, -1))

    if k_eff < k:
        pad_idx = torch.full((B, k - k_eff), -1, dtype=torch.long, device=device)
        pad_val = torch.zeros((B, k - k_eff), dtype=torch.bool, device=device)
        chosen_idx = torch.cat([chosen_idx, pad_idx], dim=-1)
        chosen_valid = torch.cat([chosen_valid, pad_val], dim=-1)

    joint_logp = plackett_luce_logprob(logits, valid_mask, chosen_idx, chosen_valid)
    return chosen_idx, chosen_valid, joint_logp


def plackett_luce_logprob(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    chosen_idx: torch.Tensor,
    chosen_valid: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable Plackett-Luce joint log-probability of an ordered without-replacement tuple.

    Matches `plackett_luce_sample` to < 1e-6 and supports PPO importance ratio replay.
    """
    B, M = logits.shape
    K = chosen_idx.shape[1]
    device = logits.device

    rem_mask = valid_mask.clone()
    total_logp = torch.zeros(B, dtype=torch.float32, device=device)
    logits_f = logits.float()
    b_arange = torch.arange(B, device=device)

    for j in range(K):
        active = chosen_valid[:, j]
        if not active.any():
            break
        idx_j = chosen_idx[:, j].clamp(0, M - 1)
        masked_logits = logits_f.masked_fill(~rem_mask, -1e30)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        step_lp = log_probs[b_arange, idx_j]
        total_logp = total_logp + torch.where(active, step_lp, torch.zeros_like(step_lp))
        # Mask out chosen edge for subsequent steps in the tuple
        rem_mask[b_arange[active], idx_j[active]] = False

    return total_logp


# ---------------------------------------------------------------------------
# Full-Suffix Real-Outcome Advantage & Stall-Free Dual Budget Update
# ---------------------------------------------------------------------------


def compute_wave_suffix_advantages(
    g_real: torch.Tensor,
    wave_costs: torch.Tensor,
    v_old: torch.Tensor,
    wave_mask: torch.Tensor,
    eta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact full-suffix real-outcome return & advantage per thinking wave (lambda_think=1.0).

    R_w = G_real - eta * sum_{tau=w}^{W-1} c_tau
    A_w = R_w - V_old(M_w)

    Crucially, V(M_{w+1}) NEVER enters A_w — completely immune to lucky-world cherry-picking
    and PPO asymmetric clipping cancellation traps.

    Args:
        g_real: [B] real independent outcome return after COMMIT
        wave_costs: [B, T] compute cost c_w for each step (0.0 on the final COMMIT step and padding)
        v_old: [B, T] frozen Critic baseline V_old(M_w) evaluated BEFORE wave w action
        wave_mask: [B, T] bool, True for active steps (THINK waves 0..W-1 and final COMMIT wave W)
        eta: current frozen dual compute price >= 0
    Returns:
        suffix_returns: [B, T] float (0 on masked entries)
        advantages: [B, T] float (0 on masked entries)
    """
    costs = torch.where(wave_mask, wave_costs.float(), torch.zeros_like(wave_costs, dtype=torch.float32))
    # Reverse cumsum for suffix cost sum_{tau=w}^{T-1} c_tau
    suffix_cost = torch.flip(torch.cumsum(torch.flip(costs, dims=[1]), dim=1), dims=[1])
    suffix_returns = g_real.float().unsqueeze(1) - float(eta) * suffix_cost
    advantages = suffix_returns - v_old.float()
    zero = torch.zeros_like(suffix_returns)
    return torch.where(wave_mask, suffix_returns, zero), torch.where(wave_mask, advantages, zero)


def update_budget_dual(
    eta: float,
    mean_cost_per_combat_decision: float,
    target_budget: float,
    lr: float = 0.05,
    eta_min: float = 1e-6,
    eta_max: float = 1.0,
) -> float:
    """Stall-free log-space dual update on empirical C/D vs target budget B.

    Policy ONLY pays -eta * c_w on THINK waves (never receives +eta * B on real combat decisions),
    so there is zero incentive to stall combat turns to inflate denominator D.
    """
    err = float(mean_cost_per_combat_decision) - float(target_budget)
    new_eta = float(eta) * math.exp(lr * max(-2.0, min(2.0, err / max(target_budget, 1e-3))))
    return max(eta_min, min(eta_max, new_eta))


def compute_anchored_tree_backup(
    n_nodes: int,
    n_root_legal: int,
    parent_id,
    root_act_id,
    depth,
    node_v_est,
    node_n_legal,
) -> dict[int, float]:
    """Bottom-up anchored multi-ply tree backup returning per-action advantage ΔQ_tree(a) = V_backed(a) - V_root.

    Rules:
      1. Leaf node u (no expanded children): v_backed[u] = v_est[u] (WIN_EXIT uses V_exit, LOSS uses 0.0).
      2. Fully-expanded internal node u (len(children) >= n_legal[u] > 0, e.g. 0-energy End Turn only):
         v_backed[u] = max_{c in children(u)} v_backed[c] (truthfully exposes traps/damage taken).
      3. Partially-expanded internal node u (0 < len(children) < n_legal[u]):
         v_backed[u] = max(v_est[u], max_{c in children(u)} v_backed[c]) — captures deeper proven wins/lethals
         without underestimating u when only a suboptimal subset of children was expanded.
      4. Root aggregation across worlds for each root action a:
         STRICT equal-weight mean over all depth-1 world children (parent == 0, root_act == a). Never max across worlds!
      5. Degenerates identically to mean_w(v_leaf(a, w)) - v_root for 1-ply trees.
    """
    if n_nodes <= 1:
        return {}
    v_root = float(node_v_est[0])
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for ni in range(1, n_nodes):
        p = int(parent_id[ni])
        if 0 <= p < n_nodes:
            children[p].append(ni)

    v_backed = [float(node_v_est[ni]) for ni in range(n_nodes)]
    order = sorted(range(1, n_nodes), key=lambda i: int(depth[i]), reverse=True)
    for ni in order:
        ch = children[ni]
        if not ch:
            continue
        c_max = max(v_backed[c] for c in ch)
        nl = int(node_n_legal[ni]) if ni < len(node_n_legal) else 0
        if nl > 0 and len(ch) >= nl:
            v_backed[ni] = c_max
        else:
            v_backed[ni] = max(v_backed[ni], c_max)

    worlds_by_act: dict[int, list[float]] = {}
    for ni in children[0]:
        ra = int(root_act_id[ni])
        if 0 <= ra < n_root_legal:
            worlds_by_act.setdefault(ra, []).append(v_backed[ni])

    return {
        ra: (sum(vals) / float(len(vals))) - v_root
        for ra, vals in worlds_by_act.items()
    }


def compute_kl_tree_backup(
    n_nodes: int,
    n_root_legal: int,
    parent_id,
    root_act_id,
    depth,
    node_type,
    node_v_est,
    node_n_legal,
    node_in_prior_prob,
    beta: float = 10.0,
) -> dict[int, float]:
    """KL-Regularized Prior-Weighted multi-ply tree backup (eliminates multi-child max optimism bias!).

    For each internal node u with expanded children C(u):
      - Unexpanded prior probability mass p_rem = max(0, 1 - sum_{c in C(u)} pi_0(c|u)) (0 if fully expanded)
        remains anchored at v_est[u] (advantage 0).
      - Expanded children receive soft-Bellman weights w_c = pi_0(c|u) * exp(clip(beta * (v_backed[c] - v_est[u]), -8, 8)),
        suppressing noisy intermediate overestimation by ~20-30x vs hard max while remaining sensitive to real gains.
      - Any directly proven deterministic combat victory child (NODE_WIN_EXIT) enforces the exact physical
        reachability lower bound v_backed[u] >= V_exit(c).
      - Root aggregation across worlds for each root action a is ALWAYS strict equal-weight mean (never max across worlds).
    """
    if n_nodes <= 1:
        return {}
    v_root = float(node_v_est[0])
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for ni in range(1, n_nodes):
        p = int(parent_id[ni])
        if 0 <= p < n_nodes:
            children[p].append(ni)

    v_backed = [float(node_v_est[ni]) for ni in range(n_nodes)]
    order = sorted(range(1, n_nodes), key=lambda i: int(depth[i]), reverse=True)
    for ni in order:
        ch = children[ni]
        if not ch:
            continue
        v_u = float(node_v_est[ni])
        nl = int(node_n_legal[ni]) if ni < len(node_n_legal) else 0
        fully_exp = (nl > 0 and len(ch) >= nl)

        p_sum = 0.0
        w_val_sum = 0.0
        w_sum = 0.0
        win_exit_best: float | None = None
        for c in ch:
            pc = max(float(node_in_prior_prob[c]), 1e-6)
            p_sum += pc
            vc = v_backed[c]
            diff = max(-8.0, min(8.0, float(beta) * (vc - v_u)))
            wc = pc * math.exp(diff)
            w_val_sum += wc * vc
            w_sum += wc
            if int(node_type[c]) == NODE_WIN_EXIT:
                if win_exit_best is None or vc > win_exit_best:
                    win_exit_best = vc

        p_rem = 0.0 if fully_exp else max(0.0, 1.0 - min(1.0, p_sum))
        w_val_sum += p_rem * v_u
        w_sum += p_rem
        v_kl = w_val_sum / max(w_sum, 1e-12)
        if win_exit_best is not None and win_exit_best > v_kl:
            v_backed[ni] = win_exit_best
        else:
            v_backed[ni] = v_kl

    worlds_by_act: dict[int, list[float]] = {}
    for ni in children[0]:
        ra = int(root_act_id[ni])
        if 0 <= ra < n_root_legal:
            worlds_by_act.setdefault(ra, []).append(v_backed[ni])

    return {
        ra: (sum(vals) / float(len(vals))) - v_root
        for ra, vals in worlds_by_act.items()
    }
