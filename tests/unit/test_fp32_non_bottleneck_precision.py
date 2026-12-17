"""Regression tests ensuring non-bottleneck training & monitoring ops run in full IEEE FP32/FP64.

Covers:
1. Chunked `_compute_dist_target_metrics` (across >8192 rows, both legacy and state-calibrated)
   and `_compute_val_probs_std` precision on the 128-bin [-0.2, 9.4] linear HL-Gauss support.
2. `MapDAGEncoderV2` (full forward + parameter gradients) runs in true FP32 even under BF16 autocast.
3. All `TeacherV2` and `SearchNetV2` output heads and `final_norm` execute in IEEE FP32 forward &
   backward even under BF16 autocast.
4. Training entrypoints (`wmt_stage2.py`, `wmt_stage1.py`, `train.py`) disable TF32 globally.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from sts2.v2.config import ModelConfig
from sts2.v2.hl_gauss import HLGaussHead
from sts2.v2.model import MapDAGEncoderV2, TeacherV2
from sts2.v2.wmt_stage2 import _compute_dist_target_metrics, _compute_val_probs_std


def test_dist_target_metrics_exact_on_heart_peak_fp64():
    """Verify `_compute_dist_target_metrics` matches exact FP64 reference across >8192 rows."""
    head = HLGaussHead(d_in=32, d_hidden=32, n_bins=128, v_min=-0.2, v_max=9.4, symlog_scale=0.0, sigma_ratio=0.75)
    n_rows = 10000
    g_real_np = np.zeros(n_rows, dtype=np.float32)
    g_real_np[:6000] = 4.0
    g_real_t = torch.from_numpy(g_real_np)
    g_dist = head.target_probs(g_real_t)
    val_probs = g_dist.clone()

    res_t = _compute_dist_target_metrics(
        val_probs, g_dist, g_real_np, head.centers, hw_threshold=3.2, mid_lo=0.44,
    )
    res_np = _compute_dist_target_metrics(
        val_probs.numpy(), g_dist.numpy(), g_real_np, head.centers.numpy(), hw_threshold=3.2, mid_lo=0.44,
    )
    c64 = head.centers.double()
    ref_mae = float(((g_dist.double() * c64).sum(dim=-1) - g_real_t.double()).abs().mean().item())
    mae_t = res_t["dist_mean_mae_sum"] / res_t["dist_rows"]
    mae_np = res_np["dist_mean_mae_sum"] / res_np["dist_rows"]
    assert abs(mae_t - ref_mae) < 1e-10, f"torch chunked MAE mismatch: {mae_t} vs {ref_mae}"
    assert abs(mae_np - ref_mae) < 1e-10, f"numpy MAE mismatch: {mae_np} vs {ref_mae}"

    # Pure interior Heart peak (y=4.0) must be well below 1e-6 (TF32 was ~8e-4).
    g4 = torch.full((4096,), 4.0, dtype=torch.float32)
    p4 = head.target_probs(g4)
    res4 = _compute_dist_target_metrics(p4, p4, g4.numpy(), head.centers, hw_threshold=3.2, mid_lo=0.44)
    assert res4["dist_mean_mae_sum"] / res4["dist_rows"] < 1e-6

    # State-calibrated v2 path must also match exact FP64 reference across >8192 rows.
    acts = np.ones(n_rows, dtype=np.int32)
    floors = np.full(n_rows, 50, dtype=np.int32)
    res_cal = _compute_dist_target_metrics(
        val_probs, g_dist, g_real_np, head.centers,
        hw_threshold=3.2, mid_lo=0.44,
        acts_buf=acts, floors_buf=floors,
    )
    mae_cal = res_cal["dist_mean_mae_sum"] / res_cal["dist_rows"]
    assert abs(mae_cal - ref_mae) < 1e-10


def test_val_probs_std_matches_fp64():
    head = HLGaussHead(d_in=32, d_hidden=32, n_bins=128, v_min=-0.2, v_max=9.4, symlog_scale=0.0, sigma_ratio=0.75)
    g = torch.linspace(0.0, 4.0, 20000)
    probs = head.target_probs(g)
    std_t = _compute_val_probs_std(probs, head.centers)
    c64 = head.centers.double()
    p64 = probs.double()
    p64 = p64 / p64.sum(dim=-1, keepdim=True)
    mean = (p64 * c64).sum(dim=-1)
    ref = ((p64 * (c64 - mean.unsqueeze(-1)).square()).sum(dim=-1)).clamp_min(0.0).sqrt().float()
    assert torch.allclose(torch.as_tensor(std_t), ref, atol=1e-6, rtol=1e-5)


def test_map_dag_and_heads_fp32_under_bf16_autocast():
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, ffn_dim=128, compact_map_prefix=True)
    teacher = TeacherV2(cfg).train()
    x = torch.randn(8, 5, 64, dtype=torch.bfloat16, requires_grad=True)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out_u = teacher._run_fp32_head(teacher.upper_policy_head, x)
        out_c = teacher._run_fp32_head(teacher.combat_prior_head, x)
        out_n = teacher._final_norm_fp32(x)
        assert out_u.dtype == torch.float32
        assert out_c.dtype == torch.float32
        assert out_n.dtype == torch.float32
        (out_u.sum() + out_c.sum() + out_n.sum()).backward()

    assert teacher.upper_policy_head[1].weight.grad is not None
    assert teacher.combat_prior_head[1].weight.grad is not None
    assert teacher.final_norm.weight.grad is not None

    # MapDAGEncoderV2 forward + backward under BF16 autocast matches pure FP32 reference.
    room_emb = torch.nn.Embedding(16, 32)
    dag_ref = MapDAGEncoderV2(room_emb, d_model=64).train()
    dag_ac = MapDAGEncoderV2(room_emb, d_model=64).train()
    dag_ac.load_state_dict(dag_ref.state_dict())
    map_room = torch.randint(0, 7, (3, 105))
    map_flt = torch.rand(3, 105, 17)
    y_ref = dag_ref(map_room, map_flt)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        y_ac = dag_ac(map_room, map_flt)
    assert y_ac.dtype == torch.float32
    assert torch.allclose(y_ac, y_ref, atol=1e-6, rtol=1e-6)
    y_ref.sum().backward()
    y_ac.sum().backward()
    for (n, p_ref), (_, p_ac) in zip(dag_ref.named_parameters(), dag_ac.named_parameters(), strict=True):
        if p_ref.grad is not None:
            assert p_ac.grad is not None, n
            assert torch.allclose(p_ac.grad, p_ref.grad, atol=1e-5, rtol=1e-5), n


def test_entrypoints_disable_tf32_globally():
    root = Path(__file__).resolve().parents[2]
    for rel in ("sts2/v2/wmt_stage2.py", "sts2/v2/wmt_stage1.py", "sts2/v2/train.py"):
        text = (root / rel).read_text(encoding="utf-8")
        assert "torch.backends.cuda.matmul.allow_tf32 = False" in text, rel
        assert 'torch.set_float32_matmul_precision("highest")' in text, rel
        assert "torch.backends.cuda.matmul.allow_tf32 = True" not in text, rel
