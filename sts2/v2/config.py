"""Pure-data configuration dataclasses for sts2.v2 (A20+Heart)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    # Upgraded Whole-Game Teacher (default: 6L x 384, ~14M params)
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    ffn_dim: int = 1024
    fusion_layers: int = 2

    # Fast Static-KV Dual-Head SearchNet
    student_d: int = 128
    student_layers: int = 2
    student_heads: int = 4
    student_ffn: int = 256

    # Learned Adaptive Search-Budget Controller tiers (total sims = worlds * sims_per_world)
    budget_tiers: tuple[tuple[int, int], ...] = ((0, 0), (4, 8), (8, 16))

    # Observation dimensions (None -> use live native C constants)
    player_flt_dim: int | None = None
    select_task_vocab: int | None = None
    card_meta_dim: int | None = None

    # Distributional HL-Gauss value support (linear symlog_scale=0.0 matches linear Actor GAE!)
    value_n_bins: int = 64
    value_symlog_scale: float = 0.0
    value_v_min: float = -0.05
    value_v_max: float = 1.85
    value_sigma_ratio: float = 0.75
    # Summarize MapDAG into 2 reachable-future tokens in Static Prefix S (eliminates 55-node run-ID barcode
    # while keeping full MapDAGEncoderV2 node embeddings bound to legal MAP actions). Default False for legacy ckpts.
    compact_map_prefix: bool = False
    # AlphaDefect-style training-only auxiliary head predicting [fight_won_logit, post_fight_hp_frac]
    # from combat value representation (zero inference overhead; default False for strict legacy ckpt loading).
    combat_aux_head: bool = False


@dataclass
class SearchConfig:
    # Search schedule: warmup without search, then intermediate-state MCTS
    search_start_round: int = 15
    # Normal / Elite / Boss default (worlds, sims_per_world)
    normal_worlds: int = 4
    normal_sims: int = 16     # 64 total sims
    elite_worlds: int = 4
    elite_sims: int = 24      # 96 total sims
    boss_worlds: int = 8
    boss_sims: int = 20       # 160 total sims
    # Training search-dropout / budget-variation so Teacher stays strong at b=0 and low budgets!
    no_search_prob: float = 0.20
    quick_search_prob: float = 0.20
    quick_worlds: int = 4
    quick_sims: int = 8       # 32 total sims
    # PUCT parameters
    c_puct: float = 1.25
    fpu_reduction: float = 0.03
    root_fpu_reduction: float = 0.01
    max_forced_chain: int = 8
    max_tree_depth: int = 32
    vl_batch: int = 4
    vl_penalty: float = 0.15
    robust_q_norm: bool = False             # Two-zone survival-aware Q normalization in MCTS
    root_prior_mix: float = 0.0             # Optional uniform root-prior mixing for low-budget discovery
    use_teacher_exit_value: bool = False
    # Adaptive search budget controller (Wish 1)
    adaptive_start_round: int = 80
    adaptive_probe_prob: float = 0.15
    adaptive_compute_cost: float = 8e-6     # calibrated on R75 empirical VoI (~50% T0, 29% T1, 21% T2)
    deterministic_rollout_budget: bool = False  # Use deterministic P(search) thresholds on non-probe roots (matches evaluate.py)
    adaptive_t1: float = 0.35               # P(search) threshold for Tier 1 when deterministic_rollout_budget=True
    adaptive_t2: float = 0.43               # P(t2) threshold for Tier 2 when deterministic_rollout_budget=True
    true_tier_voi_probe: bool = False       # Run true Tier-1 (4x8) & Tier-2 (8x16) trees on ~15% probe roots (fixes V2-MRI-BUDGETSNAP)
    mcts_overlap: bool = False              # Double-buffer C++ MCTS expansion with GPU inference during rollout
    # Universal leak-free 1-step Upper Lookahead Distillation (Wish 3, location-agnostic)
    upper_lookahead_prob: float = 0.0       # 0.0 = disabled; >0 runs identically on all K>=2 upper states
    upper_lookahead_mode: str = "mirror"    # "mirror" (prior-weighted) or "boltzmann" (confidence-gated scale-aware)
    upper_lookahead_tau: float = 0.003      # temperature / confidence-gate scale (reward units)
    upper_lookahead_clip: float = 2.0       # max log-odds shift per update (mirror mode)
    upper_lookahead_scratch: int = 256      # scratch slots for batched C++ expansion when enabled
    upper_lookahead_resolve_cs: bool = True # resolve 2-step CARD_SELECT children (Smith / Remove / Events)


@dataclass
class RewardSettings:
    floor_reward: float = 0.002
    act1_bonus: float = 0.10
    act2_bonus: float = 0.20
    act3_bonus: float = 0.30
    key_bonus: float = 0.02
    act4_entry_bonus: float = 0.0
    heart_bonus: float = 1.00
    enable_act4: bool = True
    force_last_chance_keys: bool = True
    heavenly_punishment: bool = False  # heavenly-punishment-v1: 20 unblockable HP loss at turn>=20 or >100 cards/turn
    max_episode_steps: int = 4000
    # Downstream-gated staged intermediate reward annealing (applied to training envs only; frozen eval always uses base rewards)
    shaping_a2_start: float = 0.15
    shaping_a2_full: float = 0.55
    shaping_a3_start: float = 0.08
    shaping_a3_full: float = 0.35
    shaping_hw_start: float = 0.05
    shaping_hw_full: float = 0.25
    shaping_min_scale: float = 0.0
    shaping_max_drop: float = 0.05


REWARD_PRESETS: dict[str, dict[str, float]] = {
    "legacy_annealed": {
        "floor_reward": 0.002,
        "act1_bonus": 0.10,
        "act2_bonus": 0.20,
        "act3_bonus": 0.30,
        "key_bonus": 0.02,
        "act4_entry_bonus": 0.0,
        "heart_bonus": 1.00,
    },
    # Static ~25:1 Heart reward (no training-time annealing):
    # Max non-Heart cumulative across 56-57 floors + 3 acts + 3 keys + Act4 entry ~= 0.0402;
    # Heart kill marginal bonus = +1.0000 (~24.9x marginal, ~25.9x total).
    "static_heart25": {
        "floor_reward": 0.0001,
        "act1_bonus": 0.0045,
        "act2_bonus": 0.0100,
        "act3_bonus": 0.0150,
        "key_bonus": 0.0010,
        "act4_entry_bonus": 0.0020,
        "heart_bonus": 1.0000,
    },
    # AlphaDefect-inspired progressive milestone ladder (static, zero training-time annealing):
    # 56 floors (+1.12) + A1 (+0.25) + A2 (+0.75) + A3 (+1.50) + 3 keys (+0.30) + Act4 entry (+0.50)
    # + Heart (+4.00) ~= 8.42 total (~0.57 -> ~1.09 -> ~2.14 -> ~4.62 per act, zero 25:1 cliff).
    "ad_ladder_v1": {
        "floor_reward": 0.02,
        "act1_bonus": 0.25,
        "act2_bonus": 0.75,
        "act3_bonus": 1.50,
        "key_bonus": 0.10,
        "act4_entry_bonus": 0.50,
        "heart_bonus": 4.00,
    },
}


def is_static_reward_preset(name: str) -> bool:
    """Return True if the named reward preset uses static rewards without training-time annealing."""
    if name not in REWARD_PRESETS:
        raise ValueError(f"Unknown reward preset {name!r}; expected one of {sorted(REWARD_PRESETS)}")
    return name != "legacy_annealed"


def get_reward_preset(name: str) -> RewardSettings:
    """Return a versioned RewardSettings instance for a named reward preset."""
    if name not in REWARD_PRESETS:
        raise ValueError(f"Unknown reward preset {name!r}; expected one of {sorted(REWARD_PRESETS)}")
    params = REWARD_PRESETS[name]
    is_static = is_static_reward_preset(name)
    return RewardSettings(
        floor_reward=float(params["floor_reward"]),
        act1_bonus=float(params["act1_bonus"]),
        act2_bonus=float(params["act2_bonus"]),
        act3_bonus=float(params["act3_bonus"]),
        key_bonus=float(params["key_bonus"]),
        act4_entry_bonus=float(params["act4_entry_bonus"]),
        heart_bonus=float(params["heart_bonus"]),
        shaping_min_scale=1.0 if is_static else 0.0,
    )


def build_native_reward_config(
    settings: RewardSettings,
    *,
    heavenly_punishment: bool,
    floor_scale: float = 1.0,
    act1_scale: float = 1.0,
    act2_scale: float = 1.0,
    act3_scale: float = 1.0,
    key_scale: float = 1.0,
):
    """Single shared C.RewardConfig builder used by both training and frozen evaluation."""
    import sts_v2_native as C

    rc = C.RewardConfig()
    rc.floor_reward = float(settings.floor_reward) * float(floor_scale)
    rc.act1_bonus = float(settings.act1_bonus) * float(act1_scale)
    rc.act2_bonus = float(settings.act2_bonus) * float(act2_scale)
    rc.act3_bonus = float(settings.act3_bonus) * float(act3_scale)
    rc.key_bonus = float(settings.key_bonus) * float(key_scale)
    rc.act4_entry_bonus = float(settings.act4_entry_bonus) * float(act3_scale)
    rc.heart_bonus = float(settings.heart_bonus)
    rc.enable_act4 = bool(settings.enable_act4)
    rc.force_last_chance_keys = bool(settings.force_last_chance_keys)
    rc.heavenly_punishment = bool(heavenly_punishment)
    rc.max_episode_steps = int(settings.max_episode_steps)
    return rc


@dataclass
class TrainConfig:
    character: str = "ironclad"
    ascension: int = 20
    num_envs: int = 128
    horizon: int = 512            # 65,536 steps/rank -> 262,144 global steps/round on 4 ranks
    num_threads: int = 16
    base_seed: int = 20261201

    # PPO & GAE
    combat_lambda: float = 0.95
    outer_lambda: float = 0.95
    outer_value_lambda: float | None = None    # None -> same as outer_lambda; decouples Critic vs Actor horizon
    skip_trivial_upper_lambda: bool = False    # True -> K==1 forced upper transitions don't decay outer_lambda
    clip_eps: float = 0.2
    ppo_epochs: int = 1
    global_batch_size: int = 32768
    microbatch_size: int = 512
    value_weight: float = 1.0
    value_clip: float | None = None
    upper_policy_weight: float = 1.5   # compensate ~4:1 combat:upper row ratio (location-agnostic)
    upper_lookahead_distill_weight: float = 0.25  # KL weight when search.upper_lookahead_prob > 0

    # Universal location-agnostic exploration (Constraint 3)
    entropy_start: float = 0.012
    entropy_end: float = 0.002
    entropy_decay_rounds: int = 200
    log_floor_eps: float = 0.02        # floor at eps/K for every K>=2 legal choice
    log_floor_weight: float = 0.002

    # Self-distillation (keeps Teacher prior strong without search!) + SearchNet training
    prior_distill_weight: float = 0.25
    student_policy_weight: float = 1.0
    student_value_weight: float = 1.0
    student_exit_independent_norm: bool = False  # Normalize SearchNet exit loss by exit anchors across the whole optimizer group.
    student_exit_value_weight: float = 0.5       # Used when student_exit_independent_norm=True
    student_value_teacher_mix: float = 0.5  # 0.5 Teacher dist KL + 0.5 GAE return CE
    student_value_mean_weight: float = 0.0  # Direct Huber(E[V_s], E[V_t]) to beat KL 1/(2*sigma^2) flatness!
    budget_head_weight: float = 0.25

    # Optimizer (AdamW + Float32Muon)
    lr: float = 2.5e-4
    muon_lr: float = 1.0e-3
    student_lr_mult: float = 2.5
    min_lr_ratio: float = 0.15
    warmup_rounds: int = 4
    decay_rounds: int = 400
    weight_decay: float = 1e-4
    adam_eps: float = 1e-5
    max_grad_norm: float = 1.0
    use_bf16: bool = True
    compile_student: bool = False  # Inference-only torch.compile(dynamic=True) on SearchNetV2 & TeacherV2 rollout
    compile_train: bool = False    # Modular torch.compile(dynamic=True) on MapDAG + Teacher/Student training blocks
    group_by_prefix: bool = False  # Assign intact combat rooms (by prefix_ref) randomly across PPO optimizer groups

    # Checkpointing & probes
    keep_last: int = 4
    milestone_every: int = 50
    probe_every_rounds: int = 5

    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    reward: RewardSettings = field(default_factory=RewardSettings)
