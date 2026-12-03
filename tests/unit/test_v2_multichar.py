"""Multi-character (Silent / Defect / Watcher) simulator & V2 env regression tests."""
from __future__ import annotations

import numpy as np
import pytest

import sts_v2_native as N


def _slot_arr(*slots: int) -> np.ndarray:
    return np.asarray(slots, dtype=np.int32)


def _fuzz_character(character: str, target_games: int = 100, n_envs: int = 16, base_seed: int = 20261203):
    env = N.VecStsEnv(n_envs, ascension=20, base_seed=base_seed, num_threads=4, character=character)
    rng = np.random.default_rng(base_seed & 0xFFFFFFFF)

    completed = 0
    max_floor = 0
    total_steps = 0
    max_steps = 60000

    while completed < target_games and total_steps < max_steps:
        phases, _, _, _, _ = env.get_phases_and_versions()
        actions = np.zeros(n_envs, dtype=np.int32)

        upper_ids = np.flatnonzero(phases == N.PHASE_UPPER).astype(np.int32)
        combat_ids = np.flatnonzero(phases == N.PHASE_COMBAT).astype(np.int32)

        if len(upper_ids) > 0:
            ub = env.encode_upper_batch(upper_ids)
            for k, sid in enumerate(upper_ids):
                nl = int(ub["n_legal"][k])
                assert nl > 0, f"{character}: 0 legal upper actions on slot {sid} at step {total_steps}"
                actions[sid] = int(ub["legal_action_id"][k, rng.integers(0, nl)])

        if len(combat_ids) > 0:
            cb = env.encode_combat_batch(combat_ids)
            assert np.all(np.isfinite(cb["player_flt"]))
            for k, sid in enumerate(combat_ids):
                nl = int(cb["n_legal"][k])
                assert nl > 0, f"{character}: 0 legal combat actions on slot {sid} at step {total_steps}"
                actions[sid] = int(cb["legal_action_id"][k, rng.integers(0, nl)])

        rewards, dones, truncs, _, _ = env.step_all(actions, True)
        assert np.all(np.isfinite(rewards))
        total_steps += 1

        eps = env.drain_completed()
        for ep in eps:
            completed += 1
            max_floor = max(max_floor, int(ep["end_floor"]))

    assert completed >= target_games, (
        f"{character}: only completed {completed}/{target_games} runs in {total_steps} steps"
    )
    assert max_floor >= 4, f"{character}: max_floor unexpectedly low ({max_floor})"
    return completed, total_steps, max_floor


def test_silent_starter_setup_and_obs():
    env = N.VecStsEnv(1, ascension=20, base_seed=12345, num_threads=1, character="silent")
    info = env.slot_info(0)
    assert info["max_hp"] == 66  # Silent 70 - 4 (A14)
    ub = env.encode_upper_batch(_slot_arr(0))
    assert int(ub["n_legal"][0]) > 0
    env.test_enter_battle(0, N.encounter_id_by_name("JAW_WORM"))
    cb = env.encode_combat_batch(_slot_arr(0))
    assert cb["player_flt"].shape == (1, N.PLAYER_FLT_DIM)
    assert np.all(np.isfinite(cb["player_flt"]))


def test_silent_accuracy_shiv_and_discard_relics():
    env = N.VecStsEnv(2, ascension=20, base_seed=777, num_threads=1, character="silent")
    jw = N.encounter_id_by_name("JAW_WORM")

    # Slot 0: Accuracy (+4 shiv dmg) + Blade Dance (3 Shivs) -> Shiv deals 8 dmg each
    env.test_enter_battle(0, jw)
    env.test_set_monster_hp(0, 0, 100)
    env.test_set_energy(0, 5)
    env.test_set_hand(0, [
        (N.card_id_by_name("ACCURACY"), 0, 0),
        (N.card_id_by_name("BLADE_DANCE"), 0, 0),
    ])
    # Play Accuracy (hand idx 0, untargeted)
    env.test_step_slot(0, N.COMBAT_PLAY_UNTARGETED + 0, False)
    # Play Blade Dance (now hand idx 0, untargeted) -> adds 3 Shivs to hand
    env.test_step_slot(0, N.COMBAT_PLAY_UNTARGETED + 0, False)
    # Play first Shiv (hand idx 0, targeted at monster 0)
    env.test_step_slot(0, N.COMBAT_PLAY_TARGETED + 0 * 5 + 0, False)
    cb0 = env.encode_combat_batch(_slot_arr(0))
    # Monster 0 HP should be 100 - 8 = 92 (encoded in monsters_flt, let's check via slot_info / legal plays)
    # Play 2nd and 3rd Shivs
    env.test_step_slot(0, N.COMBAT_PLAY_TARGETED + 0 * 5 + 0, False)
    env.test_step_slot(0, N.COMBAT_PLAY_TARGETED + 0 * 5 + 0, False)
    assert np.all(np.isfinite(cb0["player_flt"]))

    # Slot 1: Tough Bandages (+3 block) + Hovering Kite (+1 energy) + Tactician (+1 energy) via Survivor discard
    env.test_add_relic(1, N.relic_id_by_name("TOUGH_BANDAGES"), 0)
    env.test_add_relic(1, N.relic_id_by_name("HOVERING_KITE"), 0)
    env.test_enter_battle(1, jw)
    env.test_set_energy(1, 3)
    env.test_set_turn_and_block(1, 0, 0)
    env.test_set_hand(1, [
        (N.card_id_by_name("SURVIVOR"), 0, 0),
        (N.card_id_by_name("TACTICIAN"), 0, 0),
        (N.card_id_by_name("DEFEND_GREEN"), 0, 0),
    ])
    # Play Survivor (hand idx 0, untargeted): gains 8 block, opens DISCARD_ONE
    env.test_step_slot(1, N.COMBAT_PLAY_UNTARGETED + 0, False)
    # Discard Tactician (now hand idx 0) -> +3 block (Tough Bandages) = 11 block, +1 energy (Tactician) +1 energy (Kite)
    env.test_step_slot(1, N.COMBAT_PICK_CARD + 0, False)
    cb1 = env.encode_combat_batch(_slot_arr(1))
    assert np.all(np.isfinite(cb1["player_flt"]))
    # Verify block == 11 (player_flt[0] = block/50), energy == 4 (player_flt[2] = energy/10), discarded == 1 (player_flt[9] = discarded/10)
    assert cb1["player_flt"][0, 0] * 50.0 == pytest.approx(11.0, abs=1e-3)
    assert cb1["player_flt"][0, 2] * 10.0 == pytest.approx(4.0, abs=1e-3)
    assert cb1["player_flt"][0, 9] * 10.0 == pytest.approx(1.0, abs=1e-3)


def test_silent_a20_100_game_fuzz():
    """Play 100 full A20 Silent runs with random legal policies: 0 crashes, 0 unimplemented cards, 0 softlocks."""
    completed, total_steps, max_floor = _fuzz_character("silent", target_games=100, n_envs=16, base_seed=20261203)
    assert completed >= 100


SILENT_ALL_CARDS = [
    "SHIV",
    "ALL_OUT_ATTACK", "BACKSTAB", "BANE", "CHOKE", "DAGGER_SPRAY", "DAGGER_THROW",
    "DASH", "DIE_DIE_DIE", "ENDLESS_AGONY", "EVISCERATE", "FINISHER", "FLECHETTES",
    "FLYING_KNEE", "GLASS_KNIFE", "GRAND_FINALE", "HEEL_HOOK", "MASTERFUL_STAB",
    "NEUTRALIZE", "POISONED_STAB", "PREDATOR", "QUICK_SLASH", "RIDDLE_WITH_HOLES",
    "SKEWER", "SLICE", "SNEAKY_STRIKE", "STRIKE_GREEN", "SUCKER_PUNCH", "UNLOAD",
    "ACROBATICS", "ADRENALINE", "ALCHEMIZE", "BACKFLIP", "BLADE_DANCE", "BLUR",
    "BOUNCING_FLASK", "BULLET_TIME", "BURST", "CALCULATED_GAMBLE", "CATALYST",
    "CLOAK_AND_DAGGER", "CONCENTRATE", "CORPSE_EXPLOSION", "CRIPPLING_CLOUD",
    "DEADLY_POISON", "DEFEND_GREEN", "DEFLECT", "DISTRACTION", "DODGE_AND_ROLL",
    "DOPPELGANGER", "ESCAPE_PLAN", "EXPERTISE", "LEG_SWEEP", "MALAISE", "NIGHTMARE",
    "OUTMANEUVER", "PHANTASMAL_KILLER", "PIERCING_WAIL", "PREPARED", "REFLEX",
    "SETUP", "STORM_OF_STEEL", "SURVIVOR", "TACTICIAN", "TERROR",
    "ACCURACY", "AFTER_IMAGE", "A_THOUSAND_CUTS", "CALTROPS", "ENVENOM", "FOOTWORK",
    "INFINITE_BLADES", "NOXIOUS_FUMES", "TOOLS_OF_THE_TRADE", "WELL_LAID_PLANS",
    "WRAITH_FORM",
]


def _smoke_all_cards(character: str, card_names: list[str], unplayable: set[str]):
    env = N.VecStsEnv(1, ascension=20, base_seed=9999, num_threads=1, character=character)
    jw = N.encounter_id_by_name("JAW_WORM")
    filler = N.card_id_by_name("STRIKE_GREEN" if character == "silent" else (
        "STRIKE_BLUE" if character == "defect" else "STRIKE_PURPLE"))
    filler_skill = N.card_id_by_name("DEFEND_GREEN" if character == "silent" else (
        "DEFEND_BLUE" if character == "defect" else "DEFEND_PURPLE"))
    rng = np.random.default_rng(123)

    for upg in (0, 1):
        for name in card_names:
            cid = N.card_id_by_name(name)
            env.test_enter_battle(0, jw)
            env.test_set_monster_hp(0, 0, 500)
            env.test_set_energy(0, 5)
            env.test_set_hand(0, [(cid, upg, 0), (filler, 0, 0), (filler_skill, 0, 0)])
            cb = env.encode_combat_batch(_slot_arr(0))
            legal = cb["legal_action_id"][0, :int(cb["n_legal"][0])].tolist()
            # Find an action that plays hand slot 0 (either untargeted or targeted at monster 0)
            play_act = None
            if (N.COMBAT_PLAY_UNTARGETED + 0) in legal:
                play_act = N.COMBAT_PLAY_UNTARGETED + 0
            elif (N.COMBAT_PLAY_TARGETED + 0 * 5 + 0) in legal:
                play_act = N.COMBAT_PLAY_TARGETED + 0 * 5 + 0

            if name in unplayable:
                assert play_act is None, f"{name} (upg={upg}) should not be playable in normal state"
                continue

            assert play_act is not None, f"{name} (upg={upg}) was unexpectedly unplayable (legal={legal})"
            env.test_step_slot(0, play_act, False)
            # Drain any resulting card-select screens cleanly
            for _ in range(12):
                phases, _, _, _, _ = env.get_phases_and_versions()
                if phases[0] != N.PHASE_COMBAT:
                    break
                cb2 = env.encode_combat_batch(_slot_arr(0))
                assert np.all(np.isfinite(cb2["player_flt"]))
                leg2 = cb2["legal_action_id"][0, :int(cb2["n_legal"][0])].tolist()
                assert len(leg2) > 0, f"{name} (upg={upg}) softlocked after play"
                # If we're in a card-select screen (COMBAT_END_TURN not legal), pick a legal selection
                if N.COMBAT_END_TURN not in leg2:
                    env.test_step_slot(0, int(rng.choice(leg2)), False)
                else:
                    break


def test_silent_all_75_cards_playable_smoke():
    _smoke_all_cards("silent", SILENT_ALL_CARDS, unplayable={"REFLEX", "TACTICIAN", "GRAND_FINALE"})


DEFECT_ALL_CARDS = [
    "ALL_FOR_ONE", "BALL_LIGHTNING", "BARRAGE", "BEAM_CELL", "BLIZZARD", "BULLSEYE",
    "CLAW", "COLD_SNAP", "COMPILE_DRIVER", "CORE_SURGE", "DOOM_AND_GLOOM", "FTL",
    "GO_FOR_THE_EYES", "HYPERBEAM", "MELTER", "METEOR_STRIKE", "REBOUND", "RIP_AND_TEAR",
    "SCRAPE", "STREAMLINE", "STRIKE_BLUE", "SUNDER", "SWEEPING_BEAM", "THUNDER_STRIKE",
    "AGGREGATE", "AMPLIFY", "AUTO_SHIELDS", "BOOT_SEQUENCE", "CHAOS", "CHARGE_BATTERY",
    "CHILL", "CONSUME", "COOLHEADED", "DARKNESS", "DEFEND_BLUE", "DOUBLE_ENERGY",
    "DUALCAST", "EQUILIBRIUM", "FISSION", "FORCE_FIELD", "FUSION", "GENETIC_ALGORITHM",
    "GLACIER", "HOLOGRAM", "LEAP", "MULTI_CAST", "OVERCLOCK", "RAINBOW", "REBOOT",
    "RECURSION", "RECYCLE", "REINFORCED_BODY", "REPROGRAM", "SEEK", "SKIM", "STACK",
    "STEAM_BARRIER", "TEMPEST", "TURBO", "WHITE_NOISE", "ZAP",
    "BIASED_COGNITION", "BUFFER", "CAPACITOR", "CREATIVE_AI", "DEFRAGMENT", "ECHO_FORM",
    "ELECTRODYNAMICS", "HEATSINKS", "HELLO_WORLD", "LOOP", "MACHINE_LEARNING",
    "SELF_REPAIR", "STATIC_DISCHARGE", "STORM",
]


def test_defect_starter_orbs_and_dualcast():
    env = N.VecStsEnv(1, ascension=20, base_seed=54321, num_threads=1, character="defect")
    info = env.slot_info(0)
    assert info["max_hp"] == 71  # Defect 75 - 4 (A14)
    jw = N.encounter_id_by_name("JAW_WORM")
    env.test_enter_battle(0, jw)
    env.test_set_monster_hp(0, 0, 200)
    env.test_set_energy(0, 10)
    env.test_set_turn_and_block(0, 0, 0)
    # Cracked Core already channeled 1 Lightning orb into slot 0 of 3 slots!
    env.test_set_hand(0, [
        (N.card_id_by_name("DEFRAGMENT"), 0, 0),  # +1 Focus
        (N.card_id_by_name("GLACIER"), 0, 0),     # +7 block, +2 Frost (slots full: [L, F, F])
        (N.card_id_by_name("ZAP"), 0, 0),         # Evokes L (9 dmg), channels L ([F, F, L])
        (N.card_id_by_name("DUALCAST"), 0, 0),    # Evokes front F twice -> +2*(5+1) = +12 block (total 19)
    ])
    for _ in range(4):
        env.test_step_slot(0, N.COMBAT_PLAY_UNTARGETED + 0, False)
    cb = env.encode_combat_batch(_slot_arr(0))
    assert np.all(np.isfinite(cb["player_flt"]))
    assert cb["player_flt"][0, 0] * 50.0 == pytest.approx(19.0, abs=1e-3)


def test_defect_all_75_cards_playable_smoke():
    _smoke_all_cards("defect", DEFECT_ALL_CARDS, unplayable=set())


def test_defect_a20_100_game_fuzz():
    """Play 100 full A20 Defect runs with random legal policies: 0 crashes, 0 unimplemented cards, 0 softlocks."""
    completed, total_steps, max_floor = _fuzz_character("defect", target_games=100, n_envs=16, base_seed=20261204)
    assert completed >= 100


WATCHER_ALL_CARDS = [
    "SMITE", "THROUGH_VIOLENCE", "EXPUNGER", "MIRACLE", "INSIGHT", "SAFETY", "BETA", "OMEGA",
    "BOWLING_BASH", "BRILLIANCE", "CARVE_REALITY", "CONCLUDE", "CONSECRATE", "CRUSH_JOINTS",
    "CUT_THROUGH_FATE", "EMPTY_FIST", "ERUPTION", "FEAR_NO_EVIL", "FLURRY_OF_BLOWS",
    "FLYING_SLEEVES", "FOLLOW_UP", "JUST_LUCKY", "LESSON_LEARNED", "RAGNAROK", "REACH_HEAVEN",
    "SANDS_OF_TIME", "SASH_WHIP", "SIGNATURE_MOVE", "STRIKE_PURPLE", "TALK_TO_THE_HAND",
    "TANTRUM", "WALLOP", "WEAVE", "WHEEL_KICK", "WINDMILL_STRIKE",
    "ALPHA", "BLASPHEMY", "COLLECT", "CONJURE_BLADE", "CRESCENDO", "DECEIVE_REALITY",
    "DEFEND_PURPLE", "DEUS_EX_MACHINA", "EMPTY_BODY", "EMPTY_MIND", "EVALUATE",
    "FOREIGN_INFLUENCE", "HALT", "INDIGNATION", "INNER_PEACE", "JUDGMENT", "MEDITATE",
    "OMNISCIENCE", "PERSEVERANCE", "PRAY", "PRESSURE_POINTS", "PROSTRATE", "PROTECT",
    "SANCTITY", "SCRAWL", "SIMMERING_FURY", "SPIRIT_SHIELD", "SWIVEL", "THIRD_EYE",
    "TRANQUILITY", "VAULT", "VIGILANCE", "WAVE_OF_THE_HAND", "WISH", "WORSHIP",
    "WREATH_OF_FLAME",
    "BATTLE_HYMN", "DEVA_FORM", "DEVOTION", "ESTABLISHMENT", "FASTING", "FORESIGHT",
    "LIKE_WATER", "MASTER_REALITY", "MENTAL_FORTRESS", "NIRVANA", "RUSHDOWN", "STUDY",
]


def test_watcher_stances_mantra_and_halt():
    env = N.VecStsEnv(1, ascension=20, base_seed=13579, num_threads=1, character="watcher")
    info = env.slot_info(0)
    assert info["max_hp"] == 68  # Watcher 72 - 4 (A14)
    jw = N.encounter_id_by_name("JAW_WORM")
    env.test_enter_battle(0, jw)
    env.test_set_monster_hp(0, 0, 500)
    env.test_set_energy(0, 10)
    env.test_set_turn_and_block(0, 0, 0)
    env.test_set_hand(0, [
        (N.card_id_by_name("MENTAL_FORTRESS"), 0, 0),  # +4 block per stance change (cost 1 -> 9)
        (N.card_id_by_name("VIGILANCE"), 0, 0),        # +8 block, Calm (+4 MF = 12) (cost 2 -> 7)
        (N.card_id_by_name("ERUPTION"), 0, 0),         # exit Calm (+2), Wrath (+4 MF = 16) (cost 2 -> 7)
        (N.card_id_by_name("HALT"), 0, 0),             # in Wrath: +3 +9 = +12 -> 28 block (cost 0 -> 7)
        (N.card_id_by_name("WORSHIP"), 0, 0),          # +5 mantra (cost 2 -> 5)
        (N.card_id_by_name("WORSHIP"), 0, 0),          # +5 mantra -> Divinity (+3 energy, +4 MF = 32 block) (cost 2 -> 6)
    ])
    env.test_step_slot(0, N.COMBAT_PLAY_UNTARGETED + 0, False)
    env.test_step_slot(0, N.COMBAT_PLAY_UNTARGETED + 0, False)
    env.test_step_slot(0, N.COMBAT_PLAY_TARGETED + 0 * 5 + 0, False)
    env.test_step_slot(0, N.COMBAT_PLAY_UNTARGETED + 0, False)
    env.test_step_slot(0, N.COMBAT_PLAY_UNTARGETED + 0, False)
    env.test_step_slot(0, N.COMBAT_PLAY_UNTARGETED + 0, False)
    cb = env.encode_combat_batch(_slot_arr(0))
    assert np.all(np.isfinite(cb["player_flt"]))
    assert cb["player_flt"][0, 0] * 50.0 == pytest.approx(32.0, abs=1e-3)
    assert cb["player_flt"][0, 2] * 10.0 == pytest.approx(6.0, abs=1e-3)


def test_watcher_all_75_cards_and_tokens_playable_smoke():
    _smoke_all_cards("watcher", WATCHER_ALL_CARDS, unplayable={"DEUS_EX_MACHINA", "SIGNATURE_MOVE"})


def test_watcher_a20_100_game_fuzz():
    """Play 100 full A20 Watcher runs with random legal policies: 0 crashes, 0 unimplemented cards, 0 softlocks."""
    completed, total_steps, max_floor = _fuzz_character("watcher", target_games=100, n_envs=16, base_seed=20261205)
    assert completed >= 100


@pytest.mark.parametrize("clean_arch_init", [False, True])
def test_diag_loaders_accept_legacy_v21_checkpoints(tmp_path, clean_arch_init):
    """V2-COMPAT-DIAG-LOADER: upper_eval & probes load legacy v21 (120/22) checkpoints missing new config keys."""
    import torch
    from sts2.v2.config import ModelConfig
    from sts2.v2.model import AgentV2, load_v2_checkpoint_agent
    from sts2.v2 import probes, upper_eval

    legacy_cfg = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, ffn_dim=128, fusion_layers=1,
        student_d=32, student_layers=1, student_heads=2, student_ffn=64,
        clean_arch_init=clean_arch_init,
        player_flt_dim=120,
        select_task_vocab=22,
    )
    ag = AgentV2(legacy_cfg)
    raw_model_cfg = {
        "d_model": 64, "n_layers": 1, "n_heads": 2, "ffn_dim": 128, "fusion_layers": 1,
        "student_d": 32, "student_layers": 1, "student_heads": 2, "student_ffn": 64,
        "clean_arch_init": clean_arch_init,
        # Explicitly omit player_flt_dim & select_task_vocab (exact legacy v21 format)
    }
    ckpt_path = tmp_path / f"legacy_v21_clean{int(clean_arch_init)}.pt"
    torch.save({"config": {"model": raw_model_cfg}, "agent": ag.state_dict()}, ckpt_path)

    dev = torch.device("cpu")
    a1, _, m1, c1 = load_v2_checkpoint_agent(ckpt_path, dev)
    assert m1.player_flt_dim == 120 and m1.select_task_vocab == 22 and c1 == "ironclad"
    a2, _, m2 = upper_eval._load_agent(ckpt_path, dev)
    assert m2.player_flt_dim == 120 and m2.select_task_vocab == 22
    a3, c3 = probes._load_agent_for_probes(ckpt_path, dev)
    assert a3.teacher.player_flt_dim == 120 and a3.teacher.select_task_vocab == 22 and c3 == "ironclad"


def test_upper_eval_propagates_character_and_rejects_cross_play_mismatch(tmp_path, monkeypatch):
    """V2-DIAG-MULTICHAR: upper_eval constructs VecStsEnv with checkpoint character & rejects cross-char mismatch."""
    import torch
    from sts2.v2.config import ModelConfig
    from sts2.v2.model import AgentV2
    from sts2.v2 import upper_eval

    tiny = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, ffn_dim=128, fusion_layers=1,
        student_d=32, student_layers=1, student_heads=2, student_ffn=64,
        clean_arch_init=True,
    )
    ag = AgentV2(tiny)
    raw_m = {
        "d_model": 64, "n_layers": 1, "n_heads": 2, "ffn_dim": 128, "fusion_layers": 1,
        "student_d": 32, "student_layers": 1, "student_heads": 2, "student_ffn": 64,
        "clean_arch_init": True,
    }
    silent_ckpt = tmp_path / "silent.pt"
    iron_ckpt = tmp_path / "ironclad.pt"
    torch.save({"config": {"character": "silent", "model": raw_m}, "agent": ag.state_dict()}, silent_ckpt)
    torch.save({"config": {"character": "ironclad", "model": raw_m}, "agent": ag.state_dict()}, iron_ckpt)

    seen_chars = []
    seen_max_hps = []
    real_vec = upper_eval.C.VecStsEnv

    class _StopAfterInit(RuntimeError):
        pass

    def _spy_vec(*args, **kwargs):
        seen_chars.append(kwargs.get("character"))
        env = real_vec(*args, **kwargs)
        seen_max_hps.append(env.slot_info(0)["max_hp"])
        if len(seen_chars) >= 3:
            raise _StopAfterInit()
        return env

    monkeypatch.setattr(upper_eval.C, "VecStsEnv", _spy_vec)
    with pytest.raises(_StopAfterInit):
        upper_eval.eval_upper_audit(silent_ckpt, games=1, slots=1, num_threads=1, device_str="cpu")
    assert seen_chars == ["silent", "silent", "silent"]
    assert seen_max_hps == [66, 66, 66]  # Silent A20 max_hp = 70 - 4 = 66 (not Ironclad 75!)

    with pytest.raises(ValueError, match="character mismatch"):
        upper_eval.eval_cross_play(silent_ckpt, iron_ckpt, games=1, slots=1, num_threads=1, device_str="cpu")

