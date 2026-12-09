import unittest
import numpy as np

import sts_v2_native as C


def _slot_arr(idx: int) -> np.ndarray:
    return np.array([idx], dtype=np.int32)


class TestV2ObsAndEnv(unittest.TestCase):
    def test_inventory_keeps_real_terminal_deck_across_auto_reset(self):
        cfg = C.RewardConfig()
        cfg.max_episode_steps = 1
        recording = C.VecStsEnv(2, 20, 921, 2, cfg)
        control = C.VecStsEnv(2, 20, 921, 2, cfg)
        recording.enable_inventory()
        for env in (recording, control):
            env.test_add_card(0, C.card_id_by_name("BASH"), 1, 0)
            env.test_add_relic(0, C.relic_id_by_name("PEN_NIB"), 4)
        before = recording.inventory_rows()[0]
        self.assertIn(("Bash", 1), before["deck"])
        self.assertIn("Pen Nib", before["relics"])
        choices = control.encode_upper_batch(np.arange(2, dtype=np.int32))["legal_action_id"][:, 0].copy()
        for observed, plain in zip(recording.step_all(choices, True), control.step_all(choices, True)):
            np.testing.assert_array_equal(observed, plain)
        self.assertEqual(recording.drain_completed(), control.drain_completed())
        live, last, _, _ = recording.inventory_rows()
        self.assertEqual((last["result"], last["slot"], last["seed"]), ("truncated", 0, before["seed"]))
        self.assertEqual(last["relics"], before["relics"])
        self.assertIn(("Bash", 1), last["deck"])
        self.assertNotIn(("Bash", 1), live["deck"])
        self.assertNotEqual(live["seed"], last["seed"])

    def test_obs1015_1_unclamped_hp_and_separate_tokens(self):
        env = C.VecStsEnv(4, ascension=20, base_seed=101, num_threads=2)
        # 40/80 vs 50/100 on overworld
        env.test_set_hp(0, 40, 80)
        env.test_set_hp(1, 50, 100)
        u = env.encode_upper_batch(np.array([0, 1], dtype=np.int32))
        self.assertAlmostEqual(float(u["hp_cur_flt"][0, 2]), 0.5, places=5)
        self.assertAlmostEqual(float(u["hp_cur_flt"][1, 2]), 0.5, places=5)
        self.assertAlmostEqual(float(u["hp_cur_flt"][0, 0]), 0.40, places=5)
        self.assertAlmostEqual(float(u["hp_cur_flt"][1, 0]), 0.50, places=5)
        self.assertAlmostEqual(float(u["hp_max_flt"][0, 0]), 0.80, places=5)
        self.assertAlmostEqual(float(u["hp_max_flt"][1, 0]), 1.00, places=5)

        # 200/250 vs 250/250 across overworld, combat, and exit anchor
        env.test_set_hp(2, 200, 250)
        env.test_set_hp(3, 250, 250)
        u2 = env.encode_upper_batch(np.array([2, 3], dtype=np.int32))
        self.assertAlmostEqual(float(u2["hp_cur_flt"][0, 0]), 2.0, places=5)
        self.assertAlmostEqual(float(u2["hp_max_flt"][0, 0]), 2.5, places=5)
        self.assertAlmostEqual(float(u2["hp_cur_flt"][0, 2]), 0.8, places=5)
        self.assertAlmostEqual(float(u2["hp_cur_flt"][1, 0]), 2.5, places=5)
        self.assertAlmostEqual(float(u2["hp_cur_flt"][1, 2]), 1.0, places=5)

        jw = C.encounter_id_by_name("JAW_WORM")
        env.test_enter_battle(2, jw)
        env.test_enter_battle(3, jw)
        c2 = env.encode_combat_batch(np.array([2, 3], dtype=np.int32))
        self.assertAlmostEqual(float(c2["hp_cur_flt"][0, 2]), 0.8, places=5)
        self.assertAlmostEqual(float(c2["hp_cur_flt"][1, 2]), 1.0, places=5)
        self.assertAlmostEqual(float(c2["hp_max_flt"][0, 0]), 2.5, places=5)

        e2 = env.encode_exit_batch(np.array([2, 3], dtype=np.int32))
        self.assertAlmostEqual(float(e2["hp_cur_flt"][0, 2]), 0.8, places=5)
        self.assertAlmostEqual(float(e2["hp_cur_flt"][1, 2]), 1.0, places=5)

    def test_obs1015_2_pen_nib_and_lizard_tail_unified(self):
        env = C.VecStsEnv(3, ascension=20, base_seed=202, num_threads=2)
        pen = C.relic_id_by_name("PEN_NIB")
        tail = C.relic_id_by_name("LIZARD_TAIL")
        jw = C.encounter_id_by_name("JAW_WORM")

        # Slot 0: no Pen Nib. Slot 1: Pen Nib at 0 stacks. Slot 2: Pen Nib at 9 stacks + Lizard Tail available.
        env.test_add_relic(1, pen, 0)
        env.test_add_relic(2, pen, 9)
        env.test_add_relic(2, tail, 1)

        u = env.encode_upper_batch(np.array([0, 1, 2], dtype=np.int32))
        # Slot 0 should not have pen+1 in rcounter_id; Slot 1 MUST emit pen+1 even at 0!
        self.assertNotIn(pen + 1, list(u["rcounter_id"][0, :u["n_rcounters"][0]]))
        ids1 = list(u["rcounter_id"][1, :u["n_rcounters"][1]])
        self.assertIn(pen + 1, ids1)
        pidx1 = ids1.index(pen + 1)
        self.assertAlmostEqual(float(u["rcounter_flt"][1, pidx1, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(u["rcounter_flt"][1, pidx1, 2]), 0.0, places=5)  # not ready
        self.assertAlmostEqual(float(u["rcounter_flt"][1, pidx1, 3]), 1.0, places=5)  # is_zero

        # Compare Pen Nib 9 & Lizard Tail 1 across Overworld, Live Combat (-1 sentinel), and Exit Anchor!
        ids2_over = list(u["rcounter_id"][2, :u["n_rcounters"][2]])
        p2_over = u["rcounter_flt"][2, ids2_over.index(pen + 1)]
        t2_over = u["rcounter_flt"][2, ids2_over.index(tail + 1)]
        self.assertAlmostEqual(float(p2_over[0]), 0.9, places=5)
        self.assertAlmostEqual(float(p2_over[2]), 1.0, places=5)  # ready!
        self.assertAlmostEqual(float(t2_over[0]), 0.1, places=5)  # 1.0 / 10.0
        self.assertAlmostEqual(float(t2_over[2]), 1.0, places=5)  # revive ready!

        env.test_enter_battle(2, jw)
        # In battle, Pen Nib at 9 stacks uses native -1 sentinel!
        self.assertEqual(env.slot_info(2)["pen_nib_counter"], -1)
        cb = env.encode_combat_batch(_slot_arr(2))
        ex = env.encode_exit_batch(_slot_arr(2))

        for name, obs in [("combat", cb), ("exit", ex)]:
            ids = list(obs["rcounter_id"][0, :obs["n_rcounters"][0]])
            pf = obs["rcounter_flt"][0, ids.index(pen + 1)]
            tf = obs["rcounter_flt"][0, ids.index(tail + 1)]
            np.testing.assert_allclose(pf, p2_over, atol=1e-6, err_msg=f"Pen Nib mismatch in {name}")
            np.testing.assert_allclose(tf, t2_over, atol=1e-6, err_msg=f"Lizard Tail mismatch in {name}")

        # Test spent Lizard Tail (0)
        env.test_set_relic_counter(2, tail, 0)
        cb_spent = env.encode_combat_batch(_slot_arr(2))
        ids_s = list(cb_spent["rcounter_id"][0, :cb_spent["n_rcounters"][0]])
        self.assertIn(tail + 1, ids_s)
        tf_s = cb_spent["rcounter_flt"][0, ids_s.index(tail + 1)]
        self.assertAlmostEqual(float(tf_s[0]), 0.0, places=5)
        self.assertAlmostEqual(float(tf_s[2]), 0.0, places=5)

    def test_obs1015_3_known_draw_top_and_redeterminize(self):
        env = C.VecStsEnv(2, ascension=20, base_seed=303, num_threads=1)
        jw = C.encounter_id_by_name("JAW_WORM")
        headbutt = C.card_id_by_name("HEADBUTT")
        strike = C.card_id_by_name("STRIKE_RED")
        defend = C.card_id_by_name("DEFEND_RED")

        env.test_enter_battle(0, jw)
        env.test_set_energy(0, 5)
        env.test_set_hand(0, [(headbutt, 0, 0), (headbutt, 0, 0)])
        env.test_set_discard(0, [(strike, 0), (defend, 0)])
        env.clone_slot(0, 1)

        # Slot 0: Headbutt Strike then Headbutt Defend -> top is [Defend, Strike]
        # Slot 1: Headbutt Defend then Headbutt Strike -> top is [Strike, Defend]
        for slot, order in [(0, [strike, defend]), (1, [defend, strike])]:
            for target_card in order:
                # Play Headbutt (hand 0) on monster 0
                env.test_step_slot(slot, C.COMBAT_PLAY_TARGETED + 0 * 5 + 0, False)
                obs = env.encode_combat_batch(_slot_arr(slot))
                nsel = int(obs["n_select"][0])
                sel_ids = list(obs["select_id"][0, :nsel])
                pick_idx = sel_ids.index(target_card)
                env.test_step_slot(slot, C.COMBAT_PICK_CARD + pick_idx, False)

        obs01 = env.encode_combat_batch(np.array([0, 1], dtype=np.int32))
        self.assertGreaterEqual(int(obs01["n_known_top"][0]), 2)
        self.assertEqual(list(obs01["known_top_id"][0, :2]), [defend, strike])
        self.assertEqual(list(obs01["known_top_id"][1, :2]), [strike, defend])

        # Verify redeterminizePreserveKnown NEVER scrambles knownDrawTop!
        for nonce in range(1, 15):
            env.test_redeterminize_slot(0, nonce * 99991)
            obs_after = env.encode_combat_batch(_slot_arr(0))
            self.assertEqual(list(obs_after["known_top_id"][0, :2]), [defend, strike])

    def test_obs1015_4_rampage_per_instance_damage(self):
        env = C.VecStsEnv(1, ascension=20, base_seed=404, num_threads=1)
        jw = C.encounter_id_by_name("JAW_WORM")
        rampage = C.card_id_by_name("RAMPAGE")
        env.test_enter_battle(0, jw)
        env.test_set_energy(0, 5)
        env.test_set_hand(0, [(rampage, 0, 0), (rampage, 0, 10)])

        obs = env.encode_combat_batch(_slot_arr(0))
        # hand_flt[:, 6] is base_dmg / 50.0 -> 8/50 and 18/50
        self.assertAlmostEqual(float(obs["hand_flt"][0, 0, 6]), 8.0 / 50.0, places=5)
        self.assertAlmostEqual(float(obs["hand_flt"][0, 1, 6]), 18.0 / 50.0, places=5)

        hp_before = env.slot_info(0)["monster_hp"][0]
        env.test_step_slot(0, C.COMBAT_PLAY_TARGETED + 0 * 5 + 0, False)
        hp_after_0 = env.slot_info(0)["monster_hp"][0]
        self.assertEqual(hp_before - hp_after_0, 8)
        # Remaining Rampage (now hand slot 0) has +10 growth -> deals 18 damage!
        env.test_step_slot(0, C.COMBAT_PLAY_TARGETED + 0 * 5 + 0, False)
        hp_after_1 = env.slot_info(0)["monster_hp"][0]
        self.assertEqual(hp_after_0 - hp_after_1, 18)

    def test_obs1015_5_bottled_relics(self):
        env = C.VecStsEnv(2, ascension=20, base_seed=505, num_threads=1)
        uppercut = C.card_id_by_name("UPPERCUT")
        bash = C.card_id_by_name("BASH")
        idx_u = env.test_add_card(0, uppercut, 0, 0)
        env.clone_slot(0, 1)

        # Find Bash index in deck
        p0 = env.encode_static_prefixes(_slot_arr(0))
        deck_ids = list(p0["deck_id"][0, :p0["n_deck"][0]])
        idx_bash = deck_ids.index(bash)

        env.test_bottle_card(0, 0, idx_bash)  # Bottle Flame -> Bash
        env.test_bottle_card(1, 0, idx_u)     # Bottle Flame -> Uppercut

        p = env.encode_static_prefixes(np.array([0, 1], dtype=np.int32))
        self.assertAlmostEqual(float(p["deck_flt"][0, idx_bash, 2]), 1.0)
        self.assertAlmostEqual(float(p["deck_flt"][0, idx_u, 2]), 0.0)
        self.assertAlmostEqual(float(p["deck_flt"][1, idx_bash, 2]), 0.0)
        self.assertAlmostEqual(float(p["deck_flt"][1, idx_u, 2]), 1.0)

    def test_obs1015_6_potion_slot_invariance(self):
        env = C.VecStsEnv(2, ascension=20, base_seed=606, num_threads=1)
        jw = C.encounter_id_by_name("JAW_WORM")
        fire = C.potion_id_by_name("Fire Potion")
        env.test_enter_battle(0, jw)
        env.clone_slot(0, 1)
        env.test_set_potions(0, [fire, 1], capacity=2)
        env.test_set_potions(1, [1, fire], capacity=2)

        ex = env.encode_exit_batch(np.array([0, 1], dtype=np.int32))
        # Resources potion_set_id MUST be bit-for-bit identical!
        np.testing.assert_array_equal(ex["potion_set_id"][0], ex["potion_set_id"][1])
        np.testing.assert_array_equal(ex["res_flt"][0], ex["res_flt"][1])

        # Live combat legal actions MUST reference physical slots 0 vs 1 respectively!
        cb = env.encode_combat_batch(np.array([0, 1], dtype=np.int32))
        acts0 = set(cb["legal_action_id"][0, :cb["n_legal"][0]].tolist())
        acts1 = set(cb["legal_action_id"][1, :cb["n_legal"][1]].tolist())
        self.assertIn(C.COMBAT_POT_TARGETED + 0 * 5 + 0, acts0)
        self.assertNotIn(C.COMBAT_POT_TARGETED + 1 * 5 + 0, acts0)
        self.assertIn(C.COMBAT_POT_TARGETED + 1 * 5 + 0, acts1)
        self.assertNotIn(C.COMBAT_POT_TARGETED + 0 * 5 + 0, acts1)

    def test_a20_heart_burning_elite_berserk_runic_dome(self):
        env = C.VecStsEnv(2, ascension=20, base_seed=707, num_threads=2)
        # Burning elite visible in Act 1 map
        info = env.slot_info(0)
        self.assertGreaterEqual(info["burning_x"], 0)
        self.assertGreaterEqual(info["burning_y"], 0)
        p = env.encode_static_prefixes(_slot_arr(0))
        b_idx = info["burning_y"] * 7 + info["burning_x"]
        self.assertAlmostEqual(float(p["map_flt"][0, b_idx, 12]), 1.0)
        self.assertAlmostEqual(float(p["map_flt"][0, b_idx, 13 + info["burning_buff"]]), 1.0)

        # Enter Act 4 -> Corrupt Heart (800 HP unclamped, Beat of Death, Invincible!)
        env.test_set_keys(0, True, True, True)
        env.test_transition_act(0, 4)
        self.assertEqual(env.slot_info(0)["act"], 4)
        heart = C.encounter_id_by_name("THE_HEART")
        env.test_enter_battle(0, heart, 1)  # Room::BOSS == 4? pass default or BOSS
        cb = env.encode_combat_batch(_slot_arr(0))
        # Heart has 800 HP at A20 -> enemy_flt[0, 0, 2] == 800/200 == 4.0 (NOT clamped at 1.0!)
        self.assertGreater(float(cb["enemy_flt"][0, 0, 2]), 3.5)
        self.assertGreater(float(cb["enemy_flt"][0, 0, 4]), 3.5)

        # Berserk energy_per_turn visibility
        berserk = C.card_id_by_name("BERSERK")
        env.test_set_energy(0, 3)
        env.test_set_hand(0, [(berserk, 1, 0)])
        cb_before = env.encode_combat_batch(_slot_arr(0))
        self.assertAlmostEqual(float(cb_before["player_flt"][0, 3]), 0.3, places=5)
        env.test_step_slot(0, C.COMBAT_PLAY_UNTARGETED + 0, False)
        cb_after = env.encode_combat_batch(_slot_arr(0))
        self.assertAlmostEqual(float(cb_after["player_flt"][0, 3]), 0.4, places=5)

        # Runic Dome intent masking
        dome = C.relic_id_by_name("RUNIC_DOME")
        env.test_add_relic(1, dome, 0)
        env.test_enter_battle(1, C.encounter_id_by_name("JAW_WORM"))
        cb_dome = env.encode_combat_batch(_slot_arr(1))
        self.assertEqual(int(cb_dome["enemy_int"][0, 0, 1]), 0)  # cur_move masked
        self.assertEqual(int(cb_dome["enemy_int"][0, 0, 4]), 0)  # intent_cat masked
        self.assertAlmostEqual(float(cb_dome["enemy_flt"][0, 0, 8]), 0.0)
        self.assertAlmostEqual(float(cb_dome["enemy_flt"][0, 0, 9]), 0.0)

    def test_parallel_rollout_and_batched_mcts_stress(self):
        N = 32
        env = C.VecStsEnv(N, ascension=20, base_seed=9999, num_threads=4)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        rng = np.random.default_rng(42)

        combat_searches = 0
        for step in range(400):
            phases, versions, rooms, acts, floors = env.get_phases_and_versions()
            actions = np.zeros(N, dtype=np.int32)

            upper_ids = np.where(phases == C.PHASE_UPPER)[0].astype(np.int32)
            if len(upper_ids) > 0:
                u = env.encode_upper_batch(upper_ids)
                for k, sid in enumerate(upper_ids):
                    nl = int(u["n_legal"][k])
                    self.assertGreater(nl, 0)
                    actions[sid] = int(u["legal_action_id"][k, rng.integers(0, nl)])

            combat_ids = np.where(phases == C.PHASE_COMBAT)[0].astype(np.int32)
            if len(combat_ids) > 0:
                cb = env.encode_combat_batch(combat_ids)
                max_leg = cb["legal_action_id"].shape[1]
                # Run MCTS on every 10th step to thoroughly exercise tree expansion, backup, & stats!
                if step % 10 == 0:
                    priors = np.zeros((len(combat_ids), max_leg), dtype=np.float32)
                    for k in range(len(combat_ids)):
                        nl = int(cb["n_legal"][k])
                        priors[k, :nl] = 1.0 / max(1, nl)
                    rvals = np.full(len(combat_ids), 0.2, dtype=np.float32)
                    worlds = np.full(len(combat_ids), 4, dtype=np.int32)
                    sims = np.full(len(combat_ids), 8, dtype=np.int32)
                    mcts.begin_search(env, combat_ids, priors, rvals, worlds, sims, step + 1)
                    for _ in range(8):
                        n_mid, m_slots, m_obs, n_ex, e_slots, e_obs = mcts.select_leaves(env)
                        if n_mid == 0 and n_ex == 0:
                            break
                        mv = np.full(n_mid, 0.25, dtype=np.float32)
                        if n_mid > 0:
                            ml = m_obs["legal_action_id"].shape[1]
                            mp = np.full((n_mid, ml), 1.0 / max(1, ml), dtype=np.float32)
                        else:
                            mp = np.zeros((0, 1), dtype=np.float32)
                        ev = np.full(n_ex, 0.4, dtype=np.float32)
                        mcts.backup_leaves(env, mv, mp, ev)
                    feats, q, n = mcts.extract_root_stats(env, max_leg)
                    self.assertEqual(feats.shape, (len(combat_ids), max_leg, C.SEARCH_FEAT_DIM))
                    self.assertTrue(np.all(np.isfinite(feats)))
                    combat_searches += len(combat_ids)

                for k, sid in enumerate(combat_ids):
                    nl = int(cb["n_legal"][k])
                    self.assertGreater(nl, 0)
                    actions[sid] = int(cb["legal_action_id"][k, rng.integers(0, nl)])

            # Exit anchor slots take dummy action 0
            rewards, dones, truncs, _, _ = env.step_all(actions, True)
            self.assertTrue(np.all(np.isfinite(rewards)))

        self.assertGreater(combat_searches, 100)
        done_eps = env.drain_completed()
        self.assertGreater(len(done_eps), 5)

    def test_act3_last_chance_keys_only_in_act3(self):
        env = C.VecStsEnv(2, ascension=20, base_seed=808, num_threads=1)
        # Act 1 campfire (screenState REST_ROOM == 7) must NOT force Recall!
        env.test_set_map_pos_and_screen(0, 0, 14, 7)
        u1 = env.encode_upper_batch(_slot_arr(0))
        acts1 = set(u1["legal_action_id"][0, :u1["n_legal"][0]].tolist())
        self.assertIn(C.UPPER_CAMPFIRE + 0, acts1)  # Rest
        self.assertIn(C.UPPER_CAMPFIRE + 1, acts1)  # Smith
        self.assertIn(C.UPPER_CAMPFIRE + 2, acts1)  # Recall

        # Act 3 final campfire (y == 14) with missing Ruby Key MUST force Recall!
        env.test_transition_act(1, 3)
        env.test_set_keys(1, False, True, True)
        env.test_set_map_pos_and_screen(1, 0, 14, 7)
        u3 = env.encode_upper_batch(_slot_arr(1))
        acts3 = set(u3["legal_action_id"][0, :u3["n_legal"][0]].tolist())
        self.assertEqual(acts3, {C.UPPER_CAMPFIRE + 2})

        # Act 3 final campfire when Ruby Key is ALREADY held must NOT force Recall!
        env.test_set_keys(1, True, True, True)
        u3_has = env.encode_upper_batch(_slot_arr(1))
        acts3_has = set(u3_has["legal_action_id"][0, :u3_has["n_legal"][0]].tolist())
        self.assertIn(C.UPPER_CAMPFIRE + 0, acts3_has)
        self.assertIn(C.UPPER_CAMPFIRE + 1, acts3_has)
        self.assertNotIn(C.UPPER_CAMPFIRE + 2, acts3_has)

    def test_mcts_discovers_2card_lethal_without_handcrafted_flags(self):
        env = C.VecStsEnv(1, ascension=20, base_seed=1111, num_threads=2)
        jw = C.encounter_id_by_name("JAW_WORM")
        bash = C.card_id_by_name("BASH")
        strike = C.card_id_by_name("STRIKE_RED")
        defend = C.card_id_by_name("DEFEND_RED")

        env.test_enter_battle(0, jw)
        env.test_set_monster_hp(0, 0, 16)  # Bash (8) + Vulnerable Strike (9) = 17 >= 16 lethal! Strike (6) + Defend is NOT lethal!
        env.test_set_energy(0, 3)
        env.test_set_hand(0, [(bash, 0, 0), (strike, 0, 0), (defend, 0, 0)])

        cb = env.encode_combat_batch(_slot_arr(0))
        nl = int(cb["n_legal"][0])
        acts = cb["legal_action_id"][0, :nl].tolist()
        priors = np.full((1, nl), 1.0 / nl, dtype=np.float32)
        rvals = np.array([0.20], dtype=np.float32)

        mc = C.MctsConfig()
        mc.vl_batch = 4
        mcts = C.BatchedMctsEngine(mc)
        mcts.begin_search(env, _slot_arr(0), priors, rvals,
                          np.array([2], dtype=np.int32), np.array([16], dtype=np.int32), 42)
        found_exit = 0
        waves = 0
        for _ in range(16):
            n_mid, _, m_obs, n_ex, _, _ = mcts.select_leaves(env)
            if n_mid == 0 and n_ex == 0:
                break
            waves += 1
            found_exit += n_ex
            mv = np.full(n_mid, 0.20, dtype=np.float32)  # mid-combat value = 0.20
            if n_mid > 0:
                ml = m_obs["legal_action_id"].shape[1]
                mp = np.full((n_mid, ml), 1.0 / max(1, ml), dtype=np.float32)
            else:
                mp = np.zeros((0, 1), dtype=np.float32)
            ev = np.full(n_ex, 0.60, dtype=np.float32)   # victory exit value = 0.60
            mcts.backup_leaves(env, mv, mp, ev)

        self.assertGreater(found_exit, 0)
        self.assertLessEqual(waves, 10)  # vl_batch=4 collapses 16 sequential iters into <=10 waves!
        feats, q, n = mcts.extract_root_stats(env, nl)
        self.assertEqual(int(n[0].sum()), 32)
        idx_bash = acts.index(C.COMBAT_PLAY_TARGETED + 0 * 5 + 0)
        idx_defend = acts.index(C.COMBAT_PLAY_UNTARGETED + 2)
        idx_end = acts.index(C.COMBAT_END_TURN)
        # MCTS MUST back up higher Q to Bash than to Defend or End Turn!
        self.assertGreater(float(q[0, idx_bash]), float(q[0, idx_defend]) + 0.1)
        self.assertGreater(float(q[0, idx_bash]), float(q[0, idx_end]) + 0.1)

    def test_exhaust_many_purity_respects_limit(self):
        env = C.VecStsEnv(2, ascension=20, base_seed=1212, num_threads=1)
        jw = C.encounter_id_by_name("JAW_WORM")
        purity = C.card_id_by_name("PURITY")
        strike = C.card_id_by_name("STRIKE_RED")
        defend = C.card_id_by_name("DEFEND_RED")

        # Purity (unupgraded) has limit=3 AND canPickAnyNumber=True; hand has 5 remaining cards.
        for s in (0, 1):
            env.test_enter_battle(s, jw)
            env.test_set_energy(s, 3)
            env.test_set_hand(s, [(purity, 0, 0), (strike, 0, 0), (strike, 0, 0), (defend, 0, 0), (defend, 0, 0), (defend, 0, 0)])

        # Play Purity on both slots (untargeted hand idx 0)
        play_purity = C.COMBAT_PLAY_UNTARGETED + 0
        env.step_all(np.array([play_purity, play_purity], dtype=np.int32), True)

        # Slot 0: pick 3 cards -> auto-executes at maxPick=3 (never allows 4th pick > limit=3!)
        # Slot 1: pick 1 card then CONFIRM_SELECT -> exhausts 1 card cleanly!
        env.step_all(np.array([C.COMBAT_PICK_CARD + 0, C.COMBAT_PICK_CARD + 0], dtype=np.int32), True)
        env.step_all(np.array([C.COMBAT_PICK_CARD + 1, C.COMBAT_CONFIRM_SELECT], dtype=np.int32), True)
        cb_mid = env.encode_combat_batch(_slot_arr(0))
        self.assertEqual(int(cb_mid["n_select"][0]), 5)
        # Slot 0 picks 3rd card -> auto-confirms, leaves CARD_SELECT with 2 cards left in hand!
        cb1 = env.encode_combat_batch(_slot_arr(1))
        self.assertEqual(int(cb1["n_select"][0]), 0)
        self.assertEqual(int(cb1["n_hand"][0]), 4)

        env.step_all(np.array([C.COMBAT_PICK_CARD + 2, C.COMBAT_END_TURN], dtype=np.int32), True)
        cb0 = env.encode_combat_batch(_slot_arr(0))
        self.assertEqual(int(cb0["n_select"][0]), 0)
        self.assertEqual(int(cb0["n_hand"][0]), 2)

    def test_turn0_instant_victory_neows_lament_mercury_hourglass(self):
        env = C.VecStsEnv(1, ascension=20, base_seed=31337, num_threads=1)
        lament = C.relic_id_by_name("NEOWS_LAMENT")
        hourglass = C.relic_id_by_name("MERCURY_HOURGLASS")
        env.test_add_relic(0, lament, 3)
        env.test_add_relic(0, hourglass, -1)

        # Pick first Neow option, then enter first Floor-1 monster room from map ->
        # Neow's Lament (1 HP) + Mercury Hourglass (3 dmg start of turn) finishes battle on Turn 0!
        for _ in range(4):
            phases, _, _, _, _ = env.get_phases_and_versions()
            if int(phases[0]) != C.PHASE_UPPER:
                break
            u = env.encode_upper_batch(_slot_arr(0))
            aid = int(u["legal_action_id"][0, 0])
            env.step_all(np.array([aid], dtype=np.int32), True)

        phases, _, _, _, _ = env.get_phases_and_versions()
        self.assertEqual(int(phases[0]), C.PHASE_EXIT_ANCHOR)
        # Stepping exit anchor action 0 cleanly settles battle into rewards (PHASE_UPPER) without throwing!
        rew, done, trunc, next_phases, _ = env.step_all(np.array([0], dtype=np.int32), True)
        self.assertEqual(int(done[0]), 0)
        self.assertEqual(int(next_phases[0]), C.PHASE_UPPER)

    def test_v2_actions_singing_bowl_keeps_plain_skip(self):
        # V2-ACTIONS #1: with Singing Bowl on card reward screen, BOTH plain skip (no Max HP)
        # AND Singing Bowl (+2 Max HP) must be distinct legal actions!
        env = C.VecStsEnv(2, ascension=20, base_seed=31337, num_threads=1)
        bowl = C.relic_id_by_name("SINGING_BOWL")
        lament = C.relic_id_by_name("NEOWS_LAMENT")
        hourglass = C.relic_id_by_name("MERCURY_HOURGLASS")
        for s in (0, 1):
            env.reset_slot(s, 31337)
            env.test_add_relic(s, bowl, -1)
            env.test_add_relic(s, lament, 3)
            env.test_add_relic(s, hourglass, -1)
            # Advance Neow -> Map -> Turn-0 battle -> Exit anchor -> Rewards -> Card stage
            for _ in range(12):
                st = env.slot_info(s)
                if st["phase"] == C.PHASE_EXIT_ANCHOR:
                    env.test_step_slot(s, 0, False)
                else:
                    u = env.encode_upper_batch(_slot_arr(s))
                    acts = u["legal_action_id"][0, :u["n_legal"][0]].tolist()
                    if C.UPPER_REWARD_SKIP in acts:
                        break
                    # Pick Neow/Map action 0, or on rewards proceed past gold/potion via last action
                    aid = acts[-1] if (C.UPPER_PROCEED in acts) else acts[0]
                    env.test_step_slot(s, int(aid), False)

        u0 = env.encode_upper_batch(_slot_arr(0))
        acts0 = set(u0["legal_action_id"][0, :u0["n_legal"][0]].tolist())
        # Must expose cards (17..19), plain skip (22), AND Singing Bowl (63)!
        self.assertIn(C.UPPER_REWARD_CARD + 0, acts0)
        self.assertIn(C.UPPER_REWARD_SKIP, acts0)
        self.assertIn(C.UPPER_PROCEED, acts0)

        max_hp_before = env.slot_info(0)["max_hp"]
        # Slot 0: plain skip -> Max HP MUST remain unchanged!
        env.test_step_slot(0, C.UPPER_REWARD_SKIP, False)
        self.assertEqual(env.slot_info(0)["max_hp"], max_hp_before)
        # Slot 1: Singing Bowl -> Max HP MUST increase by +2!
        env.test_step_slot(1, C.UPPER_PROCEED, False)
        self.assertEqual(env.slot_info(1)["max_hp"], max_hp_before + 2)

    def test_v2_actions_act3_chest_hungry_face_allows_skip(self):
        # V2-ACTIONS #2: Act 3 y>=8 chest without Blue Key:
        # - With N'loth's Hungry Face (1 charge, no Matryoshka): opening eats relic+key, so skip MUST remain legal!
        # - Without Hungry Face (or with Matryoshka): last guaranteed key opportunity MUST force open!
        env = C.VecStsEnv(3, ascension=20, base_seed=808, num_threads=1)
        hungry = C.relic_id_by_name("NLOTHS_HUNGRY_FACE")
        matryoshka = C.relic_id_by_name("MATRYOSHKA")
        for s in (0, 1, 2):
            env.reset_slot(s, 808)
            env.test_transition_act(s, 3)
            env.test_set_keys(s, True, True, False)
            env.test_set_map_pos_and_screen(s, 0, 8, 6)  # TREASURE_ROOM = 6
        env.test_add_relic(0, hungry, 1)
        # Slot 1: no Hungry Face
        # Slot 2: Hungry Face + Matryoshka (Matryoshka relic eaten, Sapphire relic survives!)
        env.test_add_relic(2, hungry, 1)
        env.test_add_relic(2, matryoshka, 1)

        acts0 = set(env.encode_upper_batch(_slot_arr(0))["legal_action_id"][0, :2].tolist())
        u1 = env.encode_upper_batch(_slot_arr(1))
        acts1 = set(u1["legal_action_id"][0, :u1["n_legal"][0]].tolist())
        u2 = env.encode_upper_batch(_slot_arr(2))
        acts2 = set(u2["legal_action_id"][0, :u2["n_legal"][0]].tolist())

        self.assertEqual(acts0, {C.UPPER_CHEST + 0, C.UPPER_CHEST + 1})
        self.assertEqual(acts1, {C.UPPER_CHEST + 0})
        self.assertEqual(acts2, {C.UPPER_CHEST + 0})

    def test_v2_dome_zero_search_leakage(self):
        # V2-DOME: two Runic Dome combat roots with identical public obs & history, differing ONLY in
        # hidden current monster move (Jaw Worm CHOMP vs BELLOW):
        # 1) Root CombatBoardObs must be byte-for-byte identical.
        # 2) With fixed MCTS seed and uniform priors/values, search_feats, q, and visits must be IDENTICAL!
        env = C.VecStsEnv(2, ascension=20, base_seed=808, num_threads=1)
        dome = C.relic_id_by_name("RUNIC_DOME")
        jw = C.encounter_id_by_name("JAW_WORM")
        strike = C.card_id_by_name("STRIKE_RED")
        defend = C.card_id_by_name("DEFEND_RED")

        for s in (0, 1):
            env.reset_slot(s, 808)
            env.test_add_relic(s, dome, -1)
            env.test_enter_battle(s, jw)
            env.test_set_hp(s, 56, 75)
            env.test_set_energy(s, 3)
            env.test_set_hand(s, [(strike, 0, 0), (defend, 0, 0), (defend, 0, 0)])

        # Set identical past history (moveHistory[1]=JAW_WORM_CHOMP=102, moveHistory[2]=INVALID=0),
        # differing ONLY in hidden current moveHistory[0] (102=CHOMP vs 101=BELLOW)!
        cb_init = env.encode_combat_batch(_slot_arr(0))
        # Use Jaw Worm's real move IDs directly by stepping turn 1 -> observing moveHistory[1]:
        # Better: step slot 0 END_TURN once so moveHistory[1] is real JAW_WORM_CHOMP, then clone to slot 1
        # and flip ONLY hidden moveHistory[0] between attack (CHOMP) and buff (BELLOW)!
        env.test_step_slot(0, C.COMBAT_END_TURN, False)
        env.test_set_hp(0, 56, 75)
        env.test_set_energy(0, 3)
        env.test_set_hand(0, [(strike, 0, 0), (defend, 0, 0), (defend, 0, 0)])
        env.clone_slot(0, 1)
        # Read Jaw Worm's real turn-1 move id from moveHistory[1] (visible in enemy_int[0, 2])!
        cb_check = env.encode_combat_batch(_slot_arr(0))
        chomp_id = int(cb_check["enemy_int"][0, 0, 2])
        self.assertGreater(chomp_id, 0)
        # Jaw Worm enum order in MonsterMoveId: BELLOW = CHOMP + 1 or CHOMP - 1; pick two distinct moves
        # by testing both chomp_id and chomp_id - 1 (JAW_WORM_BELLOW / JAW_WORM_CHOMP / JAW_WORM_THRASH)!
        # Test BOTH hidden current moves (CHOMP vs BELLOW) on the EXACT same slot 0 so MCTS world RNG
        # stream is bitwise identical — zero hidden-move leakage means bitwise-identical search stats!
        env.test_set_monster_moves(0, 0, chomp_id, chomp_id, 0)
        cb0 = env.encode_combat_batch(_slot_arr(0))
        nl = int(cb0["n_legal"][0])
        priors = np.full((1, nl), 1.0 / nl, dtype=np.float32)
        rvals = np.array([0.20], dtype=np.float32)

        def run_det_search():
            mc = C.MctsConfig()
            mc.vl_batch = 2
            mcts = C.BatchedMctsEngine(mc)
            mcts.begin_search(env, _slot_arr(0), priors, rvals,
                              np.array([4], dtype=np.int32), np.array([12], dtype=np.int32), 123)
            for _ in range(32):
                n_mid, _, m_obs, n_ex, _, ex_obs = mcts.select_leaves(env)
                if n_mid == 0 and n_ex == 0:
                    break
                # Value depends directly on HP after END_TURN so any hidden damage leak shows up immediately!
                mv = m_obs["hp_cur_flt"][:, 0].astype(np.float32) if n_mid > 0 else np.zeros(0, dtype=np.float32)
                ml = m_obs["legal_action_id"].shape[1] if n_mid > 0 else 1
                mp = np.full((n_mid, ml), 1.0 / max(1, ml), dtype=np.float32) if n_mid > 0 else np.zeros((0, 1), dtype=np.float32)
                ev = ex_obs["hp_cur_flt"][:, 0].astype(np.float32) if n_ex > 0 else np.zeros(0, dtype=np.float32)
                mcts.backup_leaves(env, mv, mp, ev)
            return mcts.extract_root_stats(env, nl)

        f0, q0, n0 = run_det_search()
        env.test_set_monster_moves(0, 0, chomp_id - 1, chomp_id, 0)
        cb1 = env.encode_combat_batch(_slot_arr(0))
        for k in cb0:
            np.testing.assert_array_equal(cb0[k], cb1[k], err_msg=f"Root obs mismatch on key={k}")
        f1, q1, n1 = run_det_search()
        np.testing.assert_array_equal(f0, f1)
        np.testing.assert_array_equal(q0, q1)
        np.testing.assert_array_equal(n0, n1)

        # Also directly confirm redeterminizePreserveKnown produces identical post-END_TURN HP on both!
        env.clone_slot(0, 1)
        env.test_set_monster_moves(0, 0, chomp_id, chomp_id, 0)
        env.test_set_monster_moves(1, 0, chomp_id - 1, chomp_id, 0)
        env.test_redeterminize_slot(0, 123)
        env.test_redeterminize_slot(1, 123)
        env.test_step_slot(0, C.COMBAT_END_TURN, False)
        env.test_step_slot(1, C.COMBAT_END_TURN, False)
        self.assertEqual(env.slot_info(0)["hp"], env.slot_info(1)["hp"])

    def test_upper_redeterminize_no_leakage(self):
        # Two different run seeds (different hidden relic pools!) placed at the same Treasure Room:
        # After redeterminize_upper_slot with identical nonce, opening the chest must reveal the EXACT
        # same relic & gold on both slots (zero peeking at hidden run RNG / relic pools!).
        env = C.VecStsEnv(2, ascension=20, base_seed=1001, num_threads=1)
        env.reset_slot(0, 1001)
        env.reset_slot(1, 99999)
        for s in (0, 1):
            env.test_set_map_pos_and_screen(s, 0, 8, 6)  # TREASURE_ROOM = 6
            env.redeterminize_upper_slot(s, 424242)
            env.eval_step_slot(s, C.UPPER_CHEST + 0)
        u0 = env.encode_upper_batch(_slot_arr(0))
        u1 = env.encode_upper_batch(_slot_arr(1))
        self.assertEqual(int(u0["obj_ent1"][0, 0]), int(u1["obj_ent1"][0, 0]))
        self.assertEqual(int(u0["n_legal"][0]), int(u1["n_legal"][0]))

    def test_clone_slot_deep_copies_map(self):
        # GameContext::transitionToAct writes `*map = Map::fromSeed(...)` in place.
        # clone_slot MUST deep-copy shared_ptr<Map> so Act transitions in a cloned slot
        # NEVER mutate the source slot's Act 1 map!
        env = C.VecStsEnv(2, ascension=20, base_seed=777, num_threads=1)
        env.reset_slot(0, 777)
        u0_before = env.encode_upper_batch(_slot_arr(0))
        bx_before = env.slot_info(0)["burning_x"]
        by_before = env.slot_info(0)["burning_y"]
        env.clone_slot(0, 1)
        env.test_transition_act(1, 2)
        u0_after = env.encode_upper_batch(_slot_arr(0))
        self.assertEqual(env.slot_info(0)["act"], 1)
        self.assertEqual(env.slot_info(1)["act"], 2)
        self.assertEqual(env.slot_info(0)["burning_x"], bx_before)
        self.assertEqual(env.slot_info(0)["burning_y"], by_before)
        np.testing.assert_array_equal(u0_before["map_room"], u0_after["map_room"])
        np.testing.assert_array_equal(u0_before["map_flt"], u0_after["map_flt"])

    def test_expand_upper_lookahead_zero_seed_leakage(self):
        # Two different run seeds at Floor 0 MAP_SCREEN entering their first monster room
        # via parallel `expand_upper_lookahead` with identical nonce MUST see identical
        # encounter, monster HP, and starting hand (zero gc.seed / shuffleRng / monsterList leak!).
        env = C.VecStsEnv(2, ascension=20, base_seed=111, num_threads=2)
        scratch = C.VecStsEnv(4, ascension=20, base_seed=555, num_threads=2)
        env.reset_slot(0, 111)
        env.reset_slot(1, 999999)
        # Put both slots directly on Floor 0 MAP_SCREEN with identical starter deck,
        # differing ONLY in hidden run seed / monsterList / RNG streams!
        map_acts = []
        for s in (0, 1):
            env.test_set_map_pos_and_screen(s, -1, -1, 5)  # ScreenState::MAP_SCREEN = 5
            u = env.encode_upper_batch(_slot_arr(s))
            la = u["legal_action_id"][0, :u["n_legal"][0]].tolist()
            m_acts = [a for a in la if C.UPPER_MAP <= a < C.UPPER_MAP + 7]
            self.assertGreater(len(m_acts), 0)
            map_acts.append(int(m_acts[0]))
        self.assertEqual(len(map_acts), 2)
        rews, dones, truncs, phases, screens = env.expand_upper_lookahead(
            scratch,
            np.array([0, 1], dtype=np.int32),
            np.array(map_acts, dtype=np.int32),
            np.array([987654321, 987654321], dtype=np.uint64),
            np.array([0, 1], dtype=np.int32),
        )
        self.assertEqual(int(phases[0]), C.PHASE_COMBAT)
        self.assertEqual(int(phases[1]), C.PHASE_COMBAT)
        st0 = scratch.slot_info(0)
        st1 = scratch.slot_info(1)
        self.assertEqual(st0["monster_hp"], st1["monster_hp"])
        self.assertEqual(st0["hand_ids"], st1["hand_ids"])

    def test_robust_q_norm_prevents_lethal_compression(self):
        # High-stakes Act 3 survival scenario: player at 10 HP facing Jaw Worm attacking for 12!
        # - END_TURN dies immediately (V = 0.0, survived = 0.0).
        # - DEFEND_RED (5 block -> takes 7 dmg -> survives at 3 HP, V = 0.915).
        # - GHOSTLY_ARMOR (10 block, 1 cost -> takes 2 dmg -> survives at 8 HP, V = 0.940).
        # Verify `robust_q_norm=True` both (a) focuses more PUCT visits on GHOSTLY_ARMOR vs DEFEND
        # instead of squashing their Q-gap by the lethal Q=0.0 outlier, and (b) stretches f[1]
        # cleanly across [-1, 0] for surviving actions while keeping lethal END_TURN strictly worse.
        env = C.VecStsEnv(1, ascension=20, base_seed=808, num_threads=1)
        jw = C.encounter_id_by_name("JAW_WORM")
        defend = C.card_id_by_name("DEFEND_RED")
        ghostly = C.card_id_by_name("GHOSTLY_ARMOR")
        env.reset_slot(0, 808)
        env.test_enter_battle(0, jw)
        env.test_set_hp(0, 10, 75)
        env.test_set_energy(0, 1)
        env.test_set_hand(0, [(defend, 0, 0), (ghostly, 0, 0)])
        cb = env.encode_combat_batch(_slot_arr(0))
        nl = int(cb["n_legal"][0])
        la = cb["legal_action_id"][0, :nl].tolist()
        priors = np.full((1, nl), 1.0 / nl, dtype=np.float32)
        rvals = np.array([0.92], dtype=np.float32)

        def run_with(robust: bool):
            mc = C.MctsConfig()
            mc.vl_batch = 1
            mc.max_tree_depth = 2
            mc.robust_q_norm = robust
            mc.root_prior_mix = 0.15
            mcts = C.BatchedMctsEngine(mc)
            mcts.begin_search(env, _slot_arr(0), priors, rvals,
                              np.array([1], dtype=np.int32), np.array([24], dtype=np.int32), 777)
            for _ in range(32):
                n_mid, _, m_obs, n_ex, _, ex_obs = mcts.select_leaves(env)
                if n_mid == 0 and n_ex == 0:
                    break
                # Act-3 scale value: 0.90 + 0.005 * cur_hp (surviving leaves 0.915 vs 0.940, lethal = 0.0!)
                mv = (0.90 + 0.005 * (m_obs["hp_cur_flt"][:, 0] * 100.0)).astype(np.float32) if n_mid > 0 else np.zeros(0, np.float32)
                ml = m_obs["legal_action_id"].shape[1] if n_mid > 0 else 1
                mp = np.full((n_mid, ml), 1.0 / max(1, ml), dtype=np.float32) if n_mid > 0 else np.zeros((0, 1), np.float32)
                ev = (0.90 + 0.005 * (ex_obs["hp_cur_flt"][:, 0] * 100.0)).astype(np.float32) if n_ex > 0 else np.zeros(0, np.float32)
                mcts.backup_leaves(env, mv, mp, ev)
            return mcts.extract_root_stats(env, nl)

        f_std, q_std, n_std = run_with(False)
        f_rob, q_rob, n_rob = run_with(True)
        idx_end = la.index(C.COMBAT_END_TURN)
        idx_def = la.index(C.COMBAT_PLAY_UNTARGETED + 0)
        idx_gho = la.index(C.COMBAT_PLAY_UNTARGETED + 1)
        # Confirm END_TURN is lethal (surv == 0) and GHOSTLY_ARMOR beats DEFEND
        self.assertLess(float(f_rob[0, idx_end, 6]), 0.1)
        self.assertGreater(float(q_rob[0, idx_gho]), float(q_rob[0, idx_def]))
        # Standard Min-Max compresses DEFEND vs GHOSTLY gap due to lethal Q=0; robust_q_norm stretches it to 1.0!
        gap_std = abs(float(f_std[0, idx_gho, 1] - f_std[0, idx_def, 1]))
        gap_rob = abs(float(f_rob[0, idx_gho, 1] - f_rob[0, idx_def, 1]))
        self.assertAlmostEqual(gap_rob, 1.0, places=4)
        self.assertGreater(gap_rob, gap_std * 5.0)
        # Two-zone PUCT allocates strictly more visit advantage to GHOSTLY_ARMOR over DEFEND
        self.assertGreater(int(n_rob[0, idx_gho] - n_rob[0, idx_def]), int(n_std[0, idx_gho] - n_std[0, idx_def]))
        # Lethal END_TURN stays strictly worse than surviving DEFEND in f[1]
        self.assertLess(float(f_rob[0, idx_end, 1]), float(f_rob[0, idx_def, 1]))

    def test_env_replay_state_bit_for_bit_resume(self):
        """get_replay_state() / load_replay_state() must restore all in-flight envs bit-for-bit
        across upper, combat, exit-anchor, and multi-episode auto-reset transitions, and support
        chained save/reload without drift.
        """
        N = 16
        env1 = C.VecStsEnv(N, ascension=20, base_seed=777123, num_threads=4)
        rng = np.random.default_rng(9991)

        def _pick_actions(env):
            phases, _, _, _, _ = env.get_phases_and_versions()
            acts = np.zeros(N, dtype=np.int32)
            u_ids = np.where(phases == C.PHASE_UPPER)[0].astype(np.int32)
            c_ids = np.where(phases == C.PHASE_COMBAT)[0].astype(np.int32)
            if len(u_ids):
                uo = env.encode_upper_batch(u_ids)
                for k, s in enumerate(u_ids):
                    nl = int(uo["n_legal"][k])
                    acts[s] = int(uo["legal_action_id"][k, int(rng.integers(0, nl))])
            if len(c_ids):
                co = env.encode_combat_batch(c_ids)
                for k, s in enumerate(c_ids):
                    nl = int(co["n_legal"][k])
                    acts[s] = int(co["legal_action_id"][k, int(rng.integers(0, nl))])
            return acts

        # Advance 180 steps so slots spread across upper, combat, exit anchors, and auto-resets
        for _ in range(180):
            env1.step_all(_pick_actions(env1), True)

        state = env1.get_replay_state()
        self.assertEqual(state["format"], "sts2-v2-env-replay-v1")
        self.assertEqual(state["num_envs"], N)
        self.assertGreater(len(state["action_history"]), 0)

        # Load into a brand-new VecStsEnv initialized with a completely different base_seed
        env2 = C.VecStsEnv(N, ascension=20, base_seed=111111, num_threads=4)
        env2.load_replay_state(state)

        # 1. Immediate bit-for-bit state & observation match across all 16 slots
        ph1, _, r1, a1, f1 = env1.get_phases_and_versions()
        ph2, _, r2, a2, f2 = env2.get_phases_and_versions()
        np.testing.assert_array_equal(ph1, ph2)
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(f1, f2)
        for i in range(N):
            info1 = env1.slot_info(i)
            info2 = env2.slot_info(i)
            for k in info1:
                if k == "prefix_version":
                    continue
                self.assertEqual(info1[k], info2[k], msg=f"slot {i} field {k}")

        u_ids = np.where(ph1 == C.PHASE_UPPER)[0].astype(np.int32)
        c_ids = np.where(ph1 == C.PHASE_COMBAT)[0].astype(np.int32)
        if len(u_ids):
            uo1, uo2 = env1.encode_upper_batch(u_ids), env2.encode_upper_batch(u_ids)
            for k in uo1:
                np.testing.assert_array_equal(uo1[k], uo2[k], err_msg=f"upper {k}")
        if len(c_ids):
            co1, co2 = env1.encode_combat_batch(c_ids), env2.encode_combat_batch(c_ids)
            for k in co1:
                np.testing.assert_array_equal(co1[k], co2[k], err_msg=f"combat {k}")

        # 2. Step BOTH envs identically for 60 more steps (including subsequent auto-resets via nextSeed!)
        for _ in range(60):
            acts = _pick_actions(env1)
            rew1, dn1, tr1, p1, _ = env1.step_all(acts, True)
            rew2, dn2, tr2, p2, _ = env2.step_all(acts, True)
            np.testing.assert_array_equal(rew1, rew2)
            np.testing.assert_array_equal(dn1, dn2)
            np.testing.assert_array_equal(tr1, tr2)
            np.testing.assert_array_equal(p1, p2)

        # 3. Chained save -> reload matches bit-for-bit too!
        state2 = env2.get_replay_state()
        np.testing.assert_array_equal(state2["episode_seeds"], env1.get_replay_state()["episode_seeds"])
        np.testing.assert_array_equal(state2["next_seeds"], env1.get_replay_state()["next_seeds"])
        np.testing.assert_array_equal(state2["action_history"], env1.get_replay_state()["action_history"])

    def test_notable_act4_inventory_captures_action_history_and_survives_overwrite(self):
        cfg = C.RewardConfig()
        cfg.max_episode_steps = 3
        env = C.VecStsEnv(2, ascension=20, base_seed=5555, num_threads=2, reward_config=cfg)
        env.enable_inventory()
        # Slot 0: advance to Act 4 so its terminal snapshot is notable and captures action_history;
        # Slot 1: stays in Act 1 so its terminal snapshot omits action_history.
        env.test_transition_act(0, 4)
        seed0 = int(env.slot_info(0)["seed"])
        taken0 = []
        for _ in range(3):
            u = env.encode_upper_batch(np.array([0, 1], dtype=np.int32))
            acts = np.array([int(u["legal_action_id"][0, 0]), int(u["legal_action_id"][1, 0])], dtype=np.int32)
            taken0.append(int(acts[0]))
            env.step_all(acts, True)

        # Immediately force another Act 1 truncation in slot 0 to overwrite lastInventories_[0]!
        for _ in range(3):
            ph, _, _, _, _ = env.get_phases_and_versions()
            acts = np.zeros(2, dtype=np.int32)
            for i in range(2):
                if ph[i] == C.PHASE_UPPER:
                    acts[i] = int(env.encode_upper_batch(_slot_arr(i))["legal_action_id"][0, 0])
                elif ph[i] == C.PHASE_COMBAT:
                    acts[i] = int(env.encode_combat_batch(_slot_arr(i))["legal_action_id"][0, 0])
            env.step_all(acts, True)

        # Normal Act 1 last_completed rows must NOT bloat JSON with action_history
        rows = env.inventory_rows()
        last_rows = [r for r in rows if r["source"] == "last_completed"]
        self.assertEqual(len(last_rows), 2)
        for r in last_rows:
            self.assertEqual(r["act"], 1)
            self.assertNotIn("action_history", r)

        # Notable queue must STILL retain the earlier Act 4 run with exact seed + action_history!
        notable = env.drain_notable_inventories()
        self.assertEqual(len(notable), 1)
        rec = notable[0]
        self.assertEqual(rec["slot"], 0)
        self.assertEqual(rec["seed"], str(seed0))
        self.assertEqual(rec["act"], 4)
        self.assertEqual(rec["action_history"], taken0)
        # Draining again is empty
        self.assertEqual(env.drain_notable_inventories(), [])

    def test_v2_select_cap96_overflow_preserves_all_distinct_and_confirm_id(self):
        # V2-SELECT-CAP96: >96 distinct equivalent cards in CARD_SELECT (e.g., Headbutt / Exhume /
        # Liquid Memories under Dead Branch + Snecko Eye) must neither throw SIGABRT nor silently
        # truncate candidates, must use int16 legal_src (>127 safe), and must keep
        # COMBAT_CONFIRM_SELECT == 187 and legacy pick IDs 91..186 unchanged!
        self.assertEqual(C.COMBAT_PICK_CARD, 91)
        self.assertEqual(C.COMBAT_CONFIRM_SELECT, 187)
        self.assertEqual(C.COMBAT_PICK_CARD_OVERFLOW, 188)
        self.assertGreaterEqual(C.MAX_SELECT, 384)

        env = C.VecStsEnv(1, ascension=20, base_seed=560561, num_threads=1)
        jw = C.encounter_id_by_name("JAW_WORM")
        headbutt = C.card_id_by_name("HEADBUTT")
        env.test_enter_battle(0, jw)
        env.test_set_energy(0, 3)
        env.test_set_monster_hp(0, 0, 100)
        env.test_set_hand(0, [(headbutt, 0, 0)])

        # Build 140 distinct (card_id, upgraded) cards (>96 AND >127 int8 max) plus duplicates.
        card_names = [
            "STRIKE_RED", "DEFEND_RED", "BASH", "ANGER", "ARMAMENTS", "BODY_SLAM", "CLASH",
            "CLEAVE", "CLOTHESLINE", "FLEX", "HAVOC", "HEADBUTT", "HEAVY_BLADE", "IRON_WAVE",
            "PERFECTED_STRIKE", "POMMEL_STRIKE", "SHRUG_IT_OFF", "SWORD_BOOMERANG", "THUNDERCLAP",
            "TRUE_GRIT", "TWIN_STRIKE", "WARCRY", "WILD_STRIKE", "BATTLE_TRANCE", "BLOOD_FOR_BLOOD",
            "BLOODLETTING", "BURNING_PACT", "CARNAGE", "COMBUST", "DARK_EMBRACE", "DISARM",
            "DROPKICK", "DUAL_WIELD", "ENTRENCH", "EVOLVE", "FEEL_NO_PAIN", "FIRE_BREATHING",
            "FLAME_BARRIER", "GHOSTLY_ARMOR", "HEMOKINESIS", "INFLAME", "INTIMIDATE", "METALLICIZE",
            "POWER_THROUGH", "PUMMEL", "RAGE", "RAMPAGE", "RECKLESS_CHARGE", "RUPTURE",
            "SECOND_WIND", "SEEING_RED", "SENTINEL", "SEVER_SOUL", "SHOCKWAVE", "SPOT_WEAKNESS",
            "UPPERCUT", "WHIRLWIND", "BARRICADE", "BERSERK", "BLUDGEON", "BRUTALITY", "CORRUPTION",
            "DEMON_FORM", "DOUBLE_TAP", "EXHUME", "FEED", "FIEND_FIRE", "IMMOLATE", "IMPERVIOUS",
            "JUGGERNAUT",
        ]
        discard_cards = []
        for nm in card_names:
            cid = C.card_id_by_name(nm)
            discard_cards.append((cid, 0))
            discard_cards.append((cid, 1))
        # Append 20 duplicate copies to confirm equivalence compaction still runs without dropping distinct entries.
        discard_cards.extend(discard_cards[:20])
        env.test_set_discard(0, discard_cards)

        # Play Headbutt on Jaw Worm (targeted idx 0) -> enters CARD_SELECT over discardPile (140 distinct + Headbutt itself if already discarded? Wait: Headbutt moves to discard AFTER card select finishes).
        play_hb = C.COMBAT_PLAY_TARGETED + 0 * 5 + 0
        env.step_all(np.array([play_hb], dtype=np.int32), False)

        cb = env.encode_combat_batch(_slot_arr(0))
        nsel = int(cb["n_select"][0])
        nleg = int(cb["n_legal"][0])
        self.assertEqual(nsel, 140)
        self.assertEqual(nleg, 140)
        self.assertEqual(cb["legal_src"].dtype, np.int16)

        aids = cb["legal_action_id"][0, :nleg].tolist()
        srcs = cb["legal_src"][0, :nleg].tolist()
        # Legacy indices 0..95 keep exact 91..186 IDs; overflow 96..139 map to 188..231 (skipping 187!)
        self.assertEqual(aids[:96], list(range(91, 187)))
        self.assertNotIn(C.COMBAT_CONFIRM_SELECT, aids)
        self.assertEqual(aids[96:], list(range(188, 188 + (140 - 96))))
        self.assertEqual(srcs, list(range(140)))

        # Pick overflow candidate idx=130 (>127, action_id=222) and verify exact card placed on top of draw pile!
        pick_idx = 130
        expected_card_id = int(cb["select_id"][0, pick_idx])
        pick_aid = int(cb["legal_action_id"][0, pick_idx])
        self.assertEqual(pick_aid, 188 + (pick_idx - 96))

        env.step_all(np.array([pick_aid], dtype=np.int32), False)
        cb_after = env.encode_combat_batch(_slot_arr(0))
        self.assertEqual(int(cb_after["n_select"][0]), 0)
        self.assertGreaterEqual(int(cb_after["n_known_top"][0]), 1)
        self.assertEqual(int(cb_after["known_top_id"][0, 0]), expected_card_id)

    def test_v2_heavenly_punishment_turn20_mcts_and_hot_upgrade_replay(self):
        # 1) Default RewardConfig keeps heavenly_punishment=False (vanilla rules);
        #    enabling it deals 20 unblockable HP loss at turn>=20 (native turn 19 -> 20) bypassing Block!
        rc_off = C.RewardConfig()
        self.assertFalse(rc_off.heavenly_punishment)
        rc_on = C.RewardConfig()
        rc_on.heavenly_punishment = True

        env_off = C.VecStsEnv(1, ascension=20, base_seed=77711, num_threads=1, reward_config=rc_off)
        env_on = C.VecStsEnv(1, ascension=20, base_seed=77711, num_threads=1, reward_config=rc_on)
        jw = C.encounter_id_by_name("JAW_WORM")
        for env in (env_off, env_on):
            env.test_enter_battle(0, jw)
            env.test_set_hp(0, 60, 80)
            env.test_set_monster_hp(0, 0, 50)
            env.test_set_turn_and_block(0, 19, 500)

        self.assertEqual(env_off.test_get_heavenly_punishment(0), (-1, False))
        self.assertEqual(env_on.test_get_heavenly_punishment(0), (0, True))

        env_off.step_all(np.array([C.COMBAT_END_TURN], dtype=np.int32), False)
        env_on.step_all(np.array([C.COMBAT_END_TURN], dtype=np.int32), False)

        hp_off = float(env_off.encode_combat_batch(_slot_arr(0))["hp_cur_flt"][0, 0]) * 100.0
        hp_on = float(env_on.encode_combat_batch(_slot_arr(0))["hp_cur_flt"][0, 0]) * 100.0
        self.assertAlmostEqual(hp_off, 60.0, places=3)
        self.assertAlmostEqual(hp_on, 40.0, places=3)

        # 2) MCTS inherits heavenly_punishment=True on cloned BattleContext: at turn 19 with 20 HP,
        #    500 Block, and lethal Strike vs 6-HP Jaw Worm, END_TURN triggers lethal heavenly punishment
        #    (Q=0, survive=0) while Strike wins -> MCTS must prefer Strike with >80% visits!
        env_m = C.VecStsEnv(1, ascension=20, base_seed=77712, num_threads=1, reward_config=rc_on)
        env_m.test_enter_battle(0, jw)
        env_m.test_set_hp(0, 20, 80)
        env_m.test_set_energy(0, 3)
        env_m.test_set_monster_hp(0, 0, 6)
        env_m.test_set_hand(0, [(C.card_id_by_name("STRIKE_RED"), 0, 0)])
        env_m.test_set_turn_and_block(0, 19, 500)
        cb_root = env_m.encode_combat_batch(_slot_arr(0))
        nleg = int(cb_root["n_legal"][0])
        self.assertEqual(nleg, 2)  # END_TURN (0) and Strike->0
        mc = C.MctsConfig()
        mc.vl_batch = 1
        mcts = C.BatchedMctsEngine(mc)
        # Uniform prior; value model returns constant 0.50 on both mid & exit (no bias!)
        priors = np.full((1, nleg), 1.0 / nleg, dtype=np.float32)
        mcts.begin_search(
            env_m, _slot_arr(0), priors, np.array([0.5], dtype=np.float32),
            np.array([2], dtype=np.int32), np.array([12], dtype=np.int32), 12345,
        )
        for _ in range(32):
            nm, _, mid_obs, ne, _, _ = mcts.select_leaves(env_m)
            if nm == 0 and ne == 0:
                break
            mid_v = np.full((nm,), 0.5, dtype=np.float32)
            mid_p = np.zeros((nm, mid_obs["legal_action_id"].shape[1]), dtype=np.float32) if nm > 0 else np.zeros((0, 1), dtype=np.float32)
            for i in range(nm):
                nl_i = int(mid_obs["n_legal"][i])
                if nl_i > 0:
                    mid_p[i, :nl_i] = 1.0 / nl_i
            exit_v = np.full((ne,), 0.5, dtype=np.float32)
            mcts.backup_leaves(env_m, mid_v, mid_p, exit_v)
        feats, q, n = mcts.extract_root_stats(env_m, nleg)
        aids = cb_root["legal_action_id"][0, :nleg].tolist()
        end_i = aids.index(C.COMBAT_END_TURN)
        atk_i = 1 - end_i
        self.assertAlmostEqual(float(q[0, end_i]), 0.0, places=5)
        self.assertAlmostEqual(float(q[0, atk_i]), 0.5, places=5)
        self.assertGreater(int(n[0, atk_i]), int(n[0, end_i]))

        # 3) Hot-upgrade load_replay_state() boundary test:
        #    Record a live in-flight combat episode WITHOUT heavenly_punishment (legacy dict without
        #    heavenly_punishment_start_actions), load it into an env WITH heavenly_punishment=True ->
        #    must replay historical actions cleanly, activate heavenly punishment at exact boundary,
        #    and survive a second get_replay_state()/load_replay_state() round-trip bit-for-bit!
        env_leg = C.VecStsEnv(2, ascension=20, base_seed=88801, num_threads=1, reward_config=rc_off)
        # Step both slots until slot 0 enters its first combat!
        for _ in range(10):
            ph, _, _, _, _ = env_leg.get_phases_and_versions()
            if int(ph[0]) == C.PHASE_COMBAT:
                break
            acts = np.zeros(2, dtype=np.int32)
            for i in range(2):
                if ph[i] == C.PHASE_UPPER:
                    acts[i] = int(env_leg.encode_upper_batch(_slot_arr(i))["legal_action_id"][0, 0])
                elif ph[i] == C.PHASE_COMBAT:
                    acts[i] = C.COMBAT_END_TURN
            env_leg.step_all(acts, False)
        ph_leg, _, _, _, _ = env_leg.get_phases_and_versions()
        self.assertEqual(int(ph_leg[0]), C.PHASE_COMBAT)

        replay_legacy = env_leg.get_replay_state()
        # Simulate pre-feature checkpoint lacking heavenly_punishment_start_actions key!
        replay_legacy.pop("heavenly_punishment_start_actions", None)
        hist_len_0 = int(replay_legacy["action_offsets"][1] - replay_legacy["action_offsets"][0])

        env_up = C.VecStsEnv(2, ascension=20, base_seed=99999, num_threads=1, reward_config=rc_on)
        env_up.load_replay_state(replay_legacy)
        self.assertEqual(env_up.test_get_heavenly_punishment(0), (hist_len_0, True))

        # Step once more with heavenly punishment active, save replay, reload into fresh env -> bit-exact!
        env_up.step_all(np.array([C.COMBAT_END_TURN, C.COMBAT_END_TURN], dtype=np.int32), False)
        obs_after_1 = env_up.encode_combat_batch(_slot_arr(0))
        replay_post = env_up.get_replay_state()
        self.assertIn("heavenly_punishment_start_actions", replay_post)
        self.assertEqual(int(replay_post["heavenly_punishment_start_actions"][0]), hist_len_0)

        env_up2 = C.VecStsEnv(2, ascension=20, base_seed=11111, num_threads=1, reward_config=rc_on)
        env_up2.load_replay_state(replay_post)
        self.assertEqual(env_up2.test_get_heavenly_punishment(0), (hist_len_0, True))
        obs_after_2 = env_up2.encode_combat_batch(_slot_arr(0))
        for k in obs_after_1:
            np.testing.assert_array_equal(obs_after_1[k], obs_after_2[k], err_msg=f"mismatch on {k}")

    def test_v2_multichar_foundations_and_v21_checkpoint_compat(self) -> None:
        import torch
        from sts2.v2.config import ModelConfig
        from sts2.v2.model import AgentV2
        from sts2.v2.rollout import _to_device_dict

        self.assertEqual(C.OBS_VERSION, 23)
        self.assertEqual(C.PLAYER_FLT_DIM, 228)
        self.assertEqual(C.HAND_FLT_DIM, 22)
        self.assertEqual(C.ENEMY_FLT_DIM, 63)
        self.assertEqual(C.SELECT_FLT_DIM, 8)
        self.assertEqual(C.COMBAT_ACT_FLT_DIM, 6)
        self.assertEqual(C.MAX_KNOWN_TOP, 16)
        self.assertEqual(C.SELECT_TASK_VOCAB, 28)

        jw = C.encounter_id_by_name("JAW_WORM")
        expected = [
            ("ironclad", 1, 0.0),
            ("silent", 2, 0.0),
            ("defect", 3, 0.3),
            ("watcher", 4, 0.0),
        ]
        for cname, cc_code, orb_slots_norm in expected:
            env = C.VecStsEnv(1, ascension=20, base_seed=42, num_threads=1, character=cname)
            self.assertEqual(env.character, cname)
            env.test_enter_battle(0, jw)
            pref = env.encode_static_prefixes(_slot_arr(0))
            cb = env.encode_combat_batch(_slot_arr(0))
            self.assertEqual(int(pref["run_int"][0, 1]), cc_code)
            self.assertAlmostEqual(float(cb["player_flt"][0, 141]), orb_slots_norm, places=5)
            # Neutral stance one-hot at index 130
            self.assertAlmostEqual(float(cb["player_flt"][0, 130]), 1.0, places=5)
            # Replay state carries character and rejects mismatch
            rep = env.get_replay_state()
            self.assertEqual(rep["character"], cname)
            other = "silent" if cname == "ironclad" else "ironclad"
            env_other = C.VecStsEnv(1, ascension=20, base_seed=42, num_threads=1, character=other)
            with self.assertRaises(ValueError):
                env_other.load_replay_state(rep)

        # Narrow player_flt_dim model still slices cleanly on v23 obs
        dev = torch.device("cpu")
        mcfg_v21 = ModelConfig(
            d_model=64, n_layers=1, n_heads=4, ffn_dim=128,
            student_d=32, student_layers=1, student_heads=2, student_ffn=64,
            player_flt_dim=120, select_task_vocab=22,
        )
        ag_v21 = AgentV2(mcfg_v21).to(dev).eval()
        env_ic = C.VecStsEnv(1, ascension=20, base_seed=7, num_threads=1, character="ironclad")
        env_ic.test_enter_battle(0, jw)
        p_t = _to_device_dict(env_ic.encode_static_prefixes(_slot_arr(0)), dev)
        cb_t = _to_device_dict(env_ic.encode_combat_batch(_slot_arr(0)), dev)
        self.assertEqual(cb_t["player_flt"].shape[-1], 228)
        self.assertEqual(cb_t["legal_act_flt"].shape[-1], 6)
        with torch.no_grad():
            tp = ag_v21.teacher.encode_prefix(p_t)
            out_t = ag_v21.teacher.forward_combat_prior(tp, cb_t)
            sp = ag_v21.student.project_static_kv(tp)
            out_s = ag_v21.student(sp, cb_t)
        self.assertTrue(torch.isfinite(out_t["value"]).all())
        self.assertTrue(torch.isfinite(out_s["value"]).all())

    def test_v23_combat_effective_obs_and_dome_zero_leakage(self) -> None:
        jw = C.encounter_id_by_name("JAW_WORM")
        strike_id = C.card_id_by_name("STRIKE_RED")
        defend_id = C.card_id_by_name("DEFEND_RED")
        bash_id = C.card_id_by_name("BASH")
        dome_id = C.relic_id_by_name("RUNIC_DOME")

        # Find a seed whose opening hand contains Bash + Strike + Defend
        env = None
        cb = None
        for seed in range(1, 50):
            cand = C.VecStsEnv(1, ascension=20, base_seed=seed, num_threads=1, character="ironclad")
            cand.test_enter_battle(0, jw)
            c = cand.encode_combat_batch(_slot_arr(0))
            n_h = int(c["n_hand"][0])
            h_ids = [int(c["hand_id"][0, i]) for i in range(n_h)]
            if bash_id in h_ids and strike_id in h_ids and defend_id in h_ids:
                env, cb = cand, c
                break
        self.assertIsNotNone(env, "Expected opening hand with Bash, Strike, and Defend")
        assert env is not None and cb is not None

        n_h = int(cb["n_hand"][0])
        h_ids = [int(cb["hand_id"][0, i]) for i in range(n_h)]
        s_idx = h_ids.index(strike_id)
        d_idx = h_ids.index(defend_id)
        b_idx = h_ids.index(bash_id)

        # Hand effective damage, block, hits, and card-type one-hot
        self.assertAlmostEqual(float(cb["hand_flt"][0, s_idx, 14]) * 50.0, 6.0, places=4)
        self.assertAlmostEqual(float(cb["hand_flt"][0, s_idx, 16]) * 10.0, 1.0, places=4)
        self.assertAlmostEqual(float(cb["hand_flt"][0, s_idx, 18]), 1.0, places=4)  # ATTACK
        self.assertAlmostEqual(float(cb["hand_flt"][0, d_idx, 15]) * 50.0, 5.0, places=4)
        self.assertAlmostEqual(float(cb["hand_flt"][0, d_idx, 19]), 1.0, places=4)  # SKILL
        self.assertAlmostEqual(float(cb["hand_flt"][0, b_idx, 14]) * 50.0, 8.0, places=4)

        # Total incoming damage matches enemy_flt[62] and hasDome == 0
        self.assertAlmostEqual(float(cb["player_flt"][0, 227]), 0.0, places=5)
        tot_inc = float(cb["player_flt"][0, 225]) * 100.0
        en_inc = float(cb["enemy_flt"][0, 0, 62]) * 100.0
        self.assertAlmostEqual(tot_inc, en_inc, places=4)
        self.assertGreater(tot_inc, 0.0)  # Jaw Worm turn 1 always attacks (Chomp)

        # Play Bash on target 0 -> applies Vulnerable -> Strike action eff_dmg_per_hit jumps 6 -> 9!
        n_leg = int(cb["n_legal"][0])
        bash_aid = C.COMBAT_PLAY_TARGETED + b_idx * 5 + 0
        self.assertIn(bash_aid, [int(cb["legal_action_id"][0, k]) for k in range(n_leg)])
        env.step_all(np.array([bash_aid], dtype=np.int32), False)
        cb2 = env.encode_combat_batch(_slot_arr(0))
        n_h2 = int(cb2["n_hand"][0])
        s2_idx = [int(cb2["hand_id"][0, i]) for i in range(n_h2)].index(strike_id)
        s2_aid = C.COMBAT_PLAY_TARGETED + s2_idx * 5 + 0
        n_leg2 = int(cb2["n_legal"][0])
        s2_pos = [int(cb2["legal_action_id"][0, k]) for k in range(n_leg2)].index(s2_aid)
        # Action-level engine-computed damage reflects enemy Vulnerable (6 * 1.5 = 9)!
        self.assertAlmostEqual(float(cb2["legal_act_flt"][0, s2_pos, 0]) * 50.0, 9.0, places=4)
        self.assertAlmostEqual(float(cb2["legal_act_flt"][0, s2_pos, 1]) * 100.0, 9.0, places=4)
        self.assertAlmostEqual(float(cb2["legal_act_flt"][0, s2_pos, 2]) * 100.0, 9.0, places=4)
        self.assertAlmostEqual(float(cb2["legal_act_flt"][0, s2_pos, 4]) * 5.0, 1.0, places=4)

        # Play Defend -> net incoming damage drops by 5
        d2_idx = [int(cb2["hand_id"][0, i]) for i in range(n_h2)].index(defend_id)
        d2_aid = C.COMBAT_PLAY_UNTARGETED + d2_idx
        d2_pos = [int(cb2["legal_action_id"][0, k]) for k in range(n_leg2)].index(d2_aid)
        self.assertAlmostEqual(float(cb2["legal_act_flt"][0, d2_pos, 3]) * 50.0, 5.0, places=4)
        env.step_all(np.array([d2_aid], dtype=np.int32), False)
        cb3 = env.encode_combat_batch(_slot_arr(0))
        self.assertAlmostEqual(float(cb3["player_flt"][0, 226]) * 100.0, max(0.0, tot_inc - 5.0), places=4)

        # Strict Runic Dome zero leakage: incoming totals, enemy intent dmg, and escapeNext MUST be 0.0
        env_dome = C.VecStsEnv(1, ascension=20, base_seed=1, num_threads=1, character="ironclad")
        env_dome.test_add_relic(0, dome_id, 0)
        env_dome.test_enter_battle(0, jw)
        cb_dome = env_dome.encode_combat_batch(_slot_arr(0))
        self.assertAlmostEqual(float(cb_dome["player_flt"][0, 227]), 1.0, places=5)
        self.assertAlmostEqual(float(cb_dome["player_flt"][0, 225]), 0.0, places=5)
        self.assertAlmostEqual(float(cb_dome["player_flt"][0, 226]), 0.0, places=5)
        self.assertAlmostEqual(float(cb_dome["enemy_flt"][0, 0, 60]), 0.0, places=5)
        self.assertAlmostEqual(float(cb_dome["enemy_flt"][0, 0, 62]), 0.0, places=5)
        # Verify replay_state preserves episode_rewards across mid-episode reward config change
        env_rw = C.VecStsEnv(1, ascension=0, base_seed=77, num_threads=1, character="ironclad")
        for _ in range(15):
            phases, _, _, _, _ = env_rw.get_phases_and_versions()
            if int(phases[0]) == C.PHASE_COMBAT:
                ob = env_rw.encode_combat_batch(_slot_arr(0))
                aid = int(ob["legal_action_id"][0, 0])
            elif int(phases[0]) == C.PHASE_UPPER:
                ob = env_rw.encode_upper_batch(_slot_arr(0))
                aid = int(ob["legal_action_id"][0, 0])
            else:
                aid = 0
            env_rw.step_all(np.array([aid], dtype=np.int32), True)
        rep = env_rw.get_replay_state()
        self.assertIn("episode_rewards", rep)
        orig_ep_rew = float(rep["episode_rewards"][0])
        rc_zero = C.RewardConfig()
        rc_zero.floor_reward = 0.0
        rc_zero.act1_bonus = 0.0
        env_rw2 = C.VecStsEnv(1, ascension=0, base_seed=999, num_threads=1, reward_config=rc_zero, character="ironclad")
        env_rw2.load_replay_state(rep)
        rep2 = env_rw2.get_replay_state()
        self.assertAlmostEqual(float(rep2["episode_rewards"][0]), orig_ep_rew, places=6)

    def test_obs_audit_fixes_relic_ready_and_corruption_fnp(self):
        # 1. overworldRelicCounter ready thresholds match combatRelicCounter
        env = C.VecStsEnv(2, ascension=20, base_seed=515, num_threads=1, character="ironclad")
        ib = C.relic_id_by_name("INCENSE_BURNER")
        hf = C.relic_id_by_name("HAPPY_FLOWER")
        nun = C.relic_id_by_name("NUNCHAKU")
        ink = C.relic_id_by_name("INK_BOTTLE")
        sun = C.relic_id_by_name("SUNDIAL")
        jw = C.encounter_id_by_name("JAW_WORM")
        env.test_add_relic(0, ib, 2)
        env.test_add_relic(0, hf, 1)
        env.test_add_relic(0, nun, 4)
        env.test_add_relic(0, ink, 5)
        env.test_add_relic(0, sun, 1)
        env.test_add_relic(1, ib, 5)
        env.test_add_relic(1, hf, 2)
        env.test_add_relic(1, nun, 9)
        env.test_add_relic(1, ink, 9)
        env.test_add_relic(1, sun, 2)
        uo = env.encode_upper_batch(np.array([0, 1], dtype=np.int32))
        for s_i, exp in [(0, 0.0), (1, 1.0)]:
            u_ids = list(uo["rcounter_id"][s_i, :uo["n_rcounters"][s_i]])
            for rid in (ib, hf, nun, ink, sun):
                self.assertAlmostEqual(float(uo["rcounter_flt"][s_i, u_ids.index(rid + 1), 2]), exp, places=5)
        # Cross-screen parity with combat for relics that do NOT auto-tick on turn 1
        env.test_enter_battle(0, jw)
        env.test_enter_battle(1, jw)
        cb = env.encode_combat_batch(np.array([0, 1], dtype=np.int32))
        for s_i in (0, 1):
            u_ids = list(uo["rcounter_id"][s_i, :uo["n_rcounters"][s_i]])
            c_ids = list(cb["rcounter_id"][s_i, :cb["n_rcounters"][s_i]])
            for rid in (nun, ink, sun):
                np.testing.assert_allclose(
                    uo["rcounter_flt"][s_i, u_ids.index(rid + 1)],
                    cb["rcounter_flt"][s_i, c_ids.index(rid + 1)],
                    atol=1e-6,
                )

        # 2. Corruption sets Skill hf[11] (doesExhaust=1) & Feel No Pain adds to legal_act_flt[3] (effBlk)
        env2 = C.VecStsEnv(1, ascension=20, base_seed=516, num_threads=1, character="ironclad")
        env2.test_enter_battle(0, jw)
        env2.test_set_energy(0, 6)
        corr = C.card_id_by_name("CORRUPTION")
        fnp = C.card_id_by_name("FEEL_NO_PAIN")
        defend = C.card_id_by_name("DEFEND_RED")
        env2.test_set_hand(0, [(corr, 0, 0), (fnp, 0, 0), (defend, 0, 0)])
        env2.step_all(np.array([C.COMBAT_PLAY_UNTARGETED + 0], dtype=np.int32), False)
        env2.step_all(np.array([C.COMBAT_PLAY_UNTARGETED + 0], dtype=np.int32), False)
        cb2 = env2.encode_combat_batch(_slot_arr(0))
        self.assertAlmostEqual(float(cb2["hand_flt"][0, 0, 1]), 0.0, places=5)   # effCost == 0 under Corruption
        self.assertAlmostEqual(float(cb2["hand_flt"][0, 0, 11]), 1.0, places=5)  # doesExhaust == 1 under Corruption
        n_leg = int(cb2["n_legal"][0])
        d_pos = [int(cb2["legal_action_id"][0, k]) for k in range(n_leg)].index(C.COMBAT_PLAY_UNTARGETED + 0)
        # Defend (5 block) + Feel No Pain (3 block) = 8 block!
        self.assertAlmostEqual(float(cb2["legal_act_flt"][0, d_pos, 3]) * 50.0, 8.0, places=4)

    @unittest.expectedFailure
    def test_obs1015_6_upper_drinkable_potion_slot_invariance_v24(self) -> None:
        """TODO V2-OBS24-POTION-SLOT: upper_obs_v21.h:146 writes physical belt slot i/5.0 into obj_flt[0]
        for drinkable upper potions (kind==17), breaking OBS-1015.6 slot invariance in Block O / V(s).
        """
        env = C.VecStsEnv(2, ascension=20, base_seed=777, num_threads=1, character="ironclad")
        fruit = C.potion_id_by_name("Fruit Juice")
        assert fruit > 0, "Fruit Juice lookup failed"
        # Advance both slots to MAP_SCREEN identically, then place single Fruit Juice in slot 0 vs slot 1
        env.step_all(np.array([C.UPPER_NEOW + 0, C.UPPER_NEOW + 0], dtype=np.int32), False)
        env.test_set_potions(0, [fruit, 0])
        env.test_set_potions(1, [0, fruit])
        uo = env.encode_upper_batch(np.array([0, 1], dtype=np.int32))
        p0_idx = [j for j in range(int(uo["n_obj"][0])) if int(uo["obj_kind"][0, j]) == 17]
        p1_idx = [j for j in range(int(uo["n_obj"][1])) if int(uo["obj_kind"][1, j]) == 17]
        assert len(p0_idx) == 1 and len(p1_idx) == 1, f"expected 1 drinkable potion obj per slot, got {p0_idx}, {p1_idx}"
        np.testing.assert_allclose(uo["obj_flt"][0, p0_idx[0]], uo["obj_flt"][1, p1_idx[0]], atol=1e-6)

    def test_clone_slot_prefix_version_history_and_next_seed(self):
        """clone_slot must strictly advance dst prefixVersion past max(dst, src), copy actionHistory,
        and preserve dst's own nextSeed stream."""
        env = C.VecStsEnv(2, ascension=20, base_seed=303, num_threads=1, character="ironclad")
        # Advance slot 1 into a battle multiple times so slot 1 has a HIGHER prefixVersion than slot 0
        for _ in range(8):
            env.reset_slot(1, 0)
        # Advance slot 0 by 2 valid upper steps so slot 0 has non-empty action history
        for _ in range(2):
            ph, _, _, _, _ = env.get_phases_and_versions()
            if int(ph[0]) == C.PHASE_UPPER:
                uo = env.encode_upper_batch(np.array([0], dtype=np.int32))
                a0 = int(uo["legal_action_id"][0, 0])
            else:
                a0 = 0
            env.step_all(np.array([a0, -1], dtype=np.int32), False)
        rep_before = env.get_replay_state()
        ver0_before = int(env.slot_info(0)["prefix_version"])
        ver1_before = int(env.slot_info(1)["prefix_version"])
        self.assertGreater(ver1_before, ver0_before)
        next_seed_1_before = int(rep_before["next_seeds"][1])
        hist0_before = rep_before["action_history"][rep_before["action_offsets"][0]:rep_before["action_offsets"][1]].copy()
        self.assertEqual(len(hist0_before), 2)

        env.clone_slot(0, 1)
        ver1_after = int(env.slot_info(1)["prefix_version"])
        self.assertGreater(ver1_after, ver1_before)
        self.assertGreater(ver1_after, ver0_before)
        rep_after = env.get_replay_state()
        self.assertEqual(int(rep_after["next_seeds"][1]), next_seed_1_before)
        hist1_after = rep_after["action_history"][rep_after["action_offsets"][1]:rep_after["action_offsets"][2]]
        np.testing.assert_array_equal(hist1_after, hist0_before)

    def test_mid_start_pool_capture_spawn_determinism_and_bit_exact_replay(self):
        """Natural Act-entry mid-start pool captures genuine Floor-1 Act transitions, spawns
        redeterminized mid-start slots cleanly (deterministic across thread counts), and
        round-trips bit-for-bit through get_replay_state() / load_replay_state()."""
        from sts2.v2.config import build_native_reward_config, get_reward_preset

        rcfg = build_native_reward_config(get_reward_preset("static_heart25"), heavenly_punishment=True)
        # Run two identical envs (1 thread vs 4 threads) on A0 with strong greedy card play to reach Act 2 quickly
        def _step_policy(env_obj, steps):
            for _ in range(steps):
                ph, _, _, _, _ = env_obj.get_phases_and_versions()
                acts = np.zeros(env_obj.num_envs, dtype=np.int32)
                u = np.nonzero(ph == C.PHASE_UPPER)[0].astype(np.int32)
                c = np.nonzero(ph == C.PHASE_COMBAT)[0].astype(np.int32)
                if len(u) > 0:
                    uo = env_obj.encode_upper_batch(u)
                    acts[u] = uo["legal_action_id"][:, 0]
                if len(c) > 0:
                    co = env_obj.encode_combat_batch(c)
                    # Play attacks/cards (last legal action) rather than instant End Turn so we beat Act 1!
                    last = np.maximum(0, co["n_legal"].astype(np.intp) - 1)
                    acts[c] = co["legal_action_id"][np.arange(len(c)), last]
                env_obj.step_all(acts, True)

        env1 = C.VecStsEnv(4, ascension=0, base_seed=2026, num_threads=1, reward_config=rcfg, character="ironclad")
        env1.configure_mid_start(3, max_per_bucket=64, min_bucket_size=1, max_uses=0, rng_seed=99991)
        env_mt = C.VecStsEnv(4, ascension=0, base_seed=2026, num_threads=4, reward_config=rcfg, character="ironclad")
        env_mt.configure_mid_start(3, max_per_bucket=64, min_bucket_size=1, max_uses=0, rng_seed=99991)

        # Give full-run slots (0..2) enough steps to reach Act 2, accumulate >4 snapshots (poolCount > numEnvs!),
        # and spawn mid-start slot 3
        saw_mid_spawn = False
        saw_multi_chunk_pool = False
        for _ in range(250):
            _step_policy(env1, 40)
            _step_policy(env_mt, 40)
            sa1 = env1.get_slot_start_acts()
            sam = env_mt.get_slot_start_acts()
            np.testing.assert_array_equal(sa1, sam)
            self.assertEqual(env1.get_mid_start_pool_sizes(), env_mt.get_mid_start_pool_sizes())
            if np.any(sa1 >= 2):
                saw_mid_spawn = True
            if sum(env1.get_mid_start_pool_sizes()) > env1.num_envs:
                saw_multi_chunk_pool = True
            if saw_mid_spawn and saw_multi_chunk_pool:
                break
        self.assertTrue(saw_mid_spawn, f"Expected mid-start spawn from Act 2 pool; pool={env1.get_mid_start_pool_sizes()}")
        self.assertTrue(saw_multi_chunk_pool, f"Expected poolCount > numEnvs for multi-chunk restore test; pool={env1.get_mid_start_pool_sizes()}")

        # Verify bit-exact self-contained replay save/restore into a bare unconfigured VecStsEnv!
        rep = env1.get_replay_state()
        self.assertTrue(np.any(rep["fork_steps"] >= 0))
        self.assertTrue(np.any(rep["fork_redet_nonces"] != 0))
        self.assertTrue(rep["mid_start_enabled"])
        env2 = C.VecStsEnv(4, ascension=0, base_seed=777777, num_threads=2, reward_config=rcfg, character="ironclad")
        env2.load_replay_state(rep)
        self.assertEqual(env2.get_mid_start_pool_sizes(), env1.get_mid_start_pool_sizes())
        np.testing.assert_array_equal(env2.get_slot_start_acts(), env1.get_slot_start_acts())

        # Step both env1 and env2 identically for 40 more steps and assert BIT-EXACT match on every step!
        for _ in range(40):
            ph1, _, r1, a1, f1 = env1.get_phases_and_versions()
            ph2, _, r2, a2, f2 = env2.get_phases_and_versions()
            np.testing.assert_array_equal(ph1, ph2)
            np.testing.assert_array_equal(r1, r2)
            np.testing.assert_array_equal(a1, a2)
            np.testing.assert_array_equal(f1, f2)
            np.testing.assert_array_equal(env1.get_slot_start_acts(), env2.get_slot_start_acts())
            acts = np.zeros(4, dtype=np.int32)
            u = np.nonzero(ph1 == C.PHASE_UPPER)[0].astype(np.int32)
            c = np.nonzero(ph1 == C.PHASE_COMBAT)[0].astype(np.int32)
            if len(u) > 0:
                uo1 = env1.encode_upper_batch(u)
                uo2 = env2.encode_upper_batch(u)
                for k in ("legal_action_id", "obj_flt", "deck_id", "relic_id", "map_room"):
                    np.testing.assert_array_equal(uo1[k], uo2[k])
                acts[u] = uo1["legal_action_id"][:, 0]
            if len(c) > 0:
                co1 = env1.encode_combat_batch(c)
                co2 = env2.encode_combat_batch(c)
                for k in ("legal_action_id", "player_flt", "hand_flt", "enemy_flt"):
                    np.testing.assert_array_equal(co1[k], co2[k])
                last = np.maximum(0, co1["n_legal"].astype(np.intp) - 1)
                acts[c] = co1["legal_action_id"][np.arange(len(c)), last]
            rew1, dn1, tr1, _, _ = env1.step_all(acts, True)
            rew2, dn2, tr2, _, _ = env2.step_all(acts, True)
            np.testing.assert_array_equal(rew1, rew2)
            np.testing.assert_array_equal(dn1, dn2)
            np.testing.assert_array_equal(tr1, tr2)
            self.assertEqual(env1.get_mid_start_pool_sizes(), env2.get_mid_start_pool_sizes())

        # Verify bad replay offsets raise ValueError cleanly (no std::terminate crash in parallelFor!)
        bad_rep = dict(rep)
        bad_rep["pool_action_offsets"] = np.array([-1] * len(rep["pool_action_offsets"]), dtype=np.int32)
        with self.assertRaises(ValueError):
            env2.load_replay_state(bad_rep)


if __name__ == "__main__":
    unittest.main()
