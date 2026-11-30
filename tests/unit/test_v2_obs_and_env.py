import unittest
import numpy as np

import sts_v2_native as C


def _slot_arr(idx: int) -> np.ndarray:
    return np.array([idx], dtype=np.int32)


class TestV2ObsAndEnv(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
