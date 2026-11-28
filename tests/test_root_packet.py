import unittest

import numpy as np
import torch

from tests.integration.root_packet import contexts, packet, unpack


def root(na, budget):
    nw = (budget + na - 1) // na
    return dict(
        action_bits=np.arange(na, dtype=np.uint32) + 0x90000000,
        semantic=np.arange(na, dtype=np.uint64) + np.uint64(2**63 + 7),
        worlds=np.arange(nw * 5, dtype=np.uint64).reshape(nw, 5) + np.uint64(2**63 + 31),
        snapshot=dict(
            portable=True,
            outcome=0,
            input_state=1,
            words=np.arange(na + 4, dtype=np.uint64) + np.uint64(2**63),
        ),
        budget=budget,
        temperature=1.0,
        eligible=True,
        order=np.arange(na),
        nonce=2**62 + na,
        max_hp=61,
        depth_limit=200,
        boss=False,
        prefix=73,
        relics=np.array([12, 0, 7], np.int32),
        relic_counters=np.array([-0.0, 0.25, -0.5], np.float32),
        observation=dict(
            run_keys=np.array([0.125, -1.0, 0.5], np.float32),
            ascension=np.array([0.25], np.float32),
            deck_ids=np.array([3, 4]),
            outer_deck_misc=np.array([1.0, -0.25], np.float32),
        ),
    )


class RootPacketTest(unittest.TestCase):
    def test_rejects_wrong_action_order_and_incomplete_worlds_before_publication(self):
        row = root(2, 5)
        row["order"] = np.array([1, 0])
        with self.assertRaisesRegex(ValueError, "opening"):
            packet({0: row}, 3, 2, 8, 8, 4)
        row["order"] = np.array([0, 1])
        row["worlds"] = row["worlds"][:-1]
        with self.assertRaisesRegex(ValueError, "opening"):
            packet({0: row}, 3, 2, 8, 8, 4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_sparse_slots_have_their_original_bits_worlds_owner_and_run_context(self):
        rows = {7: root(2, 5), 2: root(5, 8)}
        words, block, width = packet(rows, 3, 2, 9, 8, 4)
        block[:, 0] = [4, 1]
        block[:, 2] = [49, 37]
        staged = torch.from_numpy(words.view(np.int64)).cuda()

        def arr(shape, kind=torch.int32):
            return torch.full((shape,) if isinstance(shape, int) else shape, -1, device="cuda", dtype=kind)

        ids, lengths = arr(2), arr(2)
        snap = arr((2, 8192), torch.int64)
        nonce, gen = arr(6, torch.int64), arr(6, torch.int64)
        na, bud, boss, hp, depth = [arr(6) for _ in range(5)]
        temp = arr(6, torch.float64)
        stop, done, dynamic, prefix, owner = [arr(6) for _ in range(5)]
        relic, counter, misc = arr((6, 3)), arr((6, 3), torch.float32), arr((6, 2), torch.float32)
        bits, keys, worlds = arr((6, 9)), arr((6, 9), torch.int64), arr((6, 8, 5), torch.int64)
        unpack[(2, (width + 255) // 256)](
            staged,
            ids,
            lengths,
            snap,
            nonce,
            gen,
            na,
            bud,
            boss,
            hp,
            depth,
            temp,
            stop,
            done,
            dynamic,
            prefix,
            relic,
            counter,
            misc,
            bits,
            keys,
            worlds,
            owner,
            3,
            2,
            9,
            8,
            256,
        )
        ctx, chain, owners = arr((6, 68), torch.float32), arr((6, 8, 68), torch.float32), arr((6, 8))
        contexts[(2, 2)](staged, ctx, chain, owners, 8, 512)
        self.assertEqual(ids.tolist(), [4, 1])
        self.assertEqual(gen.tolist(), [-1, 37, -1, -1, 49, -1])
        for j, (key, r) in enumerate(rows.items()):
            slot = int(ids[j])
            n = len(r["action_bits"])
            w = len(r["worlds"])
            s = len(r["snapshot"]["words"])
            self.assertEqual(
                (int(na[slot]), int(bud[slot]), int(lengths[j]), int(owner[slot])), (n, r["budget"], s, key)
            )
            np.testing.assert_array_equal(snap[j, :s].cpu().numpy().view(np.uint64), r["snapshot"]["words"])
            np.testing.assert_array_equal(worlds[slot, :w].cpu().numpy().view(np.uint64), r["worlds"])
            np.testing.assert_array_equal(bits[slot, :n].cpu().numpy().view(np.uint32), r["action_bits"])
            np.testing.assert_array_equal(keys[slot, :n].cpu().numpy().view(np.uint64), r["semantic"])
            np.testing.assert_array_equal(
                counter[slot].cpu().numpy().view(np.uint32), r["relic_counters"].view(np.uint32)
            )
            self.assertEqual(owners[slot].tolist(), [key] * 8)
            self.assertEqual(ctx[slot].tolist(), [0.0] * 64 + [0.125, -1.0, 0.5, 0.25])
            self.assertEqual(chain[slot].tolist(), [ctx[slot].tolist()] * 8)
            self.assertEqual((int(dynamic[slot]), int(nonce[slot]), int(prefix[slot])), (1, r["nonce"], 73))
