"""Unit tests for direct TCP ring transport (single-node / LAN multi-GPU)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import socket
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from sts2.learning.cluster import Cluster


def _reserve_port_blocks(world_size: int, stride: int) -> list[int]:
    """Find `world_size` disjoint free TCP port ranges on 127.0.0.1."""
    for base in range(32000, 58000, world_size * stride + 17):
        sockets: list[socket.socket] = []
        ok = True
        try:
            for r in range(world_size):
                for s in range(stride):
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    try:
                        sock.bind(("127.0.0.1", base + r * stride + s))
                        sockets.append(sock)
                    except OSError:
                        ok = False
                        break
                if not ok:
                    break
        finally:
            for sock in sockets:
                sock.close()
        if ok:
            return [base + r * stride for r in range(world_size)]
    raise RuntimeError("failed to find disjoint local TCP ports for test")


class TcpRingClusterTest(unittest.TestCase):
    def _run_four_rank_cluster(
        self, *, streams: int, grad_codec: str, ports: list[int] | None = None
    ) -> list[int]:
        world_size = 4
        if ports is None:
            ports = _reserve_port_blocks(world_size, max(streams, 4))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_paths = []
            for r in range(world_size):
                cfg = {
                    "rank": r,
                    "world_size": world_size,
                    "transport": "tcp",
                    "listen_host": "127.0.0.1",
                    "port": ports[r],
                    "streams": streams,
                    "grad_codec": grad_codec,
                    "timeout": 15.0,
                    "next": {
                        "host": "127.0.0.1",
                        "port": ports[(r + 1) % world_size],
                    },
                }
                p = root / f"cluster_rank{r}.json"
                p.write_text(json.dumps(cfg))
                cfg_paths.append(p)

            def worker(rank: int):
                cluster = Cluster(cfg_paths[rank], f"tcp-test-{streams}-{grad_codec}")
                try:
                    scalars = cluster.scalars({"loss": float(rank + 1), "steps": 10.0 * rank})
                    gathered = cluster.gather(f"hello-from-{rank}".encode())

                    # Exercise both below (65535) and at/above (65536) the parallel striping threshold.
                    torch.manual_seed(2000 + rank)
                    small_raw = torch.randn(65535, dtype=torch.float32)
                    small_buf = small_raw.clone()
                    small_red, _ = cluster.ring.average(small_buf, codec=grad_codec)

                    torch.manual_seed(1000 + rank)
                    model = torch.nn.Sequential(
                        torch.nn.Linear(256, 512, bias=True),
                        torch.nn.Linear(512, 16, bias=True),
                    )
                    for p in model.parameters():
                        p.grad = torch.randn_like(p)
                    raw_flat = torch.cat([p.grad.reshape(-1).clone() for p in model.parameters()])
                    handle = cluster.start_gradients(model)
                    cluster.finish_gradients(handle)
                    reduced_flat = torch.cat([p.grad.reshape(-1).clone() for p in model.parameters()])
                    return scalars, gathered, small_raw, small_red, raw_flat, reduced_flat
                finally:
                    cluster.close()

            with ThreadPoolExecutor(max_workers=world_size) as ex:
                results = list(ex.map(worker, range(world_size)))

            expected_scalars = {"loss": 2.5, "steps": 15.0}
            expected_gathered = {r: f"hello-from-{r}".encode() for r in range(world_size)}
            expected_small = torch.stack([r[2] for r in results], dim=0).mean(dim=0)
            expected_grad = torch.stack([r[4] for r in results], dim=0).mean(dim=0)

            for r, (scalars, gathered, _sraw, sred, _raw, reduced) in enumerate(results):
                self.assertEqual(scalars, expected_scalars)
                self.assertEqual(gathered, expected_gathered)
                self.assertTrue(torch.equal(sred, results[0][3]))
                self.assertTrue(
                    torch.equal(reduced, results[0][5]),
                    f"rank {r} reduced gradient differs from rank 0 under {grad_codec}",
                )
                if grad_codec == "fp32":
                    self.assertTrue(torch.allclose(sred, expected_small, atol=1e-6, rtol=1e-5))
                    self.assertTrue(torch.allclose(reduced, expected_grad, atol=1e-6, rtol=1e-5))
                else:
                    self.assertTrue(torch.allclose(sred, expected_small, atol=2e-3, rtol=5e-3))
                    self.assertTrue(torch.allclose(reduced, expected_grad, atol=2e-3, rtol=5e-3))
        return ports

    def test_four_rank_tcp_fp32_and_port_restart(self) -> None:
        ports = self._run_four_rank_cluster(streams=1, grad_codec="fp32")
        # Re-open immediately on the exact same ports to verify clean socket teardown.
        self._run_four_rank_cluster(streams=1, grad_codec="fp32", ports=ports)
        self._run_four_rank_cluster(streams=2, grad_codec="fp32")
        self._run_four_rank_cluster(streams=4, grad_codec="fp32")

    def test_four_rank_tcp_fp16_blk1024_single_and_striped(self) -> None:
        self._run_four_rank_cluster(streams=1, grad_codec="fp16_blk1024")
        self._run_four_rank_cluster(streams=4, grad_codec="fp16_blk1024")

    def test_tcp_rejects_overlapping_and_invalid_ports(self) -> None:
        bad_configs = [
            {
                "rank": 0, "world_size": 4, "transport": "tcp",
                "port": 41000, "streams": 4, "next": {"host": "127.0.0.1", "port": 41002},
            },
            {
                "rank": 0, "world_size": 4, "transport": "tcp",
                "listen_host": "0.0.0.0", "port": 41010, "streams": 1,
                "next": {"host": "127.0.0.1", "port": 41010},
            },
            {
                "rank": 0, "world_size": 4, "transport": "tcp",
                "port": 0, "streams": 1, "next": {"host": "127.0.0.1", "port": 41020},
            },
            {
                "rank": 0, "world_size": 4, "transport": "tcp",
                "port": 65534, "streams": 4, "next": {"host": "127.0.0.1", "port": 41030},
            },
        ]
        with TemporaryDirectory() as tmp:
            for idx, cfg in enumerate(bad_configs):
                p = Path(tmp) / f"bad_{idx}.json"
                p.write_text(json.dumps(cfg))
                with self.assertRaises(ValueError):
                    Cluster(p, f"bad-port-{idx}")

    def test_tcp_rejects_miswired_ring_topology_on_all_affected_ranks(self) -> None:
        world_size = 4
        ports = _reserve_port_blocks(world_size, 2)
        # Swap rank0/rank1 successors: 0->2, 1->0, 2->3, 3->1 (every rank has a bad predecessor or successor).
        bad_next = [2, 0, 3, 1]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_paths = []
            for r in range(world_size):
                p = root / f"bad_rank{r}.json"
                p.write_text(
                    json.dumps(
                        {
                            "rank": r,
                            "world_size": world_size,
                            "transport": "tcp",
                            "port": ports[r],
                            "streams": 1,
                            "timeout": 4.0,
                            "next": {"host": "127.0.0.1", "port": ports[bad_next[r]]},
                        }
                    )
                )
                cfg_paths.append(p)

            def open_cluster(rank: int):
                try:
                    c = Cluster(cfg_paths[rank], "miswired-test")
                    c.close()
                    return "ok"
                except Exception as exc:
                    return type(exc).__name__

            with ThreadPoolExecutor(max_workers=world_size) as ex:
                outcomes = list(ex.map(open_cluster, range(world_size)))
            self.assertEqual(outcomes, ["ValueError"] * world_size)

    def test_tcp_rejects_codec_and_token_and_stream_mismatch(self) -> None:
        for kind in ("codec", "token", "streams"):
            world_size = 2
            ports = _reserve_port_blocks(world_size, 2)
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfgs = []
                tokens = ["run-a", "run-b"] if kind == "token" else ["run-a", "run-a"]
                codecs = ["fp32", "fp16_blk1024"] if kind == "codec" else ["fp32", "fp32"]
                streams_list = [1, 2] if kind == "streams" else [1, 1]
                for r in range(world_size):
                    p = root / f"mm_{kind}_{r}.json"
                    p.write_text(
                        json.dumps(
                            {
                                "rank": r,
                                "world_size": world_size,
                                "transport": "tcp",
                                "port": ports[r],
                                "streams": streams_list[r],
                                "grad_codec": codecs[r],
                                "timeout": 4.0,
                                "next": {"host": "127.0.0.1", "port": ports[(r + 1) % world_size]},
                            }
                        )
                    )
                    cfgs.append(p)

                def open_cluster(rank: int):
                    try:
                        c = Cluster(cfgs[rank], tokens[rank])
                        c.close()
                        return "ok"
                    except Exception as exc:
                        return type(exc).__name__

                with ThreadPoolExecutor(max_workers=world_size) as ex:
                    outcomes = list(ex.map(open_cluster, range(world_size)))
                self.assertEqual(outcomes, ["ValueError", "ValueError"], f"failed for {kind}: {outcomes}")

    def test_rejects_unknown_transport(self) -> None:
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_transport.json"
            p.write_text(
                json.dumps(
                    {
                        "rank": 0,
                        "world_size": 4,
                        "transport": "udp",
                        "port": 42000,
                        "next": {"host": "127.0.0.1", "port": 42010},
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "unsupported cluster transport"):
                Cluster(p, "bad-transport")


if __name__ == "__main__":
    unittest.main()
