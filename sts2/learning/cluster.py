"""The training ring. Local config specifies its size and the next SSH peer."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import torch

from .ring import ParallelRingAllReduce, SshRingAllReduce, TcpRingAllReduce


def wait_for_listener(command, timeout=120):
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            probe = subprocess.run(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                timeout=min(12, remaining),
            )
        except subprocess.TimeoutExpired:
            continue
        if probe.returncode == 0:
            return
        time.sleep(min(0.5, remaining))
    raise TimeoutError("next rank did not open its listener")


class Cluster:
    def __init__(self, path, token):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", token):
            raise ValueError("use a unique short run ID")
        args = json.loads(path.read_text())
        self.rank = int(args["rank"])
        self.world_size = int(args.get("world_size", 4))
        self.grad_codec = str(args.get("grad_codec", "fp32"))
        if self.grad_codec not in ("fp32", "fp16_blk1024"):
            raise ValueError(f"unsupported grad_codec: {self.grad_codec!r}")
        if self.world_size < 2 or self.rank not in range(self.world_size):
            raise ValueError("invalid rank")
        transport = str(args.get("transport", "ssh"))
        if transport not in ("ssh", "tcp"):
            raise ValueError(f"unsupported cluster transport: {transport!r}")
        self.transport = transport
        peer = args["next"]
        links = []
        self.markers = []
        try:
            if transport == "tcp":
                raw_streams = args.get("streams", 1)
                if type(raw_streams) is not int or raw_streams not in (1, 2, 4, 8):
                    raise ValueError(f"unsupported TCP ring stream count: {raw_streams!r}")
                streams = raw_streams
                raw_timeout = args.get("timeout", 300.0)
                if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)) or raw_timeout <= 0:
                    raise ValueError(f"invalid TCP ring timeout: {raw_timeout!r}")
                timeout = float(raw_timeout)
                listen_host = str(args.get("listen_host", "127.0.0.1"))
                next_host = str(peer.get("host", "127.0.0.1"))
                listen_base = args["port"]
                next_base = peer["port"]
                if type(listen_base) is not int or type(next_base) is not int:
                    raise ValueError("TCP ring ports must be integers")
                if not (1 <= listen_base <= 65535 - streams + 1):
                    raise ValueError(f"invalid TCP listen port range [{listen_base}, {listen_base + streams})")
                if not (1 <= next_base <= 65535 - streams + 1):
                    raise ValueError(f"invalid TCP next port range [{next_base}, {next_base + streams})")
                local_aliases = {"127.0.0.1", "localhost", "0.0.0.0"}
                same_host = (
                    listen_host == next_host
                    or (listen_host in local_aliases and next_host in local_aliases)
                )
                if same_host and not (
                    listen_base + streams <= next_base
                    or next_base + streams <= listen_base
                ):
                    raise ValueError(
                        f"listen ports [{listen_base}, {listen_base + streams}) overlap "
                        f"next ports [{next_base}, {next_base + streams}) on {listen_host}"
                    )
                for i in range(streams):
                    links.append(
                        TcpRingAllReduce(
                            rank=self.rank,
                            world_size=self.world_size,
                            listen_host=listen_host,
                            listen_port=listen_base + i,
                            next_host=next_host,
                            next_port=next_base + i,
                            timeout=timeout,
                            stream_idx=i,
                            streams=streams,
                            grad_codec=self.grad_codec,
                            token=token,
                        )
                    )
            else:
                key = Path(args["key"])
                for i in range(args.get("streams", 4)):
                    port = int(args["port"]) + i

                    def ready(port=port):
                        prefix = f"/tmp/sts2-{token}-{port}-"
                        marker = Path(prefix + str(self.rank))
                        marker.touch(exist_ok=False)
                        self.markers.append(marker)
                        target = prefix + str((self.rank + 1) % self.world_size)
                        wait_for_listener([
                            "ssh", "-i", str(key), "-o", "BatchMode=yes",
                            "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=6",
                            "-p", str(peer["port"]), f"{peer['user']}@{peer['host']}",
                            f"test -f {target}",
                        ])

                    links.append(
                        SshRingAllReduce(
                            rank=self.rank,
                            world_size=self.world_size,
                            next_host=peer["host"],
                            next_port=peer["port"],
                            next_user=peer["user"],
                            ssh_key=key,
                            listen_port=port,
                            timeout=300,
                            ready_barrier=ready,
                        )
                    )
            self.ring = ParallelRingAllReduce(links) if len(links) > 1 else links[0]
            self.link = links[0]
            self._grad_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"cluster-grad-{self.rank}"
            )
        except BaseException:
            for link in links:
                link.close()
            for marker in self.markers:
                marker.unlink(missing_ok=True)
            raise

    def scalars(self, values):
        names = sorted(values)
        vector = torch.tensor([values[k] for k in names], dtype=torch.float32)
        result, _ = self.ring.average(vector, schema=names)
        return dict(zip(names, result.tolist(), strict=True))

    def start_gradients(self, core):
        """Launch ring AllReduce of `core` (nn.Module or iterable of Parameters) on a background thread.

        Copies the flat gradient vector from GPU -> CPU synchronously so the caller
        may safely overlap unrelated GPU work with the WAN ring transfer, then call
        `finish_gradients(handle)`. Multiple `start_gradients` calls execute strictly FIFO
        on the single `_grad_pool` worker thread with zero socket interleaving.
        """
        raw_params = core.parameters() if isinstance(core, torch.nn.Module) else core
        params = [p for p in raw_params if p.requires_grad]
        if not params:
            return ([], torch.device("cpu"), None)
        vector = torch.cat(
            [
                (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                for p in params
            ]
        )
        cpu_vec = vector.cpu().contiguous()
        fut = self._grad_pool.submit(
            self.ring.average, cpu_vec, codec=getattr(self, "grad_codec", "fp32")
        )
        return (params, vector.device, fut)

    def finish_gradients(self, handle) -> None:
        params, dev, fut = handle
        if fut is None:
            return
        reduced, _ = fut.result()
        reduced = reduced.to(dev)
        offset = 0
        for p in params:
            size = p.numel()
            p.grad = reduced[offset : offset + size].reshape_as(p)
            offset += size

    def gradients(self, core):
        self.finish_gradients(self.start_gradients(core))

    def gather(self, payload):
        lengths = np.array([len(payload)], dtype=np.int64)
        data = np.frombuffer(payload, dtype=np.uint8)
        output = {self.rank: payload}
        for i in range(1, self.world_size):
            next_len = np.empty_like(lengths)
            self.link._exchange(lengths, next_len)
            if not 0 <= next_len[0] <= 128 * 1024 * 1024:
                raise ValueError("invalid rank payload size")
            other = np.empty(int(next_len[0]), dtype=np.uint8)
            self.link._exchange(data, other)
            output[(self.rank - i) % self.world_size] = other.tobytes()
            lengths, data = next_len, other
        return output

    def close(self):
        try:
            self.ring.close()
        finally:
            try:
                if hasattr(self, "_grad_pool"):
                    self._grad_pool.shutdown(wait=True, cancel_futures=True)
            finally:
                for marker in self.markers:
                    marker.unlink(missing_ok=True)
