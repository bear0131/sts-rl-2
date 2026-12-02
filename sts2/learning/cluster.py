"""The training ring. Local config specifies its size and the next SSH peer."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import torch

from .ring import SshRingAllReduce, ParallelRingAllReduce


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
        peer = args["next"]
        key = Path(args["key"])
        links = []
        self.markers = []
        try:
            for i in range(args.get("streams", 4)):
                port = int(args["port"]) + i

                def ready():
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
