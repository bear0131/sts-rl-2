"""The four-rank 5090 transport. Local config specifies only the next SSH peer."""

import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import torch

from .ring import SshRingAllReduce, ParallelRingAllReduce


class Cluster:
    def __init__(self, path, token):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", token):
            raise ValueError("use a unique short run ID")
        args = json.loads(path.read_text())
        self.rank = int(args["rank"])
        self.world_size = 4
        if self.rank not in range(4):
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
                    target = prefix + str((self.rank + 1) % 4)
                    deadline = time.monotonic() + 120
                    while time.monotonic() < deadline:
                        proc = subprocess.run(
                            [
                                "ssh",
                                "-i",
                                str(key),
                                "-o",
                                "BatchMode=yes",
                                "-o",
                                "StrictHostKeyChecking=accept-new",
                                "-o",
                                "ConnectTimeout=6",
                                "-p",
                                str(peer["port"]),
                                f"{peer['user']}@{peer['host']}",
                                f"test -f {target}",
                            ],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            timeout=12,
                        )
                        if proc.returncode == 0:
                            return
                        time.sleep(0.5)
                    raise TimeoutError("next rank did not open its listener")

                links.append(
                    SshRingAllReduce(
                        rank=self.rank,
                        world_size=4,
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

    def gradients(self, core):
        params = [p for p in core.parameters() if p.requires_grad]
        vector = torch.cat(
            [
                (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                for p in params
            ]
        )
        reduced, _ = self.ring.average(vector.cpu().contiguous())
        # The training model is on one device. Transfer the flat result once and
        # keep disjoint gradient views alive through clipping and Adam.
        reduced = reduced.to(vector.device)
        offset = 0
        for p in params:
            size = p.numel()
            p.grad = reduced[offset : offset + size].reshape_as(p)
            offset += size

    def gather(self, payload):
        lengths = np.array([len(payload)], dtype=np.int64)
        data = np.frombuffer(payload, dtype=np.uint8)
        output = {self.rank: payload}
        for i in range(1, 4):
            next_len = np.empty_like(lengths)
            self.link._exchange(lengths, next_len)
            if not 0 <= next_len[0] <= 128 * 1024 * 1024:
                raise ValueError("invalid rank payload size")
            other = np.empty(int(next_len[0]), dtype=np.uint8)
            self.link._exchange(data, other)
            output[(self.rank - i) % 4] = other.tobytes()
            lengths, data = next_len, other
        return output

    def close(self):
        try:
            self.ring.close()
        finally:
            for marker in self.markers:
                marker.unlink(missing_ok=True)
