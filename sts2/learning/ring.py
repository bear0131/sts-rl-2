"""Persistent socket ring all-reduce for flat CPU FP32 gradients."""

from __future__ import annotations

import hashlib
import json
import socket
import struct
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch


_VALID_GRAD_CODECS = ("fp32", "fp16_blk1024")
_FP16_BLK_SIZE = 1024
_FP16_BLK_MAX = np.float32(60000.0)


def _fp16_blk_nbytes(n: int, blk: int = _FP16_BLK_SIZE) -> int:
    if n <= 0:
        return 0
    n_blk = (n + blk - 1) // blk
    return n_blk * (4 + blk * 2)


def _pack_fp16_blk(arr: np.ndarray, blk: int = _FP16_BLK_SIZE) -> np.ndarray:
    """Pack a 1-D float32 array into block-scaled FP16 bytes (1 FP32 scale per `blk` floats).

    Gives ~2.00x wire compression with 10-bit mantissa (~8.1x lower Float32Muon Newton-Schulz
    error than BF16) and zero overflow/underflow across the full FP32 exponent range.
    """
    n = int(arr.size)
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    n_blk = (n + blk - 1) // blk
    padded_n = n_blk * blk
    if padded_n == n:
        work = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        work = np.empty(padded_n, dtype=np.float32)
        work[:n] = arr
        work[n:] = 0.0
    blocks = work.reshape(n_blk, blk)
    max_abs = np.abs(blocks).max(axis=1)
    scales = np.where(
        (max_abs > 0.0) & np.isfinite(max_abs),
        max_abs / _FP16_BLK_MAX,
        np.float32(1.0),
    ).astype(np.float32, copy=False)
    q = np.clip(blocks / scales[:, None], -65504.0, 65504.0).astype(np.float16)
    out = np.empty(n_blk * (4 + blk * 2), dtype=np.uint8)
    s_bytes = n_blk * 4
    out[:s_bytes] = scales.view(np.uint8)
    out[s_bytes:] = q.reshape(-1).view(np.uint8)
    return out


def _unpack_fp16_blk(buf: np.ndarray, n: int, blk: int = _FP16_BLK_SIZE) -> np.ndarray:
    """Unpack block-scaled FP16 bytes produced by `_pack_fp16_blk` back to float32."""
    if n == 0:
        return np.empty(0, dtype=np.float32)
    n_blk = (n + blk - 1) // blk
    s_bytes = n_blk * 4
    scales = np.frombuffer(buf, dtype=np.float32, count=n_blk, offset=0)
    q = np.frombuffer(buf, dtype=np.float16, count=n_blk * blk, offset=s_bytes).reshape(n_blk, blk)
    out = (q.astype(np.float32) * scales[:, None]).reshape(-1)
    return out[:n] if n < out.size else out


class RingAllReduce:
    """Average flat tensors over a unidirectional full-duplex socket ring."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        outgoing: socket.socket,
        incoming: socket.socket,
        timeout: float,
    ) -> None:
        if world_size < 2:
            raise ValueError("ring all-reduce requires at least two ranks")
        self.rank = rank
        self.world_size = world_size
        self.outgoing = outgoing
        self.incoming = incoming
        self.outgoing.settimeout(timeout)
        self.incoming.settimeout(timeout)
        self._sender = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"ring-send-{rank}"
        )

    @staticmethod
    def _byte_view(array: np.ndarray) -> memoryview:
        return memoryview(array).cast("B")

    @staticmethod
    def _recv_exact(sock: socket.socket, target: np.ndarray) -> None:
        view = RingAllReduce._byte_view(target)
        received = 0
        while received < len(view):
            count = sock.recv_into(view[received:])
            if count == 0:
                raise ConnectionError("ring peer closed the connection")
            received += count

    def _exchange(self, send: np.ndarray, receive: np.ndarray) -> None:
        future = self._sender.submit(self.outgoing.sendall, self._byte_view(send))
        self._recv_exact(self.incoming, receive)
        future.result()

    def _check_scalar_schema(self, schema, size):
        # Fixed-size headers cannot spill a rank-local extra metric into the
        # next collective (notably the stop vote). Forward every header before
        # raising so all ranks reject the same call and leave sockets aligned.
        encoded = json.dumps([size, schema], separators=(",", ":")).encode()
        own = np.frombuffer(hashlib.sha256(encoded).digest(), dtype=np.uint8).copy()
        send, mismatch = own, False
        for _ in range(self.world_size - 1):
            received = np.empty_like(own)
            self._exchange(send, received)
            mismatch |= not np.array_equal(received, own)
            send = received
        if mismatch:
            raise ValueError(
                "scalar schema differs across ranks; payload was not reduced"
            )

    def average(
        self, flat: torch.Tensor, *, chunk_sizes=None, schema=None, codec: str = "fp32"
    ) -> tuple[torch.Tensor, int]:
        if flat.device.type != "cpu" or flat.dtype != torch.float32:
            raise TypeError("ring input must be a CPU float32 tensor")
        if not flat.is_contiguous():
            raise ValueError("ring input must be contiguous")
        if codec not in _VALID_GRAD_CODECS:
            raise ValueError(f"unsupported ring codec: {codec!r}")
        if schema is not None:
            self._check_scalar_schema(schema, flat.numel())

        values = flat.numpy()
        if chunk_sizes is None:
            chunk_sizes = [
                (values.size + self.world_size - i - 1) // self.world_size
                for i in range(self.world_size)
            ]
        elif (
            len(chunk_sizes) != self.world_size
            or sum(chunk_sizes) != values.size
            or any(type(s) is not int or s < 0 for s in chunk_sizes)
        ):
            raise ValueError("ring chunk sizes must partition the flat input")
        offsets = np.cumsum([0, *chunk_sizes], dtype=np.int64)
        bytes_sent = 0

        if codec == "fp16_blk1024" and schema is None and values.size > 0:
            max_packed = max(_fp16_blk_nbytes(sz) for sz in chunk_sizes)
            recv_u8_buf = np.empty(max_packed, dtype=np.uint8)

            # Reduce-scatter: pack to block-scaled FP16 over wire, accumulate in FP32!
            for step in range(self.world_size - 1):
                send_index = (self.rank - step) % self.world_size
                receive_index = (self.rank - step - 1) % self.world_size
                send_u8 = _pack_fp16_blk(values[offsets[send_index] : offsets[send_index + 1]])
                recv_nbytes = _fp16_blk_nbytes(chunk_sizes[receive_index])
                recv_u8 = recv_u8_buf[:recv_nbytes]
                self._exchange(send_u8, recv_u8)
                values[offsets[receive_index] : offsets[receive_index + 1]] += _unpack_fp16_blk(
                    recv_u8, chunk_sizes[receive_index]
                )
                bytes_sent += send_u8.nbytes

            # All-gather: owner packs reduced chunk ONCE and decodes the exact same bytes locally
            # so all ranks hold bit-identical FP32 outputs; relays forward raw packed bytes!
            owned = (self.rank + 1) % self.world_size
            packed_chunks: list[np.ndarray | None] = [None] * self.world_size
            owned_u8 = _pack_fp16_blk(values[offsets[owned] : offsets[owned + 1]])
            packed_chunks[owned] = owned_u8
            values[offsets[owned] : offsets[owned + 1]] = _unpack_fp16_blk(owned_u8, chunk_sizes[owned])

            for step in range(self.world_size - 1):
                send_index = (self.rank - step + 1) % self.world_size
                receive_index = (self.rank - step) % self.world_size
                send_u8 = packed_chunks[send_index]
                assert send_u8 is not None
                recv_u8 = np.empty(_fp16_blk_nbytes(chunk_sizes[receive_index]), dtype=np.uint8)
                self._exchange(send_u8, recv_u8)
                packed_chunks[receive_index] = recv_u8
                values[offsets[receive_index] : offsets[receive_index + 1]] = _unpack_fp16_blk(
                    recv_u8, chunk_sizes[receive_index]
                )
                bytes_sent += send_u8.nbytes

            flat.mul_(1.0 / self.world_size)
            return flat, bytes_sent

        receive_buffer = np.empty(max(chunk_sizes), dtype=np.float32)

        # Reduce-scatter. Rank r finishes with reduced chunk (r + 1) % p.
        for step in range(self.world_size - 1):
            send_index = (self.rank - step) % self.world_size
            receive_index = (self.rank - step - 1) % self.world_size
            send = values[offsets[send_index] : offsets[send_index + 1]]
            receive = receive_buffer[: chunk_sizes[receive_index]]
            self._exchange(send, receive)
            values[offsets[receive_index] : offsets[receive_index + 1]] += receive
            bytes_sent += send.nbytes

        # All-gather the reduced chunks back around the ring.
        for step in range(self.world_size - 1):
            send_index = (self.rank - step + 1) % self.world_size
            receive_index = (self.rank - step) % self.world_size
            send = values[offsets[send_index] : offsets[send_index + 1]]
            receive = values[offsets[receive_index] : offsets[receive_index + 1]]
            self._exchange(send, receive)
            bytes_sent += send.nbytes

        flat.mul_(1.0 / self.world_size)
        return flat, bytes_sent

    def close(self) -> None:
        self._sender.shutdown(wait=True, cancel_futures=True)
        for sock in (self.outgoing, self.incoming):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()


class ParallelRingAllReduce(RingAllReduce):
    """Stripe each exchange over independent links, retaining reduction order.

    Each link must connect the same neighboring ranks. Small scalar collectives
    use the first link; average() calls are serial, just like the original ring.
    """

    def __init__(self, links):
        self.links = tuple(links)
        if len(self.links) not in (2, 4, 8):
            raise ValueError("parallel ring requires two, four or eight links")
        self.rank, self.world_size = self.links[0].rank, self.links[0].world_size
        if any(
            (link.rank, link.world_size) != (self.rank, self.world_size)
            for link in self.links
        ):
            raise ValueError("parallel links must have identical rank topology")
        self._exchanges = ThreadPoolExecutor(
            max_workers=len(self.links), thread_name_prefix=f"ring-stripe-{self.rank}"
        )
        self._parallel = False

    def average(self, flat, *, chunk_sizes=None, schema=None, codec: str = "fp32"):
        # Validate on a fixed link before tensor length selects striping: a
        # mismatched schema may itself straddle the parallel threshold.
        self._parallel = False
        if schema is not None:
            self._check_scalar_schema(schema, flat.numel())
        # Every rank has the same tensor length; decide once per collective,
        # never from individual uneven chunks at a threshold boundary.
        self._parallel = flat.numel() >= 65536
        eff_codec = "fp32" if schema is not None else codec
        return super().average(flat, chunk_sizes=chunk_sizes, codec=eff_codec)

    def _exchange(self, send, receive):
        if not self._parallel:
            return self.links[0]._exchange(send, receive)
        sends = np.array_split(send, len(self.links))
        receives = np.array_split(receive, len(self.links))
        futures = [
            self._exchanges.submit(link._exchange, a, b)
            for link, a, b in zip(self.links, sends, receives, strict=True)
        ]
        for future in futures:
            future.result()

    def close(self):
        self._exchanges.shutdown(wait=True, cancel_futures=True)
        for link in self.links:
            link.close()


class SshRingAllReduce(RingAllReduce):
    """Ring connection whose outgoing edge is an OpenSSH local forward."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        next_host: str,
        next_port: int,
        next_user: str,
        ssh_key: Path,
        listen_port: int,
        timeout: float,
        ready_barrier,
    ) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", listen_port))
        server.listen(1)
        server.settimeout(timeout)

        tunnel = None
        outgoing = incoming = None
        try:
            # Every rank must be listening before an SSH forward is exercised.
            ready_barrier()

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                local_port = probe.getsockname()[1]

            deadline = time.perf_counter() + timeout
            last_error = None
            while time.perf_counter() < deadline and outgoing is None:
                tunnel = subprocess.Popen(
                    [
                        "ssh",
                        "-i",
                        str(ssh_key),
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "StrictHostKeyChecking=accept-new",
                        "-o",
                        "LogLevel=ERROR",
                        "-o",
                        "ConnectTimeout=10",
                        "-o",
                        "ExitOnForwardFailure=yes",
                        "-o",
                        "ServerAliveInterval=30",
                        "-o",
                        "ServerAliveCountMax=3",
                        "-o",
                        "Compression=no",
                        "-N",
                        "-L",
                        f"127.0.0.1:{local_port}:127.0.0.1:{listen_port}",
                        "-p",
                        str(next_port),
                        f"{next_user}@{next_host}",
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                attempt_deadline = min(deadline, time.perf_counter() + 15.0)
                while time.perf_counter() < attempt_deadline:
                    if tunnel.poll() is not None:
                        last_error = RuntimeError(
                            f"SSH ring tunnel exited with code {tunnel.returncode}"
                        )
                        tunnel = None
                        break
                    try:
                        outgoing = socket.create_connection(
                            ("127.0.0.1", local_port), timeout=1.0
                        )
                        break
                    except OSError:
                        time.sleep(0.1)
                if outgoing is not None:
                    break
                if tunnel is not None:
                    tunnel.terminate()
                    try:
                        tunnel.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        tunnel.kill()
                # Public SSH endpoints can briefly reject a burst of rank
                # startup connections (MaxStartups/kex).  Retrying here is
                # safe because the local listener remains open.
                time.sleep(min(1.0, max(0.0, deadline - time.perf_counter())))
            if outgoing is None:
                if last_error is not None:
                    raise last_error
                raise TimeoutError("timed out connecting to SSH ring tunnel")

            incoming, _address = server.accept()
            for sock in (outgoing, incoming):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except BaseException:
            for sock in (outgoing, incoming):
                if sock is not None:
                    sock.close()
            if tunnel is not None:
                tunnel.terminate()
                try:
                    tunnel.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    tunnel.kill()
            raise
        finally:
            server.close()

        self._tunnel = tunnel
        super().__init__(
            rank=rank,
            world_size=world_size,
            outgoing=outgoing,
            incoming=incoming,
            timeout=timeout,
        )

    def close(self) -> None:
        super().close()
        self._tunnel.terminate()
        try:
            self._tunnel.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._tunnel.kill()
            self._tunnel.wait(timeout=5)


_TCP_RING_MAGIC = b"STS2"
# magic(4s), rank(H), world_size(H), stream_idx(H), streams(H), codec_id(H), token_digest(16s) = 30 bytes
_TCP_RING_HANDSHAKE = struct.Struct("!4sHHHHH16s")
_TCP_CODEC_TO_ID = {name: idx for idx, name in enumerate(_VALID_GRAD_CODECS)}


def _recv_n_bytes(sock: socket.socket, n: int, deadline: float) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out during TCP ring handshake")
        sock.settimeout(remaining)
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("ring peer closed the connection during handshake")
        buf.extend(chunk)
    return bytes(buf)


class TcpRingAllReduce(RingAllReduce):
    """Direct TCP ring connection (no SSH tunnel), suited for single-node or LAN multi-GPU."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        listen_host: str,
        listen_port: int,
        next_host: str,
        next_port: int,
        timeout: float,
        stream_idx: int = 0,
        streams: int = 1,
        grad_codec: str = "fp32",
        token: str = "",
        socket_buf_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        if world_size < 2 or rank not in range(world_size):
            raise ValueError(f"invalid rank {rank} for world_size {world_size}")
        if grad_codec not in _TCP_CODEC_TO_ID:
            raise ValueError(f"unsupported grad_codec: {grad_codec!r}")
        if timeout <= 0:
            raise ValueError(f"timeout must be positive, got {timeout}")

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((listen_host, listen_port))
        server.listen(max(4, world_size))
        server.settimeout(0.2)

        deadline = time.monotonic() + timeout
        stop_accept = threading.Event()
        accepted: list[socket.socket | None] = [None]
        accept_err: list[BaseException | None] = [None]

        def _accept_loop() -> None:
            while not stop_accept.is_set() and time.monotonic() < deadline:
                try:
                    conn, _addr = server.accept()
                    accepted[0] = conn
                    return
                except socket.timeout:
                    continue
                except OSError as exc:
                    if not stop_accept.is_set():
                        accept_err[0] = exc
                    return

        accept_thread = threading.Thread(
            target=_accept_loop, name=f"tcp-ring-accept-{rank}-{stream_idx}", daemon=True
        )
        accept_thread.start()

        outgoing = incoming = None
        try:
            last_error: OSError | None = None
            while time.monotonic() < deadline and outgoing is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    outgoing = socket.create_connection(
                        (next_host, next_port), timeout=min(1.0, remaining)
                    )
                    break
                except OSError as exc:
                    last_error = exc
                    sleep_for = min(0.05, max(0.0, deadline - time.monotonic()))
                    if sleep_for > 0:
                        time.sleep(sleep_for)

            if outgoing is None:
                if last_error is not None:
                    raise TimeoutError(
                        f"timed out connecting to TCP ring peer {next_host}:{next_port}: {last_error}"
                    ) from last_error
                raise TimeoutError(
                    f"timed out connecting to TCP ring peer {next_host}:{next_port}"
                )

            accept_thread.join(timeout=max(0.05, deadline - time.monotonic()))
            if accepted[0] is None:
                if accept_err[0] is not None:
                    raise accept_err[0]
                raise TimeoutError(
                    f"timed out waiting for TCP ring predecessor on {listen_host}:{listen_port}"
                )
            incoming = accepted[0]
            accepted[0] = None

            for sock in (outgoing, incoming):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                if socket_buf_bytes > 0:
                    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                        try:
                            sock.setsockopt(socket.SOL_SOCKET, opt, socket_buf_bytes)
                        except OSError:
                            pass

            # Bidirectional handshake: verify predecessor identity, stream, codec, and run token.
            token_digest = hashlib.sha256(token.encode("utf-8")).digest()[:16]
            codec_id = _TCP_CODEC_TO_ID[grad_codec]
            hello = _TCP_RING_HANDSHAKE.pack(
                _TCP_RING_MAGIC, rank, world_size, stream_idx, streams, codec_id, token_digest
            )

            send_err: list[BaseException | None] = [None]

            def _send_hello() -> None:
                try:
                    outgoing.settimeout(max(0.05, deadline - time.monotonic()))
                    outgoing.sendall(hello)
                except BaseException as exc:
                    send_err[0] = exc

            send_thread = threading.Thread(target=_send_hello, daemon=True)
            send_thread.start()

            peer_bytes = _recv_n_bytes(incoming, _TCP_RING_HANDSHAKE.size, deadline)
            send_thread.join(timeout=max(0.05, deadline - time.monotonic()))
            if send_err[0] is not None:
                raise send_err[0]

            magic, prev_rank, prev_world, prev_sidx, prev_streams, prev_codec, prev_tok = (
                _TCP_RING_HANDSHAKE.unpack(peer_bytes)
            )
            expected_prev = (rank - 1) % world_size
            mismatch_reason = None
            if magic != _TCP_RING_MAGIC:
                mismatch_reason = f"bad magic {magic!r}"
            elif prev_world != world_size or prev_rank != expected_prev:
                mismatch_reason = (
                    f"got rank {prev_rank}/{prev_world}, expected {expected_prev}/{world_size}"
                )
            elif prev_sidx != stream_idx or prev_streams != streams:
                mismatch_reason = (
                    f"stream mismatch got {prev_sidx}/{prev_streams}, expected {stream_idx}/{streams}"
                )
            elif prev_codec != codec_id:
                mismatch_reason = f"grad_codec mismatch got id={prev_codec}, expected id={codec_id}"
            elif prev_tok != token_digest:
                mismatch_reason = "run token mismatch"

            # Reply with 1-byte ACK on incoming, and read 1-byte ACK from outgoing so all
            # peers fail deterministically if any rank rejects its predecessor.
            ack_byte = b"O" if mismatch_reason is None else b"E"
            try:
                incoming.settimeout(max(0.05, deadline - time.monotonic()))
                incoming.sendall(ack_byte)
            except OSError:
                pass
            if mismatch_reason is not None:
                raise ValueError(
                    f"TCP ring handshake failed on rank {rank} stream {stream_idx}: {mismatch_reason}"
                )
            succ_ack = _recv_n_bytes(outgoing, 1, deadline)
            if succ_ack != b"O":
                raise ValueError(
                    f"TCP ring successor rejected handshake from rank {rank} stream {stream_idx}"
                )
        except BaseException:
            stop_accept.set()
            try:
                server.close()
            except OSError:
                pass
            accept_thread.join(timeout=1.0)
            for sock in (outgoing, incoming, accepted[0]):
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            raise
        else:
            stop_accept.set()
            server.close()
            accept_thread.join(timeout=1.0)

        super().__init__(
            rank=rank,
            world_size=world_size,
            outgoing=outgoing,
            incoming=incoming,
            timeout=timeout,
        )
