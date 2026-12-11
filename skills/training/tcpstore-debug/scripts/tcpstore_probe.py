#!/usr/bin/env python3
"""Verify TCPStore liveness with a cross-rank ping-pong round trip."""

import argparse
import os
import re
import uuid
from datetime import timedelta
from typing import Any, Optional


def _log(rank: int, tag: str, event: str, detail: str = "") -> None:
    suffix = f" {detail}" if detail else ""
    print(f"TCPSTORE_PROBE_{event} rank={rank} tag={tag}{suffix}", flush=True)


def _default_peer(world_size: int, local_world_size: int) -> int:
    if world_size < 2:
        raise ValueError("TCPStore ping-pong requires WORLD_SIZE >= 2")
    if local_world_size < 1:
        raise ValueError("LOCAL_WORLD_SIZE must be >= 1")
    return local_world_size if world_size > local_world_size else 1


def tcpstore_ping_pong(
    tag: str,
    store: Optional[Any] = None,
    peer_rank: Optional[int] = None,
    sync: bool = True,
    dist_module: Optional[Any] = None,
) -> None:
    """Run one token-checked ping-pong between rank 0 and a peer rank.

    Call after the default process group has been initialized. Pass the
    framework's Store explicitly when possible; otherwise this function uses
    PyTorch's private _get_default_store() compatibility fallback.

    Every invocation within a job must use a unique tag. The optional barriers
    align ranks but can leave peers waiting until the process-group timeout
    when one participant fails. Enable them only in interruptible debug jobs.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", tag):
        raise ValueError("tag must contain only letters, digits, '_', '.', or '-'")

    if dist_module is None:
        import torch.distributed as dist_module

    if not dist_module.is_initialized():
        raise RuntimeError("Initialize the default process group before probing")

    rank = dist_module.get_rank()
    world_size = dist_module.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    peer = (
        _default_peer(world_size, local_world_size)
        if peer_rank is None
        else peer_rank
    )
    if peer <= 0 or peer >= world_size:
        raise ValueError(f"peer_rank must be in [1, {world_size - 1}]")

    if store is None:
        from torch.distributed.distributed_c10d import _get_default_store

        store = _get_default_store()

    prefix = f"__tcpstore_probe__/{tag}"
    request_key = f"{prefix}/request"
    ack_key = f"{prefix}/ack"

    try:
        if sync:
            dist_module.barrier()

        if rank == 0:
            token = uuid.uuid4().hex
            _log(rank, tag, "SET_BEGIN", f"peer={peer}")
            store.set(request_key, token.encode("utf-8"))
            value = store.get(ack_key)
            if value.decode("utf-8") != token:
                raise RuntimeError(
                    "Received a stale or mismatched ack; use a unique tag per probe"
                )
            _log(rank, tag, "ACK_END", f"peer={peer}")
        elif rank == peer:
            value = store.get(request_key)
            _log(rank, tag, "GET_END", "peer=0")
            store.set(ack_key, value)

        if sync:
            dist_module.barrier()
    except Exception as exc:
        _log(
            rank,
            tag,
            "FAILED",
            f"peer={peer} error_type={type(exc).__name__} error={exc}",
        )
        raise

    if rank == 0:
        _log(rank, tag, "OK", f"peer={peer}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a TCPStore ping-pong probe in a torchrun process group."
    )
    parser.add_argument("--tag", default="before_train", help="Unique probe tag")
    parser.add_argument("--peer-rank", type=int, default=None)
    parser.add_argument("--backend", default="gloo", help="Process-group backend")
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Disable barriers around the ping-pong exchange",
    )
    args = parser.parse_args()

    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be > 0")

    import torch.distributed as dist

    created_process_group = False
    try:
        if not dist.is_initialized():
            dist.init_process_group(
                backend=args.backend,
                init_method="env://",
                timeout=timedelta(seconds=args.timeout_seconds),
            )
            created_process_group = True
        tcpstore_ping_pong(
            tag=args.tag,
            peer_rank=args.peer_rank,
            sync=not args.no_sync,
            dist_module=dist,
        )
    finally:
        if created_process_group and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
