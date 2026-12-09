"""Framework-neutral metadata recorder. Standard library only; no device sync."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import socket
import threading
import time
import uuid


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(name + " must be a nonnegative int")
    return value


def request_row(row):
    rid = row["request_id"]
    if not isinstance(rid, str) or not rid:
        raise ValueError("request_id must be a nonempty string")
    start = integer(row["token_start"], "token_start")
    count = integer(row["scheduled_tokens"], "scheduled_tokens")
    prompt = integer(row["prompt_tokens"], "prompt_tokens")
    if count == 0:
        raise ValueError("omit zero-token requests")
    prefill = min(count, max(0, prompt - start))
    # Whitelist fields: never copy prompt text, token IDs, bodies or outputs.
    return {"request_id": rid, "prompt_tokens": prompt, "token_start": start,
            "token_end": start + count, "scheduled_tokens": count,
            "prefill_tokens": prefill, "admission": str(row.get("admission", "unknown")),
            "stage": "mixed" if 0 < prefill < count else "prefill" if prefill else "decode"}


class Trace:
    def __init__(self, directory=None, *, run_id="", dp_rank=0, representative=True,
                 component="worker", host_id=None):
        self.enabled = bool(directory) and bool(representative)
        self.stream = None
        self.lock = threading.Lock()
        self.step = 0
        self.local = threading.local()
        self.base = {"schema": "batch-trace-light/1", "run_id": run_id,
            "host_id": host_id or socket.gethostname(), "dp_rank": integer(dp_rank, "dp_rank"),
            "pid": os.getpid(), "session": uuid.uuid4().hex, "component": component}
        if self.enabled:
            if not isinstance(run_id, str) or not run_id:
                raise ValueError("enabled tracing requires an explicit run_id shared by ranks")
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / ("trace.dp%d.pid%d.%s.jsonl" % (dp_rank, os.getpid(), self.base["session"]))
            self.stream = self.path.open("x", encoding="utf-8", buffering=1)

    def emit(self, event, *, phase, **fields):
        if not self.enabled:
            return
        if not isinstance(phase, str) or not phase:
            raise ValueError("explicit phase required")
        record = {**self.base, "event": event, "phase": phase,
                  "time_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(), **fields}
        with self.lock:
            self.stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    @contextmanager
    def batch(self, requests, *, phase, round_id=None):
        if not self.enabled:
            yield None
            return
        rows = [request_row(r) for r in requests]
        if len({r["request_id"] for r in rows}) != len(rows):
            raise ValueError("duplicate request in batch")
        if not rows:
            yield None
            return
        if getattr(self.local, "active", None) is not None:
            raise ValueError("nested batch tracing would duplicate the execution boundary")
        with self.lock:
            self.step += 1
            batch_id = self.step
        fields = {"chunk_id": batch_id, "requests": rows, "sync_id": round_id,
                  "start_time_ns": time.time_ns(), "num_requests": len(rows),
                  "total_scheduled_tokens": sum(r["scheduled_tokens"] for r in rows)}
        self.emit("chunk_start", phase=phase, **fields)
        self.local.active = (phase, fields)
        begin, status, error = time.perf_counter_ns(), "ok", None
        try:
            yield batch_id
        except BaseException as exc:
            status, error = "error", type(exc).__name__
            raise
        finally:
            self.local.active = None
            self.emit("chunk_end", phase=phase, **fields, end_time_ns=time.time_ns(),
                      duration_ms=(time.perf_counter_ns() - begin) / 1e6,
                      status=status, error_type=error)

    def sync(self, round_id, counts, *, phase):
        """Call after an EXISTING wave/shape sync, on active AND idle DP peers."""
        if not self.enabled:
            return
        if round_id is None:
            raise ValueError("existing DP round_id required for sync")
        active = getattr(self.local, "active", None)
        if active and active[0] == phase:
            if active[1]["sync_id"] not in (None, round_id):
                raise ValueError("multiple distinct DP waves within one batch boundary")
            active[1]["sync_id"] = round_id
        self.emit("dp_sync", phase=phase, sync_id=round_id,
                  counts=[integer(c, "count") for c in counts])

    def device(self, batch_id, duration_ms, *, phase, scope):
        """Supply elapsed time when device events finish; never synchronize here."""
        if not self.enabled:
            return
        if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)) or not math.isfinite(duration_ms) or duration_ms < 0:
            raise ValueError("invalid device duration")
        if not isinstance(scope, str) or not scope:
            raise ValueError("name the measured stream/forward boundary")
        self.emit("forward_device", phase=phase, chunk_id=batch_id,
                  device_duration_ms=duration_ms, timing_scope=scope)

    def lifecycle(self, event, request_id, *, phase):
        """Use separate component recorders for proxy/prefill/decode/scheduler."""
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("invalid request_id")
        self.emit(event, phase=phase, request_id=request_id)

    def close(self):
        with self.lock:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
        self.enabled = False
