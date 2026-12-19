#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reuse independent expected outputs and emit elapsed times as cases finish."""

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from precision_compare import check_precision


_CACHE_SCHEMA = "pypto-golden/1"


def file_sha256(path):
    """Identify the actual files used by the fixture or reference."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, (tuple, list)):
        return tuple(_to_cpu(item) for item in value)
    if value is None:
        return None
    raise TypeError(f"Expected tensor, tuple/list of tensors, or None, got {type(value).__name__}")


def _input_identity(value):
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.is_quantized or value.is_nested:
            raise TypeError("Golden cache requires dense, strided, non-quantized input tensors")
        flat = value.detach().cpu().resolve_conj().resolve_neg().contiguous().reshape(-1)
        raw = flat.view(torch.uint8).numpy()
        return ["tensor", str(value.dtype), list(value.shape), list(value.stride()), hashlib.sha256(raw).hexdigest()]
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Golden cache requires string input keys")
        return ["dict", {key: _input_identity(item) for key, item in value.items()}]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_input_identity(item) for item in value]]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return ["scalar", value]
    raise TypeError(f"Unsupported Golden cache input {type(value).__name__}")


def _cache_key(case, inputs, reference_identity):
    contract = [_CACHE_SCHEMA, case, reference_identity, _input_identity(inputs)]
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _save_cache(path, key, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    file, temporary = tempfile.mkstemp(prefix=".golden-", suffix=".tmp", dir=path.parent)
    os.close(file)
    try:
        torch.save({"schema": _CACHE_SCHEMA, "key": key, "expected": value}, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _get_golden(case, inputs, reference, identity, cache_dir, timings):
    path = None
    if cache_dir is not None:
        start = time.perf_counter()
        key = _cache_key(case, inputs, identity)
        timings.update(golden_key=key, cache_key_s=time.perf_counter() - start)
        path = Path(cache_dir) / f"{key}.pt"
        start = time.perf_counter()
        try:
            cached = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except FileNotFoundError:
            timings["cache"] = "miss"
        else:
            if cached["schema"] != _CACHE_SCHEMA or cached["key"] != key:
                raise ValueError(f"Golden cache metadata mismatch in {path}")
            timings.update(cache="hit", cache_read_s=time.perf_counter() - start)
            return cached["expected"]
        timings["cache_read_s"] = time.perf_counter() - start

    start = time.perf_counter()
    expected = _to_cpu(reference(inputs))
    timings["reference_s"] = time.perf_counter() - start
    if path is not None:
        start = time.perf_counter()
        _save_cache(path, key, expected)
        timings["cache_write_s"] = time.perf_counter() - start
    return expected


def _emit(record):
    print("PYPTO_PRECISION " + json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def run_precision_case(
    case, make_inputs, candidate, reference, *, reference_identity, cache_dir=None,
    near_zero=None, synchronize=None, metadata=None,
):
    """Call and compare an actual public candidate using a versioned independent Golden.

    ``make_inputs()`` returns the fixture, and ``candidate(inputs)`` and
    ``reference(inputs)`` return tensors. The caller checks the public ABI
    and provides a barrier if inputs or the candidate use asynchronous work.
    The reference must finish its work before it returns. Pass no cache path
    during an independent audit of the reference. Returns (passed, receipt).
    """
    if not reference_identity:
        raise ValueError("reference_identity must identify the fixture, implementation and runtime")
    context = {"case": case, "reference": reference_identity, "metadata": metadata or {}}
    _emit({"event": "case_start", **context})
    total_start = time.perf_counter()
    times = {
        "cache": "disabled", "cache_key_s": 0.0, "cache_read_s": 0.0,
        "cache_write_s": 0.0, "reference_s": 0.0,
    }
    status = "error"
    try:
        start = time.perf_counter()
        inputs = make_inputs()
        if synchronize is not None:
            synchronize()
        times["input_s"] = time.perf_counter() - start

        # Compute expected values from the original fixture before calling the candidate.
        expected = _get_golden(case, inputs, reference, reference_identity, cache_dir, times)
        start = time.perf_counter()
        actual = candidate(inputs)
        if synchronize is not None:
            synchronize()
        times["candidate_s"] = time.perf_counter() - start

        start = time.perf_counter()
        passed, summary = check_precision(actual, expected, near_zero=near_zero)
        times["compare_s"] = time.perf_counter() - start
        status = "pass" if passed else "fail"
        times["precision"] = summary
    except Exception as error:
        times["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt = {"event": "case_result", **context, **times, "status": status,
                   "wall_s": time.perf_counter() - total_start}
        _emit(receipt)
    return passed, receipt
