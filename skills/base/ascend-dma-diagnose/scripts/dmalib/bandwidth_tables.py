"""Rank-column bandwidth and separate device identity tables.

This is a presentation layer over already validated results. It never starts a
probe, reads another host, recomputes a group rate from card medians, or upgrades
synthetic examples to hardware measurements. Timed bytes exclude warmup/setup.
"""
import csv
from hashlib import sha256
from html import escape
import ipaddress
import json
import math
from pathlib import Path, PurePosixPath


FIXED_FIELDS = ["machine_ip", "hostname", "mode", "direction", "total_GBs"]
TAIL_FIELDS = ["memory", "buffer_MiB", "iters", "warmup", "repeats", "selected_cards",
               "CPU_performance", "CPU_performance_evidence", "source_cases"]
DEVICE_FIELDS = ["host_id", "machine_ip", "hostname", "rank", "physical_id", "chip_id", "bdf",
                 "mapping_verified", "mapping_source", "cpu_socket", "numa_node", "root_bus", "root_port_bdf",
                 "parent_bdf", "ancestry_bdfs", "io_unit", "io_unit_candidates", "io_mapping_confidence",
                 "io_mapping_source", "evidence_refs"]
DETAIL_FIELDS = ["row_id", "host_id", "rank", "case_id", "status", "validated", "measurement_kind",
                 "direction", "GBs", "bytes_per_repeat", "requested_bytes", "measured_bytes", "bytes_source",
                 "raw_path", "receipt_path", "protocol", "versions", "CPU_performance", "CPU_performance_evidence", "error"]
NOTES = [
    "每行是一台主机的一组测试条件；solo 合并的是先后执行的单卡结果，组总 GB/s 留空。",
    "concurrent 的 group_total_GBs 来自该 case 的共同时间窗，不是每卡中位数相加；不同主机不合成全局带宽。",
    "H2D+D2H 的字节数和速率为两个方向合计；不能把合计值平均分给两方向。",
    "bytes_per_rank_per_repeat / total_bytes_per_repeat 是按 case 请求的一次计时 repeat 字节量；total_requested_bytes / total_measured_bytes 是所有计时 repeats 的请求量 / 已验证搬运量，不含预热、分配和内容校验。",
    "字节量由已验证 case 参数或对应原始 sample 推导；缺失、失败、未测和不支持留空，不填零。合成结果始终保留 synthetic_fixture 标记。",
    "机器 IP 只显示记录中的明确值，不通过主机名或 SSH alias 猜测。CPU_performance=verified 仅代表 receipt 记录的所有 Linux scaling governor 为 performance，不证明 BIOS 高性能配置。BDF、CPU/NUMA 和 I/O 归属见独立 device-map 表。",
]


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, allow_nan=False)


def _finite(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _positive_int(value):
    return value if type(value) is int and value > 0 else None


def _rank_key(value):
    try:
        return (0, int(value))
    except (ValueError, TypeError):
        return (1, str(value))


def _ip(value):
    try:
        return str(ipaddress.ip_address(value)) if isinstance(value, str) else None
    except ValueError:
        return None


def _identity(topology, host_id=None, machine_ip=None):
    host = topology.get("host")
    ident = str(host_id if host_id is not None else host if host is not None else "unknown-host")
    address = next((v for v in (machine_ip, topology.get("machine_ip"), topology.get("ip"),
                               topology.get("host_ip"), _ip(host), _ip(ident)) if _ip(v)), None)
    hostname = topology.get("hostname") or (host if isinstance(host, str) and not _ip(host) else None)
    return dict(host_id=ident, machine_ip=address, hostname=hostname)


def _visibility(result):
    summary = result.get("summary") or {}
    synthetic = result.get("measurement_kind") == "synthetic_fixture" or summary.get("measurement_kind") == "synthetic_fixture"
    demo = synthetic and result.get("status") == "synthetic" and summary.get("arithmetic_verified") is True and summary.get("verified") is False
    valid = (not synthetic and result.get("status") == "complete" and summary.get("verified") is True
             and result.get("validated", True) is not False)
    status = "synthetic" if synthetic else result.get("status", "unknown")
    if status == "complete" and not valid:
        status = "unvalidated"
    return valid, demo, status, "synthetic_fixture" if synthetic else result.get("measurement_kind", summary.get("measurement_kind", "hardware"))


def _records(out, raw_path):
    if out is None or not isinstance(raw_path, str):
        return None
    pure = PurePosixPath(raw_path)
    if pure.is_absolute() or ".." in pure.parts or "\\" in raw_path or (pure.parts and ":" in pure.parts[0]):
        return None
    try:
        root = Path(out).resolve(); path = (root / raw_path).resolve()
        path.relative_to(root)
        if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
            return None
        records = []
        with path.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    return None
                records.append(value)
        return records
    except (OSError, ValueError):
        return None


def _cpu_policy(out, receipt_path):
    """Use recorded policy observations, never the requested --performance flag."""
    if out is None or not isinstance(receipt_path, str):
        return None, None, None
    pure = PurePosixPath(receipt_path)
    if pure.is_absolute() or ".." in pure.parts or "\\" in receipt_path:
        return None, None, None
    try:
        root = Path(out).resolve(); path = (root / receipt_path).resolve()
        path.relative_to(root)
        # PMU intervals can make a valid receipt much larger than its policy metadata.
        if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
            return None, None, None
        receipt = json.loads(path.read_text(encoding="utf-8"))
        policy = receipt.get("cpu_policy") or {}
        policies = policy.get("policies")
        if not isinstance(policies, dict) or not policies:
            return None, receipt_path, None
        verified = policy.get("performance_verified") is True and set(policies.values()) == {"performance"}
        return "verified" if verified else "not_verified", receipt_path, policies
    except (OSError, ValueError, TypeError, AttributeError):
        return None, None, None


def _direction(case):
    directions = {str(value) for value in (case.get("directions") or {}).values()}
    if len(directions) != 1:
        return ";".join("card" + str(rank) + ":" + ("H2D+D2H" if direction == "HD" else str(direction))
                        for rank, direction in sorted((case.get("directions") or {}).items(), key=lambda item: _rank_key(item[0]))) if directions else "unknown"
    value = next(iter(directions))
    return "H2D+D2H" if value == "HD" else value


def _control_key(case, result, records, performance, policies=None):
    # All case parameters participate except identity/selection and transient
    # release metadata. Unknown case options therefore cannot silently merge.
    parameters = {k: v for k, v in case.items() if k not in ("id", "cards", "directions", "control", "start_at_epoch_s")}
    workers = [record for record in (records or []) if record.get("type") == "worker_meta"]
    protocols = sorted({_json(record.get("protocol")) for record in workers})
    versions = sorted({_json(record.get("versions")) for record in workers})
    software = result.get("software_context") or {}
    context = {key: software.get(key) for key in ("status", "fingerprint", "versions")}
    return _json(dict(parameters=parameters, direction=_direction(case), software=context,
                      protocols=protocols, versions=versions, CPU_performance=performance, cpu_policies=policies))


def _bytes(case, rank, direction, records, visible):
    mib, iters, repeats = (_positive_int(case.get(k)) for k in ("mib", "iters", "repeats"))
    per = mib * (1 << 20) * iters * (2 if direction == "HD" else 1) if mib and iters and direction in ("H2D", "D2H", "HD") else None
    requested = per * repeats if per is not None and repeats else None
    if not visible:
        return per, requested, None, "unavailable_unvalidated"
    samples = [r for r in (records or []) if r.get("type") == "sample" and str(r.get("rank")) == str(rank)]
    if records is not None:
        complete = (repeats is not None and len(samples) == repeats
                    and {s.get("repeat") for s in samples} == set(range(repeats))
                    and all(_positive_int(s.get("bytes")) for s in samples))
        if not complete or (per is not None and any(s["bytes"] != per for s in samples)):
            return per, requested, None, "unavailable_raw_coverage_or_case_mismatch"
        actual = sum(s["bytes"] for s in samples)
        per = samples[0]["bytes"] if len({s["bytes"] for s in samples}) == 1 else None
        return per, requested, actual, "derived_from_validated_samples"
    # Rendering may receive a validated summary without portable raw files.
    # This is explicitly a derivation from the validated case, not a fresh count.
    return per, requested, requested, "derived_from_validated_case" if requested is not None else "unavailable_missing_profile"


def _complete_sum(values):
    return sum(values) if values and all(value is not None for value in values) else None


def _same(values):
    return values[0] if values and all(value == values[0] for value in values) else None


def _device_rows(topology, identity):
    devices = topology.get("devices") or {}; rows = []
    for item in sorted(topology.get("npu_devices", []), key=lambda row: _rank_key(row.get("logical_id"))):
        bdf = item.get("bdf"); device = devices.get(bdf, {}); chain = []; current = bdf; seen = set()
        while current in devices and current not in seen:
            seen.add(current); chain.append(current); current = devices[current].get("parent_bdf")
        chain.reverse()
        mappings = [m for m in topology.get("io_mapping", []) if m.get("bdf") == bdf or
                    (not m.get("bdf") and m.get("root_bus") is not None and m.get("root_bus") == device.get("root_bus"))]
        unit_names = [f"{m.get('unit_kind', 'I/O')} {m['unit_id']}" for m in mappings if m.get("unit_id") is not None]
        candidates = [{k: m.get(k) for k in ("unit_kind", "unit_id", "unit_candidates", "socket", "confidence", "source")}
                      for m in mappings]
        refs = list(item.get("evidence_refs") or []) + list(device.get("evidence_refs") or [])
        for m in mappings:
            refs.extend(m.get("evidence_refs") or [])
        root_port = device.get("root_port_bdf") or next((v for v in chain if devices[v].get("role") == "root_port"), None)
        rows.append(dict(identity, rank=item.get("logical_id"), physical_id=item.get("physical_id"), chip_id=item.get("chip_id"),
                         bdf=bdf, mapping_verified=item.get("mapping_verified"), mapping_source=item.get("mapping_source"),
                         cpu_socket=device.get("cpu_socket"), numa_node=device.get("numa_node"), root_bus=device.get("root_bus"),
                         root_port_bdf=root_port, parent_bdf=device.get("parent_bdf"), ancestry_bdfs=" > ".join(chain),
                         io_unit="; ".join(dict.fromkeys(unit_names)) or None,
                         io_unit_candidates=_json(candidates) if candidates else None,
                         io_mapping_confidence="; ".join(dict.fromkeys(str(m.get("confidence", "unknown")) for m in mappings)) or None,
                         io_mapping_source="; ".join(dict.fromkeys(str(m.get("source", "unknown")) for m in mappings)) or None,
                         evidence_refs="; ".join(dict.fromkeys(map(str, refs)))))
    return rows


def build_tables(topology, results, *, out=None, host_id=None, machine_ip=None):
    """Return wide rows and identity rows; ``out`` only reads this run's raw files.

    Public fields are scalar CSV cells. ``_rank_details`` and ``_control_signature``
    retain the source cases and per-rank protocol/byte/status facts for HTML.
    """
    identity = _identity(topology, host_id, machine_ip); buckets = {}; rows = []
    all_ranks = {entry["logical_id"] for entry in topology.get("npu_devices", []) if entry.get("logical_id") is not None}
    for result in results:
        case = result.get("case") or {}; summary = result.get("summary") or {}
        cards = case.get("cards", summary.get("cards", [])); all_ranks.update(cards)
        records = _records(out, result.get("raw_path"))
        valid, demo, status, kind = _visibility(result)
        performance, performance_evidence, policies = _cpu_policy(out, result.get("receipt_path"))
        signature = _control_key(case, result, records, performance, policies)
        # A repeated run of the same rank remains a separate row, not an
        # overwrite or an extra, undocumented aggregation of medians.
        grouped = buckets.setdefault(signature, []) if case.get("mode") == "solo" and len(cards) == 1 else []
        target = next((row for row in grouped if not any(str(rank) in row["_rank_details"] for rank in cards)), None)
        if target is None:
            target = dict(identity, memory=case.get("memory"), direction=_direction(case), mode=case.get("mode"),
                          backend=case.get("backend"), buffer_MiB=case.get("mib"), iters=case.get("iters"),
                          warmup=case.get("warmup"), repeats=case.get("repeats"), cpu_node=case.get("cpu_node"),
                          memory_node=case.get("memory_node"), _rank_details={}, _case_totals=[], _source_cases=[],
                          _control_signature=signature)
            rows.append(target); grouped.append(target)
        rates = summary.get("card_GBs") or {}
        if isinstance(rates, list):
            rates = dict(zip(map(str, summary.get("card_ids", cards)), rates))
        for rank in cards:
            direction = (case.get("directions") or {}).get(str(rank))
            per, requested, measured, source = _bytes(case, rank, direction, records, valid)
            if demo:
                source = "requested_from_synthetic_case"
            workers = [r for r in (records or []) if r.get("type") == "worker_meta" and str(r.get("rank")) == str(rank)]
            worker = workers[0] if workers else {}
            detail = dict(host_id=identity["host_id"], rank=rank, case_id=case.get("id"), status=status, validated=valid,
                          measurement_kind=kind, direction="H2D+D2H" if direction == "HD" else direction,
                          GBs=_finite(rates.get(str(rank))) if valid or demo else None, bytes_per_repeat=per,
                          requested_bytes=requested, measured_bytes=measured, bytes_source=source,
                          raw_path=result.get("raw_path"), receipt_path=result.get("receipt_path"),
                          protocol=worker.get("protocol"), versions=worker.get("versions"), error=result.get("error"))
            target["_rank_details"][str(rank)] = detail
            detail.update(CPU_performance=performance, CPU_performance_evidence=performance_evidence)
            target[f"card{rank}_GBs"] = detail["GBs"]
        target["_source_cases"].append(str(case.get("id", "unknown")))
        target["_case_totals"].append(_finite(summary.get("total_GBs")) if valid or demo else None)
    for index, row in enumerate(rows):
        details = list(row["_rank_details"].values()); states = [d["status"] for d in details]
        row.update(cards=";".join(sorted(row["_rank_details"], key=_rank_key)),
                   selected_cards=";".join(sorted(row["_rank_details"], key=_rank_key)),
                   status=_same(states) or "partial", validated=bool(details) and all(d["validated"] for d in details),
                   measurement_kind=_same([d["measurement_kind"] for d in details]) or "mixed",
                   bytes_per_rank_per_repeat=_same([d["bytes_per_repeat"] for d in details]),
                   total_bytes_per_repeat=_complete_sum([d["bytes_per_repeat"] for d in details]),
                   total_requested_bytes=_complete_sum([d["requested_bytes"] for d in details]),
                   total_measured_bytes=_complete_sum([d["measured_bytes"] for d in details]),
                   group_total_GBs=row["_case_totals"][0] if row["mode"] == "concurrent" and len(row["_case_totals"]) == 1 else None,
                   total_GBs=row["_case_totals"][0] if row["mode"] == "concurrent" and len(row["_case_totals"]) == 1 else None,
                   CPU_performance=_same([d["CPU_performance"] for d in details]),
                   CPU_performance_evidence=";".join(dict.fromkeys(d["CPU_performance_evidence"] for d in details if d["CPU_performance_evidence"])),
                   source_cases=";".join(row["_source_cases"]),
                   row_id="bw-"+sha256((identity["host_id"]+row["_control_signature"]+str(index)).encode()).hexdigest()[:16])
        for detail in details:
            detail["row_id"] = row["row_id"]
    ranks = sorted(all_ranks, key=_rank_key)
    return dict(fields=FIXED_FIELDS+[f"card{rank}_GBs" for rank in ranks]+TAIL_FIELDS, rows=rows, ranks=ranks,
                device_fields=DEVICE_FIELDS, device_rows=_device_rows(topology, identity), notes=list(NOTES),
                detail_fields=DETAIL_FIELDS, detail_rows=[d for row in rows for d in row["_rank_details"].values()])


def build_fleet_tables(runs):
    """Combine per-host tables without reducing independent clocks or rates.

    Each entry has topology/results and optional out/host_id/machine_ip/path_prefix.
    ``path_prefix`` relocates detail links for a fleet report, not raw file reads.
    """
    parts = []
    for run_index, run in enumerate(runs):
        part = build_tables(run.get("topology") or {}, run.get("results") or [], out=run.get("out"),
                            host_id=run.get("host_id"), machine_ip=run.get("machine_ip"))
        prefix = run.get("path_prefix")
        if prefix:
            for detail in part["detail_rows"]:
                for key in ("raw_path", "receipt_path", "CPU_performance_evidence"):
                    if detail.get(key):
                        detail[key] = str(PurePosixPath(prefix) / detail[key])
            for row in part["rows"]:
                row["CPU_performance_evidence"]=";".join(dict.fromkeys(
                    d["CPU_performance_evidence"] for d in row["_rank_details"].values() if d["CPU_performance_evidence"]))
        # A fleet can retain multiple independent runs of the same machine.
        # They remain separate rows and must also have separate HTML anchors.
        for row in part["rows"]:
            row["row_id"] = "bw-"+sha256((str(run_index)+"|"+row["row_id"]).encode()).hexdigest()[:16]
            for detail in row["_rank_details"].values():
                detail["row_id"] = row["row_id"]
        parts.append(part)
    ranks = sorted({rank for part in parts for rank in part["ranks"]}, key=_rank_key)
    return dict(fields=FIXED_FIELDS+[f"card{rank}_GBs" for rank in ranks]+TAIL_FIELDS,
                rows=[row for part in parts for row in part["rows"]], ranks=ranks,
                device_fields=DEVICE_FIELDS, device_rows=[row for part in parts for row in part["device_rows"]],
                detail_fields=DETAIL_FIELDS, detail_rows=[row for part in parts for row in part["detail_rows"]], notes=list(NOTES))


def _csv_cell(value):
    if isinstance(value, (dict, list)):
        value = _json(value)
    return "'"+value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value


def _md_cell(value):
    if value is None:
        return "—"
    if isinstance(value, (dict, list)):
        value = _json(value)
    return escape(str(value), quote=False).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def write_tables(out, tables):
    """Write independent summary, mapping and detail tables; raw data untouched."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); paths = {}
    for stem, fields, rows, title in (
            ("dma_bandwidth", tables["fields"], tables["rows"], "每机每条件带宽总表"),
            ("device-map", tables["device_fields"], tables["device_rows"], "设备与 CPU I/O 映射"),
            ("bandwidth-details", tables["detail_fields"], tables["detail_rows"], "逐卡状态、字节与原始证据")):
        csv_path = out/(stem+".csv")
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows({key:_csv_cell(row.get(key)) for key in fields} for row in rows)
        md_path = out/(stem+".md")
        lines = ["# "+title, "", "GB/s 使用十进制；— / 空单元格表示未知或未测，不是 0。", ""]
        if stem == "dma_bandwidth":
            lines.extend("- "+note for note in tables["notes"]); lines.append("")
        lines.extend(["| "+" | ".join(fields)+" |", "| "+" | ".join("---" for _ in fields)+" |"])
        lines.extend("| "+" | ".join(_md_cell(row.get(key)) for key in fields)+" |" for row in rows)
        md_path.write_text("\n".join(lines)+"\n", encoding="utf-8")
        paths[stem.replace("-", "_")+"_csv"] = csv_path
        paths[stem.replace("-", "_")+"_md"] = md_path
    metadata = out / "bandwidth-table-metadata.json"
    metadata.write_text(_json(dict(schema_version="1.0", notes=tables["notes"], fields=tables["fields"],
                                   rows=tables["rows"], device_rows=tables["device_rows"]))+"\n", encoding="utf-8")
    paths["bandwidth_table_metadata"] = metadata
    return paths
