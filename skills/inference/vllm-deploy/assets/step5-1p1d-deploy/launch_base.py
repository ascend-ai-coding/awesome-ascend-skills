"""Render portable launch commands. No NPU or vLLM import during dry-run."""

import json
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parent


def connector(c, role, cache_mode):
    if role == "d":
        p2p = dict(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_consumer",
            kv_port=c["d"]["kv_port"],
            kv_load_failure_policy="fail",
        )
        # D 也可接 AscendStore（consumer），与 P 共享同一 pool。
        # MultiConnector combines the Mooncake and Store consumers.
        # Store consumer 需 consumer_is_to_put + prefill_pp_size/prefill_pp_layer_partition。
        if not (cache_mode == "store" and c.get("d_use_store")):
            return p2p
        parts = [x for x in (c["p"].get("pp_partition") or "").split(",") if x]
        # P 用 DP2/TP4/PP1 时，store consumer 的 prefill
        # PP 拓扑必须是 1（不按层切分）。
        _p_pp = int(c["p"].get("pp", len(parts)))
        _dstore_extra = dict(
            backend="mooncake",
            lookup_rpc_port="0",
            consumer_is_to_put=bool(c.get("d_consumer_is_to_put", True)),
            prefill_pp_size=(len(parts) if _p_pp > 1 else 1),
            mooncake_config=dict(
                metadata_server="P2PHANDSHAKE",
                protocol="ascend",
                device_name="",
                master_server_address=c["store_master_address"],
                global_segment_size=c.get("d_store_segment_size", "64GB"),
            ),
        )
        if _p_pp > 1:
            _dstore_extra["prefill_pp_layer_partition"] = str(c["p"]["pp_partition"])
        dstore = dict(
            kv_connector="AscendStoreConnector",
            kv_role="kv_consumer",
            kv_load_failure_policy="fail",
            kv_connector_extra_config=_dstore_extra,
        )
        return dict(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_load_failure_policy="fail",
            kv_connector_extra_config=dict(connectors=[p2p, dstore]),
        )
    store = dict(
        kv_connector="AscendStoreConnector",
        kv_role="kv_producer",
        engine_id=c["store_engine_id"],
        kv_load_failure_policy="fail",
        kv_connector_extra_config=dict(
            backend="mooncake",
            lookup_rpc_port="0",
            use_layerwise=False,
            # P load_async switch.
            load_async=bool(c.get("p_load_async", False)),
            lookup_async=False,
            mooncake_config=dict(
                metadata_server="P2PHANDSHAKE",
                protocol="ascend",
                device_name="",
                master_server_address=c["store_master_address"],
                global_segment_size=c["store_segment_size"],
                enable_ssd_offloading=False,
            ),
        ),
    )
    children = []
    if c["mode"] == "pd":
        children.append(
            dict(
                kv_connector="MooncakeConnectorV2",
                kv_role="kv_producer",
                kv_port=c["p"]["kv_port"],
                kv_load_failure_policy="fail",
            )
        )
    if cache_mode == "store":
        children.append(store)
    if not children:
        return None
    if len(children) == 1:
        return children[0]
    return dict(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        kv_load_failure_policy="fail",
        kv_connector_extra_config=dict(connectors=children),
    )


def validate(c):
    assert c["mode"] in ["pure_p", "pd"]
    assert c["model_kind"] in ["w4a8", "w8a8_mxfp8"]
    assert c["p"]["cache_mode"] in ["off", "hbm", "store"]
    p, d = c["p"], c["d"]
    counts = {}
    for name, group, dimensions in (("P", p, ("tp", "pp")), ("D", d, ("tp", "dp_local"))):
        devices = group.get("visible_devices", list(range(8)))
        if (
            not isinstance(devices, list)
            or not devices
            or any(type(device) is not int or device < 0 for device in devices)
            or len(set(devices)) != len(devices)
        ):
            raise ValueError(f"{name} visible_devices must list distinct non-negative NPU IDs")
        if any(type(group[dimension]) is not int or group[dimension] < 1 for dimension in dimensions):
            raise ValueError(f"{name} requires positive integer " + " and ".join(dimensions))
        counts[name] = len(devices)
    if p["tp"] * p["pp"] * p.get("dp", 1) != len(p["ips"]) * counts["P"]:
        raise ValueError("P TP × PP × DP must match the configured NPU count")
    if d["tp"] * d["dp_local"] != counts["D"]:
        raise ValueError("D TP × local DP must match the configured NPU count")
    if p["pp"] > 1:
        parts = [int(x) for x in (p.get("pp_partition") or "").split(",") if x]
        if len(parts) != p["pp"] or any(count < 1 for count in parts) or sum(parts) != 92:
            raise ValueError("P pp_partition must cover all 92 Step5 layers across the configured PP stages")
    assert d["dp"] == len(d["ips"]) * d["dp_local"]
    for group in [p, d]:
        assert 0 < group["gpu_memory_utilization"] < 1
        assert group["mtp"] in ["none", "real", "synthetic"]
        assert not group["rpc_ips"] or len(group["rpc_ips"]) == len(group["ips"])


def server(c, role, node, cache_mode):
    validate(c)
    g = c[role]
    assert 0 <= node < len(g["ips"]), "node index outside IP array"
    if role == "d":
        assert c["mode"] == "pd", "D requires mode=pd"
    devices = ",".join(str(device) for device in g.get("visible_devices", range(8)))
    e = dict(
        VLLM_HOST_IP=g["ips"][node],
        HCCL_IF_IP=g["ips"][node],
        MOONCAKE_LOCAL_HOSTNAME=g["ips"][node],
        GLOO_SOCKET_IFNAME=g["comm_iface"],
        HCCL_SOCKET_IFNAME=g["comm_iface"],
        TP_SOCKET_IFNAME=g["comm_iface"],
        HCCL_IF_BASE_PORT=g["hccl_base_port"],
        HCCL_BUFFSIZE=1024,
        HCCL_BUFFSIZE_EP=4096,
        HCCL_EXEC_TIMEOUT=600,
        HCCL_CONNECT_TIMEOUT=300,
        HCCL_OP_EXPANSION_MODE="CCU_MS",
        ASCEND_VISIBLE_DEVICES=devices,
        ASCEND_RT_VISIBLE_DEVICES=devices,
        VLLM_USE_V2_MODEL_RUNNER=1,
        VLLM_ASCEND_ENABLE_FA3=1,
        VLLM_ASCEND_ENABLE_STEP5_FP8=int(c["model_kind"] == "w8a8_mxfp8"),
        VLLM_ASCEND_TARGET_EXACT_SEQ_LENS=int(role == "p"),
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_KV_CACHE_LAYOUT="BLNHC",
        VLLM_ENGINE_READY_TIMEOUT_S=1800,
        PYTHONHASHSEED=0,
        OMP_NUM_THREADS=1,
        TASK_QUEUE_ENABLE=0,
        TRITON_ALL_BLOCKS_PARALLEL=1,
        VLLM_USE_FASTOKENS=1,
        VLLM_PLUGINS="ascend,ascend_model,ascend_kv_connector,ascend_model_loader",
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        HF_HUB_OFFLINE=1,
        TRANSFORMERS_OFFLINE=1,
        PYTHONUNBUFFERED=1,
        PYTHONDONTWRITEBYTECODE=1,
        CLEAN_JIT_CACHE=0,
        VLLM_ALLOW_LONG_MAX_MODEL_LEN=1,
        ASCEND_LOCAL_COMM_RES=json.dumps(c["ascend_local_comm_res"], separators=(",", ":")),
        MC_STORE_USE_HUGEPAGE=int(
            c["store_hugepage"]
            and cache_mode == "store"
            and (role == "p" or (role == "d" and c.get("d_use_store")))
        ),
    )
    if g["rpc_ips"]:
        e["STEP5_HOSTDIAG_RPC_IP"] = g["rpc_ips"][node]
    if role == "p":
        if g.get("pp", 1) > 1:
            e["VLLM_PP_LAYER_PARTITION"] = g["pp_partition"]
        # union sparse prefill is opt-in per role.
        e["VLLM_ASCEND_ENABLE_STEP4_UNION_SPARSE"] = str(
            int(c.get("p_enable_union_sparse", c["use_union_sparse"]))
        )
    else:
        e.update(VLLM_ASCEND_MTP_EXACT_SEQ_LENS=0)
        # decode keeps the plain per-token GBSA path.
        e["VLLM_ASCEND_ENABLE_STEP4_UNION_SPARSE"] = str(int(c.get("d_enable_union_sparse", 0)))
    cache = Path(c["cache_root"]) / role / f"node{node}"
    for var, directory in [
        ("TORCH_EXTENSIONS_DIR", "torch-extensions"),
        ("XDG_CACHE_HOME", "xdg"),
        ("TRITON_CACHE_DIR", "triton"),
        ("VLLM_CACHE_ROOT", "vllm"),
        ("ASCEND_CACHE_PATH", "ascend"),
        ("HF_HOME", "hf"),
    ]:
        e[var] = str(cache / directory)
    force = bool(c["force_eplb"]) and not c["accuracy"]
    extra = dict(
        enable_cpu_binding=bool(c.get("enable_cpu_binding", True)),
        enable_shared_expert_dp=True,
        multistream_overlap_shared_expert=True,
        enable_force_eplb=force,
        enable_prefill_mc2=False,
        enable_fused_mc2=0,
    )
    extra.update(c.get("additional_config_extra") or {})
    if extra.get("enable_force_eplb") is not False:
        raise ValueError("Disable forced expert routing on both backends")
    if role == "p" and c.get("p_enable_mixed_prefill"):
        extra["scheduler_config"] = {"enable_mixed_prefill": True}
    a = [
        c["python_bin"],
        "-B",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        c["model_path"],
        "--served-model-name",
        c["served_model_name"],
        "--trust-remote-code",
        "--load-format",
        "safetensors",
        "--safetensors-load-strategy",
        "prefetch",
        "--quantization",
        "ascend",
        "--dtype",
        "bfloat16",
        "--distributed-executor-backend",
        "mp",
        "--tensor-parallel-size",
        str(g["tp"]),
        "--pipeline-parallel-size",
        str(g["pp"] if role == "p" else 1),
        "--enable-expert-parallel",
        "--all2all-backend",
        "allgather_reducescatter",
        "--max-model-len",
        str(c["max_model_len"]),
        "--max-num-seqs",
        str(g["max_num_seqs"]),
        "--max-num-batched-tokens",
        str(g["chunk_size"]),
        "--gpu-memory-utilization",
        str(g["gpu_memory_utilization"]),
        "--block-size",
        str(c["block_size"]),
        "--skip-mm-profiling",
        "--enable-prompt-tokens-details",
        # store 模式下也可同时开启本地 prefix cache（本地命中）。
        # 由 config.json 的 p_local_prefix_caching / d_local_prefix_caching 控制。
        "--enable-prefix-caching"
        if (role == "p" and cache_mode == "hbm")
        or (role == "p" and cache_mode == "store" and c.get("p_local_prefix_caching"))
        or (role == "d" and c.get("d_local_prefix_caching"))
        else "--no-enable-prefix-caching",
        "--async-scheduling" if g["async_scheduling"] else "--no-async-scheduling",
        "--additional-config",
        json.dumps(extra, separators=(",", ":")),
        "--compilation-config",
        json.dumps(
            dict(
                cudagraph_mode="NONE" if (c["accuracy"] or c.get("eager")) else "FULL_DECODE_ONLY",
                **(dict(max_cudagraph_capture_size=512) if role == "d" and not c["accuracy"] else {}),
            )
        ),
    ]
    if role == "p":
        # P api-server-count / renderer workers.
        _api = int(c.get("p_api_server_count", 0) or 0)
        if _api > 0:
            a += ["--api-server-count", str(_api)]
        _rw = int(c.get("p_renderer_num_workers", 0) or 0)
        if _rw > 0:
            a += ["--renderer-num-workers", str(_rw)]
        # support DP>1 prefill engines (DP2 x TP4 x EP8).
        _dp = int(g.get("dp", 1))
        if _dp > 1:
            _dpl = int(g.get("dp_local", _dp))
            a += [
                "--data-parallel-backend",
                "mp",
                "--data-parallel-size",
                str(_dp),
                "--data-parallel-size-local",
                str(_dpl),
                "--data-parallel-address",
                g["ips"][0],
                "--data-parallel-rpc-port",
                str(g.get("dp_rpc_port", 13790)),
                "--data-parallel-hybrid-lb",
                "--data-parallel-start-rank",
                "0",
                "--api-server-count",
                str(_dpl),
            ]
        else:
            a += ["--data-parallel-size", "1"]
        if len(g["ips"]) > 1:
            a += [
                "--nnodes",
                str(len(g["ips"])),
                "--node-rank",
                str(node),
                "--master-addr",
                g["ips"][0],
                "--master-port",
                str(g["master_port"]),
            ]
        a += ["--host", g["ips"][node], "--port", str(g["api_port"])] if node == 0 else ["--headless"]
    else:
        a += [
            "--data-parallel-backend",
            "mp",
            "--data-parallel-size",
            str(g["dp"]),
            "--data-parallel-size-local",
            str(g["dp_local"]),
            "--data-parallel-address",
            g["ips"][0],
            "--data-parallel-rpc-port",
            str(g["dp_rpc_port"]),
            "--data-parallel-hybrid-lb",
            "--data-parallel-start-rank",
            str(node * g["dp_local"]),
            "--api-server-count",
            str(int(c.get("d_api_server_count") or min(2, g["dp_local"]))),
            "--host",
            g["ips"][node],
            "--port",
            str(g["api_port"]),
        ]
    mtp = "none" if c["accuracy"] else g["mtp"]
    if mtp != "none":
        spec = dict(method="mtp", num_speculative_tokens=3, enforce_eager=False)
        if mtp == "synthetic":
            spec.update(
                rejection_sample_method="synthetic",
                synthetic_acceptance_length=g["synthetic_acceptance_length"],
            )
        a += ["--speculative-config", json.dumps(spec)]
    if c["accuracy"] or c.get("eager"):
        a += ["--enforce-eager"]
    if role == "p" and int(c.get("p_long_prefill_token_threshold") or 0) > 0:
        a += ["--long-prefill-token-threshold", str(int(c["p_long_prefill_token_threshold"]))]
    kv = connector(c, role, cache_mode)
    if kv:
        a += ["--kv-transfer-config", json.dumps(kv, separators=(",", ":"))]
    return e, a


def render(c, role, node=0, cache_mode=None):
    if role in ["p", "d"]:
        cache_mode = cache_mode or c["p"]["cache_mode"]
        e, argv = server(c, role, node, cache_mode)
    elif role == "master":
        e = {}
        port = int(c["store_master_address"].rsplit(":", 1)[1])
        # 水位/回收比例改为可配置，便于高并发下提前腾出余量
        argv = [
            "mooncake_master",
            "--port",
            str(port),
            f"--metrics_port={c.get('store_master_metrics_port', 9044)}",
            "--eviction_high_watermark_ratio",
            str(c.get("eviction_high_watermark_ratio", 0.8)),
            "--eviction_ratio",
            str(c.get("eviction_ratio", 0.1)),
            "--default_kv_lease_ttl",
            "11000",
            "--enable_offload=false",
            "--client_ttl=120",
        ]
    else:
        assert role == "proxy" and c["mode"] == "pd"
        e = {}
        argv = [
            c["python_bin"],
            str(ROOT / "proxy.py"),
            "--host",
            c["proxy"]["host"],
            "--port",
            str(c["proxy"]["port"]),
            "--workers",
            str(c["proxy"]["workers"]),
            "--max-retries",
            str(c["proxy"]["max_retries"]),
            "--prefiller-hosts",
            c["p"]["ips"][0],
            "--prefiller-ports",
            str(c["p"]["api_port"]),
            "--decoder-hosts",
            *c["d"]["ips"],
            "--decoder-ports",
            *[str(c["d"]["api_port"]) for _ in c["d"]["ips"]],
        ]
    q = shlex.quote
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "unset PYTHONPATH LD_PRELOAD ASCEND_LAUNCH_BLOCKING VLLM_SERVER_DEV_MODE VLLM_PP_LAYER_PARTITION",
        "set +u",
        "source " + q(c["runtime_env"]),
        "set -u",
        "for name in $(compgen -e); do",
        '  case "$name" in MF_*|MEMFABRIC_*|ASCEND_MF_*|MC_TENT_*|MC_USE_TENT) unset "$name" ;; esac',
        "done",
        "unset ASCEND_ENABLE_USE_FABRIC_MEM ASCEND_GLOBAL_RESOURCE_CONFIG STEP5_DIAG_DIR STEP5_HOSTDIAG_RPC_IP",
        "unset MOONCAKE_CONFIG_PATH MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE",
        "for name in LD_LIBRARY_PATH PYTHONPATH; do",
        '  value="${!name-}"; clean=(); IFS=: read -r -a entries <<< "$value"',
        '  for entry in "${entries[@]}"; do',
        "    case \"$entry\" in *memfabric*|*memcache_hybrid*|'') continue ;; esac",
        '    clean+=("$entry")',
        "  done",
        '  printf -v "$name" \'%s\' "$(IFS=:; echo "${clean[*]}")"; export "$name"',
        "done",
        "export PATH=" + q(str(Path(c["python_bin"]).parent)) + ':"$PATH"',
    ]
    if role in ["p", "d"] and c.get("ld_library_prepend"):
        lines += ["export LD_LIBRARY_PATH=" + q(str(c["ld_library_prepend"])) + ':"${LD_LIBRARY_PATH:-}"']
    if role in ["p", "d"]:
        for path in [
            c["ascend_source_root"] + "/vllm_ascend",
            c["vllm_core_root"] + "/vllm",
            c["model_path"],
        ]:
            lines += ["test -d " + q(path) + " || { echo " + q("Missing path: " + path) + " >&2; exit 2; }"]
        if c["union_env"]:
            lines += ["set +u", "source " + q(c["union_env"]), "set -u"]
        lines += [
            "source " + q(c["indexer_activate"]),
            "export PYTHONPATH="
            + q(c["ascend_source_root"] + ":" + c["vllm_core_root"])
            + ':"${PYTHONPATH:-}"',
            "export SERVER_SOURCE_ROOT=" + q(c["ascend_source_root"]),
        ]
    lines += ["export " + key + "=" + q(str(value)) for key, value in e.items()]
    if role in ["p", "d"]:
        lines += [
            'mkdir -p "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$ASCEND_CACHE_PATH"',
            "ulimit -l unlimited || true",
        ]
    aff = c.get("cpu_affinity") or {}
    if role in ["p", "d"] and aff.get("enabled"):
        # keep frontend/EngineCore off the worker cores.
        pinned = [
            c["python_bin"],
            str(ROOT / "cpu_affinity.py"),
            "--api",
            str(aff["api_cpus"]),
            "--core",
            str(aff["core_cpus"]),
            "--mc",
            str(aff["mc_cpus"]),
            "--",
        ] + argv
        lines += ["cd /tmp", "exec " + shlex.join(pinned)]
    else:
        lines += ["cd /tmp", "exec " + shlex.join(argv)]
    return "\n".join(lines) + "\n", e, argv
