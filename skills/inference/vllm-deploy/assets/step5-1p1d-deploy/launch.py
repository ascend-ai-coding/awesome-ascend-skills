"""1P1D: one configurable Prefill engine and one Decode engine."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import launch_base as base

ROOT = Path(__file__).resolve().parent


def load(path=None):
    return json.loads(Path(path or ROOT / "config.json").read_text(encoding="utf-8"))


def require_fields(fields):
    missing = [name for name, value in fields.items() if not value]
    if missing:
        raise ValueError("Fill in config: " + ", ".join(missing))


def master_endpoint(config):
    address = config.get("store_master_address")
    require_fields({"store_master_address": address})
    host, separator, port = address.rpartition(":")
    if not separator or not host or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError("Set store_master_address to a host and TCP port")
    return host, int(port)


def normalized(c, service):
    prefill, decode = c["p_services"], c["d"]
    if len(prefill) != 1 or len(decode["ips"]) != 1 or len(decode["rpc_ips"]) != 1:
        raise ValueError("1P1D requires one Prefill host and one Decode host")
    p = prefill[0]
    backend = service in ("p0", "d0")
    require_fields({"runtime_env": c.get("runtime_env")})
    if service != "master":
        require_fields({"python_bin": c.get("python_bin")})
    if service == "proxy":
        require_fields({"proxy.host": c["proxy"]["host"]})
    if service != "proxy":
        master_endpoint(c)
    if service != "master":
        require_fields({"p_services[0].ip": p["ip"], "d.ips[0]": decode["ips"][0]})
        if p["ip"] == decode["ips"][0]:
            raise ValueError("Prefill and Decode must use distinct API addresses")
    if backend:
        require_fields({name: c.get(name) for name in ("model_path", "install_root", "served_model_name")})
        if service == "p0":
            require_fields({"p_services[0].rpc_ip": p["rpc_ip"], "p_services[0].comm_iface": p["comm_iface"]})
        else:
            require_fields({"d.rpc_ips[0]": decode["rpc_ips"][0], "d.comm_iface": decode["comm_iface"]})

    mode = os.environ.get("STEP5_LAUNCH_MODE", "pd")
    p_cache_mode = os.environ.get("STEP5_P_CACHE_MODE", "store")
    install = Path(c.get("install_root") or ".")
    common = dict(async_scheduling=True, gpu_memory_utilization=0.92, chunk_size=16384)
    # pass extra keys into cfg (used by launch_base.render).
    cfg = dict(
        env_extra=c.get("env_extra"),
        ld_library_prepend=c.get("ld_library_prepend"),
        additional_config_extra=c.get("additional_config_extra"),
        mode=mode,
        accuracy=c["accuracy"],
        eager=bool(int(os.environ.get("STEP5_EAGER", "0"))),
        p_enable_mixed_prefill=c.get("p_enable_mixed_prefill", False),
        p_long_prefill_token_threshold=int(c.get("p_long_prefill_token_threshold", 0) or 0),
        runtime_env=c["runtime_env"],
        python_bin=c.get("python_bin") or sys.executable,
        ascend_source_root=c.get("ascend_source_root") or str(install / "code/vllm-ascend"),
        vllm_core_root=c.get("vllm_core_root") or str(install / "code/vllm-core"),
        indexer_activate=c.get("indexer_activate") or str(install / "indexer/activate.sh"),
        union_env=c.get("union_env") or str(install / "union_env.sh"),
        model_path=c["model_path"],
        model_kind="w4a8",
        served_model_name=c["served_model_name"],
        cache_root=str(install / "cache"),
        max_model_len=c["max_model_len"],
        block_size=c["block_size"],
        force_eplb=c["force_eplb"],
        use_union_sparse=c["use_union_sparse"],
        enable_cpu_binding=c.get("enable_cpu_binding", True),
        p_load_async=c.get("p_load_async", False),
        p_api_server_count=c.get("p_api_server_count", 0),
        d_api_server_count=c.get("d_api_server_count", 0),
        p_renderer_num_workers=c.get("p_renderer_num_workers", 0),
        eviction_high_watermark_ratio=c.get("eviction_high_watermark_ratio", 0.8),
        eviction_ratio=c.get("eviction_ratio", 0.1),
        p_local_prefix_caching=c.get("p_local_prefix_caching", False),
        d_use_store=c.get("d_use_store", False),
        d_store_segment_size=c.get("d_store_segment_size", "64GB"),
        d_consumer_is_to_put=c.get("d_consumer_is_to_put", True),
        d_local_prefix_caching=c.get("d_local_prefix_caching", False),
        store_master_address=c["store_master_address"],
        store_segment_size=c["store_segment_size"],
        store_hugepage=c["store_hugepage"],
        ascend_local_comm_res=c["ascend_local_comm_res"],
        store_master_metrics_port=c.get("store_master_metrics_port", 9044),
        store_engine_id="step5-shared-store",
        proxy=c["proxy"],
    )
    # Fall back to the original values for older, fully specified profiles.
    p_tp = (
        p["tensor_parallel_size"] if "tensor_parallel_size" in p else int(os.environ.get("STEP5_P_TP", "4"))
    )
    p_pp = (
        p["pipeline_parallel_size"]
        if "pipeline_parallel_size" in p
        else int(os.environ.get("STEP5_P_PP", "2"))
    )
    cfg["p"] = dict(
        common,
        ips=[p["ip"]],
        rpc_ips=[p["rpc_ip"]],
        comm_iface=p["comm_iface"],
        tp=p_tp,
        pp=p_pp,
        visible_devices=p.get("visible_devices", list(range(8))),
        pp_partition=p.get("pp_partition"),
        hccl_base_port=p.get("hccl_base_port", 55000),
        max_num_seqs=p.get("max_num_seqs", 48),
        api_port=p["api_port"],
        kv_port=p["kv_port"],
        mtp=os.environ.get("STEP5_MTP") or "synthetic",
        synthetic_acceptance_length=2.8,
        cache_mode=p_cache_mode,
    )
    dp = decode.get("data_parallel_size", 2)
    cfg["d"] = dict(
        common,
        ips=decode["ips"],
        rpc_ips=decode["rpc_ips"],
        comm_iface=decode["comm_iface"],
        tp=decode.get("tensor_parallel_size", 4),
        dp=dp,
        dp_local=dp,
        visible_devices=decode.get("visible_devices", list(range(8))),
        hccl_base_port=decode.get("hccl_base_port", 56000),
        max_num_seqs=decode.get("max_num_seqs", 128),
        dp_rpc_port=decode["dp_rpc_port"],
        api_port=decode["api_port"],
        kv_port=decode["kv_port"],
        mtp=decode["mtp"],
        synthetic_acceptance_length=2.8,
    )
    return cfg


def render(c, service):
    cfg = normalized(c, service)
    role = "p" if service in ["p0", "p1"] else "d" if service.startswith("d") else service
    node = int(service[1:]) if role == "d" else 0
    _cm = os.environ.get("STEP5_P_CACHE_MODE", "store") if role == "p" else "store"
    script, env, argv = base.render(cfg, role, node, _cm)
    if role in ["p", "d"]:
        env.update(
            VLLM_HOST_IP=cfg[role]["rpc_ips"][node],
            STEP5_HOSTDIAG_RPC_IP=cfg[role]["rpc_ips"][node],
            VLLM_ASCEND_PREFILL_MOE_ALLGATHER=1,
            VLLM_ASCEND_ENABLE_MMRS_ND_CACHE=1,
        )
        # enable CANN dynamic-profiling socket so that
        # `msprof --dynamic=on --pid=<worker>` can attach to a running worker.
        if c.get("profiling_mode"):
            env["PROFILING_MODE"] = str(c["profiling_mode"])
        # Step5 PD metrics (jsonl windows/events;
        # Prometheus additionally scrapes the existing /metrics endpoints).
        # PD metrics switch (default off).
        if c.get("pd_metrics", False):
            metrics_run = os.environ.get("STEP5_PD_METRICS_RUN", "pd_metrics_run")
            env["VLLM_ASCEND_PD_METRICS_DIR"] = str(
                Path(c["install_root"]) / "pd_metrics" / metrics_run / service
            )
            env["VLLM_ASCEND_PD_METRICS_INTERVAL_S"] = os.environ.get("STEP5_PD_METRICS_INTERVAL_S", "10")
        # enable the vLLM torch_npu profiler endpoints
        # (/start_profile, /stop_profile) with a per-service trace directory.
        if c.get("profiler_dir"):
            pdir = str(Path(c["profiler_dir"]) / service)
            env["VLLM_TORCH_PROFILER_DIR"] = pdir
            argv += [
                "--profiler-config.profiler=torch",
                f"--profiler-config.torch_profiler_dir={pdir}",
                "--profiler-config.torch_profiler_with_stack=false",
            ]
        if role == "d":
            argv[argv.index("--data-parallel-address") + 1] = c["d"]["rpc_ips"][0]
        if role == "p" and "--kv-transfer-config" in argv:
            kv = json.loads(argv[argv.index("--kv-transfer-config") + 1])
            kv["engine_id"] = "step5-" + service
            for child in kv.get("kv_connector_extra_config", {}).get("connectors", [kv]):
                if child["kv_connector"] == "AscendStoreConnector":
                    child["kv_connector_extra_config"]["mooncake_config"]["prefer_alloc_in_same_node"] = False
            argv[argv.index("--kv-transfer-config") + 1] = json.dumps(kv, separators=(",", ":"))
        # A separate cache per service prevents P0/P1 or local D ranks sharing build output paths.
        for key in [
            "TORCH_EXTENSIONS_DIR",
            "XDG_CACHE_HOME",
            "TRITON_CACHE_DIR",
            "VLLM_CACHE_ROOT",
            "ASCEND_CACHE_PATH",
            "HF_HOME",
        ]:
            env[key] = str(Path(c["install_root"]) / "cache" / service / Path(env[key]).name)
    elif role == "proxy":
        # session affinity switch (default off).
        env["STEP5_SESSION_AFFINITY"] = "1" if c.get("proxy", {}).get("session_affinity") else "0"
        argv = argv[: argv.index("--prefiller-hosts")] + [
            "--prefiller-hosts",
            *[p["ip"] for p in c["p_services"]],
            "--prefiller-ports",
            *[str(p["api_port"]) for p in c["p_services"]],
            "--decoder-hosts",
            *c["d"]["ips"],
            "--decoder-ports",
            *[str(c["d"]["api_port"])] * len(c["d"]["ips"]),
        ]
    # per-run extra environment (e.g. Step5 FP8 KV).
    for _ek, _ev in (c.get("env_extra") or {}).items():
        if not _ek.isascii() or not _ek.isidentifier():
            raise ValueError("Invalid environment variable name")
        if _ev is not None:
            env[_ek] = _ev
    # Keep base setup order; append final explicit values and command after all source operations.
    script = script.rsplit("\nexec ", 1)[0] + "\n"
    script += "\n".join("export " + key + "=" + shlex.quote(str(value)) for key, value in env.items()) + "\n"
    if role in ["p", "d"]:
        dirs = '"$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$ASCEND_CACHE_PATH"'
        if c.get("pd_metrics", False):
            dirs += ' "$VLLM_ASCEND_PD_METRICS_DIR"'
        script += "mkdir -p " + dirs + "\n"
    aff = c.get("cpu_affinity") or {}

    def with_affinity(command):
        if aff.get("enabled") and role in ["p", "d"]:
            require_fields(
                {
                    f"cpu_affinity.{name}": aff.get(name)
                    for name in (
                        "api_cpus",
                        "core_cpus",
                        "mc_cpus",
                        "phase1_cpus",
                        "device_cpus",
                    )
                }
            )
            return [
                c["python_bin"],
                str(ROOT / "cpu_affinity.py"),
                "--api",
                str(aff["api_cpus"]),
                "--core",
                str(aff["core_cpus"]),
                "--mc",
                str(aff["mc_cpus"]),
                "--phase1-core",
                str(aff["phase1_cpus"]),
                "--device-cpus",
                str(aff["device_cpus"]),
                "--workers",
                str(aff.get("workers", len(cfg[role]["visible_devices"]))),
                "--",
            ] + command
        return command

    script += "exec " + shlex.join(with_affinity(argv)) + "\n"
    return script, env, argv


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("service", choices=["p0", "d0", "master", "proxy"])
    p.add_argument("--config", type=Path, default=ROOT / "config.json")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    c = load(a.config)
    script, env, argv = render(c, a.service)
    if a.dry_run:
        print(script, end="")
        return
    if "CHANGE_ME" in script:
        raise SystemExit("Fill config.json model, all API/RPC IPs and Store master first")
    if a.service in ["p0", "p1", "d0", "d1", "d2", "d3"]:
        # Bind test checks that the RPC address belongs to this container/host.
        import socket

        with socket.socket() as s:
            s.bind((env["STEP5_HOSTDIAG_RPC_IP"], 0))
        if not Path("/sys/class/net", env["GLOO_SOCKET_IFNAME"]).exists():
            raise SystemExit("Communication interface not found")
    run = Path(os.environ.get("STEP5_RUN_DIR", str(ROOT / "runs" / a.service)))
    run.mkdir(parents=True, exist_ok=True)
    (run / "launch.sh").write_text(script)
    (run / "config.json").write_text(json.dumps(c, indent=2) + "\n")
    (run / "command.json").write_text(json.dumps(dict(environment=env, argv=argv), indent=2) + "\n")
    os.execv("/bin/bash", ["bash", str(run / "launch.sh")])


if __name__ == "__main__":
    main()
