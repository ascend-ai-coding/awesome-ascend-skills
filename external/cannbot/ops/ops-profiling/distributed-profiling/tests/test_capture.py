# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit
import build
import capture
from contract import tracks


def markers(cards, device=False):
    log = []

    def emit(n, name):
        for rank in range(cards):
            rc = 10000 if name == "sync_ms" else 0
            log.append(f"P12B rank={rank} replay={n} stage={name} rc={rc} ns={len(log)}")

    if device:
        emit(1, "create_control")
        emit(1, "create_gate")
    emit(0, "armed")
    for name in ("instr_begin", "instr_ready", "instr_submitted"):
        if device and name == "instr_submitted":
            emit(1, "gate_wait")
        emit(1, name)
    if device:
        emit(1, "gate_release")
        emit(1, "gate_signal")
    for n in range(13):
        if n:
            emit(n, "enter")
        if 1 <= n <= 6:
            emit(n, "restore_begin")
            emit(n, "restore_end")
        if 1 <= n <= 6:
            for name in ("barrier_begin", "host_ready", "launch_return"):
                emit(n, name)
        if n <= 6:
            emit(n, "sync_ms")
            emit(n, "sync_result")
        if not n:
            emit(0, "restore_begin")
            emit(0, "restore_end")
        else:
            emit(n, "replay_return")
    emit(12, "restore_begin")
    emit(12, "restore_end")
    emit(12, "final_ready")
    if device:
        emit(1, "destroy_gate")
        emit(1, "destroy_control")
    return log


class CaptureTests(unittest.TestCase):
    def test_device_gate_contract(self):
        log = markers(2, True)
        audit.stages("\n".join(log), 2, True)
        for key in ("gate_release", "gate_signal", "gate_wait", "destroy_gate"):
            damaged = [line for line in log if not ("rank=1" in line and "stage=" + key in line)]
            with self.assertRaises(ValueError):
                audit.stages("\n".join(damaged), 2, True)
        with self.assertRaises(ValueError):
            audit.stages("\n".join(log), 2)
        with self.assertRaises(ValueError):
            audit.stages("\n".join(markers(2)), 2, True)

    def test_device_gate_early_release(self):
        log = markers(2, True)
        # Rank zero released before the other rank submitted.
        release = next(line for line in log if "rank=1" in line and "stage=gate_release" in line)
        for i, line in enumerate(log):
            if "stage=instr_submitted" in line and "rank=1" in line:
                log[i] = line.split("ns=")[0] + "ns=" + release.split("ns=")[1]
        with self.assertRaisesRegex(ValueError, "before all submissions"):
            audit.stages("\n".join(log), 2, True)

    def test_device_gate_ep8(self):
        log = markers(8, True)
        table = audit.stages("\n".join(log), 8, True)
        self.assertEqual(set(table[1, "gate_signal"]), set(range(8)))
        missing = [x for x in log if "rank=7" not in x or "stage=gate_wait" not in x]
        with self.assertRaisesRegex(ValueError, "incomplete rank coverage"):
            audit.stages("\n".join(missing), 8, True)

    def test_dynamic_rank_count(self):
        for cards in (1, 3, 4, 5, 9, 16, 33):
            table = audit.stages("\n".join(markers(cards, True)), cards, True)
            self.assertEqual(set(table[1, "gate_signal"]), set(range(cards)))
            self.assertEqual(build.source_for(cards), build.source_for())
        for cards in (0, -1, True):
            with self.assertRaises(ValueError):
                build.source_for(cards)

    def test_pinned_pair(self):
        for arch in ("aarch64", "x86_64"):
            spec = build.VERSION[arch]
            self.assertNotIn("cards", spec)
            self.assertEqual(hashlib.sha256(build.source_for()).hexdigest(), spec["source"])

    def test_wrong_profiler_stops_before_build(self):
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "bin/msopprof"
            exe.parent.mkdir()
            exe.write_bytes(b"wrong")
            out = Path(directory) / "out"
            with (
                patch.object(build.platform, "machine", return_value="aarch64"),
                patch.object(build.shutil, "which", return_value=str(exe)),
                self.assertRaisesRegex(ValueError, "unverified executable"),
            ):
                build.build(out, 8)
            self.assertFalse(out.exists())

    def test_overlap_and_missing_track(self):
        profile = dict(
            samples=3, roles=["cubecore", "veccore1"], pipes=["CUBE", "VECTOR", "MTE2", "MTE3"]
        )
        events = [dict(pid=p, ph="X", ts=0, dur=1, tid="VECTOR") for p in tracks(profile)]
        for name, ts, dur in [
            ("CUBE", 0, 5),
            ("CUBE", 1, 2),
            ("CUBE", 7, 1),
            ("MTE2", 0, 1),
            ("MTE3", 0, 1),
        ]:
            events.append(dict(pid="core0.cubecore", ph="X", ts=ts, dur=dur, tid=name))
        self.assertEqual(audit.summarize(events, profile)["cube_gap"], 2)
        with self.assertRaises(ValueError):
            audit.summarize([e for e in events if e["pid"] != "core2.veccore1"], profile)

    def test_marker_identity_includes_track_and_time(self):
        profile = dict(samples=1, roles=["cubecore"], pipes=["CUBE"])
        mark = dict(name="MarkStamp0", ph="X", pid="core0.cubecore", tid="SCALAR", ts=0, dur=0.001)
        events = [
            mark,
            dict(mark, tid="CUBE"),
            dict(mark, ts=2),
            dict(mark, name="CUBE", tid="CUBE", ts=1, dur=1),
        ]
        self.assertEqual(audit.summarize(events, profile)["events"], 4)
        with self.assertRaisesRegex(ValueError, "duplicate marker event"):
            audit.summarize(events + [dict(mark)], profile)

    def test_failed_application_cannot_be_rescued_by_parse_success(self):
        data = dict(passed=False, rank=0)
        with self.assertRaisesRegex(ValueError, "precision failed"):
            audit.check_precision(data, 0, "0,1", "digest", {})

    def test_late_submission_is_a_warning_only(self):
        rows = [dict(rank=0, span=4300, cube_gap=4190), dict(rank=1, span=101, cube_gap=4)]
        result = audit.assess(rows, {0: 1000, 1: 4201000})
        self.assertEqual(result["finding"], "submission_skew_suspected")
        self.assertEqual(result["residual_spread_us"], 1)
        rows[0].update(span=102, cube_gap=5)
        result = audit.assess(rows, {0: 1000, 1: 1500})
        self.assertEqual(result["finding"], "needs_independent_control")
        self.assertEqual(result["quantitative_use"], "unverified")

    def test_out_of_order_on_one_rank(self):
        for device in (False, True):
            log = markers(3, device)
            # Output may be interleaved across ranks. Check timestamps, not line order.
            audit.stages("\n".join(reversed(log)), 3, device)
            for step, stage in ((1, "replay_return"), (3, "restore_end"), (12, "restore_end"),
                                (0, "sync_result"), (6, "launch_return"), (9, "enter")):
                with self.subTest(device=device, stage=stage, step=step):
                    tag = f"rank=2 replay={step} stage={stage} "
                    bad = [x.split("ns=")[0] + "ns=0" if tag in x else x for x in log]
                    with self.assertRaises(ValueError):
                        audit.stages("\n".join(bad), 3, device)

    def test_partial_or_changed_replay(self):
        log = markers(3)
        audit.stages("\n".join(log), 3)
        for incomplete in (log[:-1], log[:-8], log + log[-1:]):
            with self.assertRaises(ValueError):
                audit.stages("\n".join(incomplete), 3)


class ComparisonTests(unittest.TestCase):
    def test_gap_is_internal_and_merged(self):
        from compare import gap_bounds

        events = [
            dict(ph="X", ts=t, dur=d, tid=kind)
            for t, d, kind in (
                (10, 20, "VECTOR"),
                (12, 5, "CUBE"),
                (13, 1, "CUBE"),
                (19, 6, "CUBE"),
            )
        ]
        self.assertEqual(gap_bounds(events), dict(before_us=7, gap_us=2, after_us=11))
        self.assertIsNone(gap_bounds(events[:-1]))

    def test_mixed_programs_rejected(self):
        from compare import compare

        with self.assertRaisesRegex(ValueError, "different operator binaries"):
            compare({"binary": "a"}, {"binary": "b"}, None, None)


class VectorCapture(unittest.TestCase):
    """Exercise both launches and real audit logic without importing operator code."""

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.profile = dict(
            cards=2,
            case="vector-short",
            kernel_filter="reduce*",
            op_name="reduce",
            block_dim=1,
            is_mc2=0,
            samples=1,
            roles=["veccore0"],
            pipes=["VECTOR"],
            report_fields={},
            check_fields={"verified": True},
            stable_fields=["input_id"],
        )
        (root / "profile.json").write_text(json.dumps(self.profile))
        binary = root / "reduce.so"
        binary.write_bytes(b"test")
        self.args = SimpleNamespace(
            profile=root / "profile.json",
            artifact=binary,
            binary=build.digest(binary),
            out=root / "result",
            record=[],
            native_timeout=30,
            profile_timeout=500,
            mode="aligned",
            reuse_build=None,
            extracted=None,
            launcher="torchrun",
            worker=["--", "-m", "test_op", "{binary}", "{output}"],
        )
        self.calls = []
        self.bad_native = False

    def mock_build(self, out, cards, extracted, device_gate=False):
        self.assertEqual(self.args.mode, "device" if device_gate else "aligned")
        self.assertEqual(cards, 2)
        out.mkdir()
        for name in ["worker.sh", "probe.so"]:
            (out / name).touch()

    def mock_run(self, cmd, cwd, env, seconds, log):
        self.calls.append(cmd)
        active = "PIPE_CAPTURE_ARM" in env
        self.assertEqual(active, len(self.calls) == 2 and self.args.mode != "original")
        self.assertEqual(env.get("PIPE_CAPTURE_PROGRESS"), str(cwd / "host.progress") if active else None)
        self.assertNotIn("PIPE_CAPTURE_PYTHON", env)
        if not active:
            self.assertNotIn("PIPE_EXPECT_PYTHON", env)
            self.assertNotIn("PIPE_CAPTURE_CARDS", env)
        if active:
            self.assertEqual(env["PIPE_CAPTURE_CARDS"], "2")
            self.assertEqual(env["PIPE_EXPECT_PYTHON"], sys.executable)
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(Path(sys.executable).parent))
            self.assertEqual((cwd / "host.progress").stat().st_size, 512)
        folder = Path(cmd[-1])
        folder.mkdir()
        for rank, device in enumerate([5, 2]):
            report = dict(
                rank=rank,
                passed=not self.bad_native,
                case="vector-short",
                devices="5,2",
                program_artifact={"sha256": cmd[-2]},
                checks=[dict(execution="eager", repeat=0, verified=True, input_id=rank)],
            )
            (folder / f"rank{rank}.json").write_text(json.dumps(report))
            if len(self.calls) == 2:
                base = cwd / "pipe/OPPROF_trial" / f"device{device}" / "symbol/0"
                dump = base / "dump"
                dump.mkdir(parents=True)
                (dump / "op_basic_info.txt").write_text(
                    f"Op Name=reduce\nIs MC2=0\nDevice Id={device}\nBlock Dim=1"
                )
                (dump / "timeline.bin.0").write_bytes(b"raw")
                (base / "visualize_data.bin").write_bytes(b"visual")
                events = [
                    dict(ph="X", pid="core0.veccore0", tid="VECTOR", dur=2, ts=t)
                    for t in (1, 6)
                ]
                if "--aic-metrics=InstrTimeline" in cmd:
                    (dump / "pc_start_addr.txt").write_text("0x1000")
                    for event in events:
                        event.update(name="VADD", args={"pc_addr": "0x1010", "code": "op.asc:5"})
                        if rank == 1 and getattr(self, "missing_pc", False):
                            event["args"] = {}
                (base / "trace.json").write_text(json.dumps(dict(traceEvents=events)))
        log.write_text(
            "\n".join(
                (markers(2, self.args.mode == "device") if active else [])
                + ["Profiling data parse finished", "Op profiling finish"]
            )
        )

    def execute(self):
        with (
            patch.dict(
                os.environ, ASCEND_RT_VISIBLE_DEVICES="5,2", PIPE_CAPTURE_PROGRESS="/stale", PIPE_CAPTURE_CARDS="99"
            ),
            patch.object(capture, "run", self.mock_run),
            patch.object(capture, "build", self.mock_build),
            patch.object(capture, "locate", return_value=self.args.artifact),
            patch.object(capture, "version_of", return_value="test version"),
        ):
            capture.capture(self.args)

    def test_worker_entry_checked_before_native_control(self):
        for entry in (["-c", "pass"], ["-m", "../worker"], ["worker.py"]):
            with self.subTest(entry=entry):
                self.args.worker = ["--", *entry, "{binary}", "{output}"]
                with self.assertRaisesRegex(ValueError, "worker"):
                    self.execute()
                self.assertFalse(self.calls)

    def test_offline_mapping_matches_receipt(self):
        self.args.metric = "InstrTimeline"
        self.execute()
        root = self.args.out
        receipt = root / "capture.json"
        data = json.loads(receipt.read_text())
        receipt.write_text(json.dumps(dict(data, devices="2,5")))
        for allocation in (None, "5,2"):
            with self.assertRaisesRegex(ValueError, "recorded allocation"):
                audit.audit(root, (root / "console.log").read_text(), self.args.binary,
                            self.profile, allocation=allocation)

    def test_unregistered_and_missing_digest_are_not_raw_checked(self):
        self.execute()
        root = self.args.out
        receipt = root / "capture.json"
        data = json.loads(receipt.read_text())
        data.pop("tool_sha256")
        for mode in ("original", "aligned"):
            for extra in ({}, {"tool_sha256": "0" * 64}):
                with self.subTest(mode=mode, extra=extra):
                    receipt.write_text(json.dumps(dict(data, mode=mode, **extra)))
                    log = (root / "console.log").read_text()
                    if mode == "original":
                        log = "\n".join(x for x in log.splitlines() if "P12B" not in x)
                    index = audit.audit(root, log, self.args.binary, self.profile)
                    self.assertFalse(index["raw_checked"])

    def test_vector_only_and_noncontiguous_devices(self):
        from compare import compare

        self.execute()
        self.assertIn("--kernel-name=reduce*", self.calls[1])
        self.assertIn("--nproc-per-node=2", self.calls[1])
        root = self.args.out
        index = json.loads((root / "index.json").read_text())
        self.assertEqual([r["device"] for r in index["ranks"]], [5, 2])
        report = compare(index, index, root, root)
        self.assertEqual(report["pipe"], "VECTOR")
        self.assertEqual(report["runs"][0]["ranks"][0]["bounds"]["gap_us"], 3)
        with self.assertRaisesRegex(ValueError, "unexpected Op Name"):
            audit.audit(
                root,
                (root / "console.log").read_text(),
                self.args.binary,
                dict(self.profile, op_name="wrong"),
            )

    def test_instruction_capture(self):
        from compare import compare

        self.args.mode = "device"
        self.args.metric = "InstrTimeline"
        self.args.instr_timeline_pipe = "vector"
        self.execute()
        self.assertIn("--aic-metrics=InstrTimeline", self.calls[1])
        self.assertIn("--instr-timeline-pipe=vector", self.calls[1])
        self.assertNotIn("--aic-metrics=PipeTimeline", self.calls[1])
        root = self.args.out
        index = json.loads((root / "index.json").read_text())
        self.assertEqual(index["metric"], "InstrTimeline")
        self.assertFalse(index["raw_checked"])
        self.assertEqual([r["device"] for r in index["ranks"]], [5, 2])
        for row in index["ranks"]:
            stats = row["instructions"]
            self.assertEqual(stats["by_instruction"], {"VADD": 2})
            self.assertEqual(stats["unique_pcs"], 1)
            self.assertEqual(stats["with_source"], 2)
        with self.assertRaisesRegex(ValueError, "requires PipeTimeline"):
            compare(index, index, root, root)

    def test_missing_instruction_pc_on_one_rank(self):
        self.args.metric = "InstrTimeline"
        self.missing_pc = True
        with self.assertRaisesRegex(ValueError, "rank 1 device 2: .*instruction PC"):
            self.execute()
        self.assertFalse((self.args.out / "index.json").exists())

    def test_instruction_filter_and_scope(self):
        self.args.metric = "InstrTimeline"
        self.args.instr_timeline_pipe = "cube"
        with self.assertRaisesRegex(ValueError, "excludes required pipes"):
            self.execute()
        self.args.instr_timeline_pipe = "vector|scalar"
        with self.assertRaisesRegex(ValueError, "invalid instruction pipe"):
            self.execute()
        with self.assertRaisesRegex(ValueError, "scope requires"):
            capture.capture_scoped(self.args)
        self.args.metric = "PipeTimeline"
        with self.assertRaisesRegex(ValueError, "requires InstrTimeline"):
            self.execute()
        self.assertEqual(self.calls, [])

    def test_pipe_event_is_not_an_instruction(self):
        event = dict(ph="X", name="VECTOR", tid="VECTOR", dur=1, pid="core0.veccore0",
                     args={"pc_addr": "0x1010"})
        with self.assertRaisesRegex(ValueError, "mnemonic"):
            audit.instruction_summary([event], None, None, True)
        event["name"] = "VADD"
        with self.assertRaisesRegex(ValueError, "outside pipe filter"):
            audit.instruction_summary([event], None, "cube", True)

    def test_installed_entry(self):
        standalone = self.args.out
        standalone.mkdir()
        build.publish_launcher(standalone)
        result = subprocess.check_output(
            [str(standalone / "msopprof-pipe"), "--help"], cwd=standalone.parent, text=True
        )
        self.assertIn("--profile-timeout", result)
        self.assertIn("InstrTimeline", result)
        self.assertIn("--instr-timeline-pipe", result)
        self.assertNotIn("--mode", result)
        self.assertNotIn("--reuse-build", result)

    def test_full_device_pipe_records_driver_calls_without_filtering(self):
        self.args.mode = "device"
        self.profile.update(samples=6, roles=["cubecore", "veccore0", "veccore1"])
        self.args.profile.write_text(json.dumps(self.profile))
        build_stub, run_stub = self.mock_build, self.mock_run

        def with_selector(out, *args, **kwargs):
            build_stub(out, *args, **kwargs)
            (out / "channels.so").touch()

        def check_mask(cmd, cwd, env, seconds, log):
            if "PIPE_CAPTURE_ARM" in env:
                self.assertEqual(env.get("PIPE_BIU_MASK"), str((1 << 18) - 1))
                self.assertTrue((cwd / "channels.so").is_file())
                raise RuntimeError("verified mask")
            run_stub(cmd, cwd, env, seconds, log)

        self.mock_build, self.mock_run = with_selector, check_mask
        with self.assertRaisesRegex(RuntimeError, "verified mask"):
            self.execute()

    def test_device_mode(self):
        self.args.mode = "device"
        self.execute()
        index = json.loads((self.args.out / "index.json").read_text())
        self.assertEqual(index["mode"], "device")
        self.assertEqual(index["biu_loss_reporting"], "unknown")
        self.assertEqual(index["gate_release_skew_us"], 0.001)
        self.assertEqual(index["gate_signal_skew_us"], 0.001)
        self.assertEqual(index["quantitative_use"], "unverified")
        self.assertNotIn("residual_spread_us", index)

    def test_release_skew_is_diagnostic_only(self):
        self.args.mode = "device"
        self.execute()
        root = self.args.out
        lines = (root / "console.log").read_text().splitlines()
        delayed = False
        for i, line in enumerate(lines):
            if "stage=gate_release" in line and "rank=1" in line:
                delayed = True
            if delayed and "ns=" in line:
                prefix, ns = line.rsplit("ns=", 1)
                lines[i] = prefix + "ns=" + str(int(ns) + 10000)
        index = audit.audit(root, "\n".join(lines), self.args.binary, self.profile)
        self.assertEqual(index["finding"], "gate_timing_suspected")
        self.assertEqual(index["quantitative_use"], "unverified")

    def test_driver_loss_without_warning_rejects_capture(self):
        run = self.mock_run

        def loss(cmd, cwd, env, seconds, log):
            run(cmd, cwd, env, seconds, log)
            if log.name == "console.log":
                with log.open("a") as stream:
                    stream.write("\nPIPE_BIU stop dev=2 ch=26 rc=2326\n")
        self.args.mode = "device"
        self.mock_run = loss
        with self.assertRaisesRegex(ValueError, "reported InstrProf data loss"):
            self.execute()
        failure = json.loads((self.args.out / "failure.json").read_text())
        self.assertEqual(failure["biu_losses"], [{"device": 2, "channel": 26}])
        self.assertFalse((self.args.out / "index.json").exists())

    def test_failure_before_profiling(self):
        self.bad_native = True
        with self.assertRaisesRegex(ValueError, "precision failed"):
            self.execute()
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((self.args.out / "index.json").exists())

    def test_failed_output_reports_changed_field(self):
        self.profile["stable_fields"].append("output_sha")
        self.args.profile.write_text(json.dumps(self.profile))
        run = self.mock_run

        def mismatch(cmd, cwd, env, seconds, log):
            run(cmd, cwd, env, seconds, log)
            for path in Path(cmd[-1]).glob("rank*.json"):
                data = json.loads(path.read_text())
                bad = log.name == "console.log" and data["rank"] == 1
                data["passed"] = not bad
                data["checks"][0]["output_sha"] = "b" * 64 if bad else "a" * 64
                path.write_text(json.dumps(data))

        self.mock_run = mismatch
        with self.assertRaisesRegex(ValueError, "rank 1 precision failed.*output_sha"):
            self.execute()
        failure = json.loads((self.args.out / "failure.json").read_text())
        self.assertNotIn("input_id", failure["error"])
        self.assertFalse((self.args.out / "index.json").exists())

    def test_drift(self):
        self.execute()
        root = self.args.out
        p = root / "precision/rank1.json"
        data = json.loads(p.read_text())
        data["checks"][0]["input_id"] = 7
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "input identity"):
            audit.audit(root, (root / "console.log").read_text(), self.args.binary, self.profile)

    def test_wrong_binary(self):
        self.args.artifact.write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "binary mismatch"):
            self.execute()
        self.assertFalse(self.calls)

    def test_original_has_no_observer_or_fake_timing(self):
        self.args.mode = "original"
        self.execute()
        out = self.args.out
        self.assertNotIn("worker.sh", self.calls[1])
        self.assertFalse((out / "build").exists())
        self.assertFalse((out / "host.progress").exists())
        index = json.loads((out / "index.json").read_text())
        self.assertIsNone(index["submit_skew_us"])
        self.assertEqual(index["mode"], "original")
        self.assertEqual(index["quantitative_use"], "unverified")
        self.assertEqual(len(index["ranks"]), 2)
        with self.assertRaisesRegex(ValueError, "unexpected alignment"):
            audit.audit(
                out,
                (out / "console.log").read_text() + "\n" + markers(2)[0],
                self.args.binary,
                self.profile,
            )

    def test_old_probe_exit_and_unrelated_numeric_fields(self):
        info = capture.diagnostics("failed (exitcode: 88) local_rank: 3 (pid: 456)")
        self.assertIn("host.progress", capture.failure_reason(info))
        info = capture.diagnostics("P12B rank=0 replay=1 stage=sync_ms rc=10000 ns=507015")
        self.assertIsNone(capture.failure_reason(info))

    def test_worker_exit_hidden_by_profiler(self):
        run = self.mock_run

        def failed(cmd, cwd, env, seconds, log):
            if log.name == "native.log":
                return run(cmd, cwd, env, seconds, log)
            log.write_text("P12_PROGRESS rank=1 op=open errno=2 path=/tmp/host.progress\n"
                           "failed (exitcode: 88) local_rank: 1 (pid: 123) of binary: bash")

        self.mock_run = failed
        with self.assertRaisesRegex(ValueError, "host.progress"):
            self.execute()
        failure = json.loads((self.args.out / "failure.json").read_text())
        self.assertEqual(failure["worker_exits"], {"1": 88})
        self.assertEqual(failure["phase"], "profile")
        self.assertIn("errno=2", failure["error"])
        self.assertFalse((self.args.out / "index.json").exists())

    def test_device_error_keeps_failed_stage(self):
        log = ("P12B rank=1 replay=2 stage=sync_result rc=507015 ns=100\n"
               "P12B rank=1 replay=2 stage=restore_end rc=0 ns=110\n"
               "[rank1]: RuntimeError: AICore error, error code: 507015\n"
               "  rank      : 1 (local_rank: 1)\n  exitcode  : 1 (pid: 345)")
        info = capture.diagnostics(log)
        self.assertEqual(info["worker_exits"], {"1": 1})
        self.assertIn("507015", info["device_error"])
        self.assertEqual(info["failed_marker"]["1"]["stage"], "sync_result")
        self.assertEqual(info["last_marker"]["1"]["stage"], "restore_end")

    def test_timeout_records_partial_evidence(self):
        run = self.mock_run

        def fail(cmd, cwd, env, seconds, log):
            if log.name == "native.log":
                return run(cmd, cwd, env, seconds, log)
            log.write_text(markers(2)[0])
            error = subprocess.CalledProcessError(124, cmd)
            error.cleanup_error = "worker still active"
            raise error

        self.mock_run = fail
        with self.assertRaises(subprocess.CalledProcessError):
            self.execute()
        out = self.args.out
        failure = json.loads((out / "failure.json").read_text())
        self.assertEqual(failure["phase"], "profile")
        self.assertTrue(failure["timeout_possible"])
        self.assertEqual(failure["returncode"], 124)
        self.assertEqual(failure["cleanup_error"], "worker still active")
        self.assertEqual(failure["last_marker"]["0"]["stage"], "armed")
        self.assertFalse((out / "index.json").exists())

    def test_no_downgrade_after_marker_loss(self):
        self.execute()
        log = "Profiling data parse finished\nOp profiling finish"
        with self.assertRaisesRegex(ValueError, "sequence changed"):
            audit.audit(self.args.out, log, self.args.binary, self.profile)


class ProcessBoundary(unittest.TestCase):
    def test_nonzero_exit_stops_remaining_worker(self):
        # A worker inherits the launcher group and holds a lock until exit.
        program = """
import fcntl, os, signal, sys, time
with open('lock', 'w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if os.fork():
        sys.exit(17)
    time.sleep(6)
"""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(subprocess.CalledProcessError) as error:
                capture.run([sys.executable, "-c", program], directory, os.environ, 5, Path(directory) / "out")
            self.assertEqual(error.exception.returncode, 17)
            self.assertFalse(getattr(error.exception, "cleanup_error", None))
            with (Path(directory) / "lock").open() as lock:
                # On Darwin signal delivery may lag behind killpg returning.
                deadline = time.monotonic() + 0.5
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() > deadline:
                            raise
                        time.sleep(0.01)

    def test_stalled_process(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "out"
            with self.assertRaises(subprocess.TimeoutExpired):
                capture.run(
                    [sys.executable, "-c", "import time;print('ready',flush=True);time.sleep(30)"],
                    directory,
                    os.environ,
                    0.8,
                    log,
                )
            self.assertIn("ready", log.read_text())
