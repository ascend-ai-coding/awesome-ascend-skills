# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Tests for warmup/active parsing in standard compare mode."""

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "msprof_perf_summary.py"
SPEC = importlib.util.spec_from_file_location("msprof_compare_duration_under_test", SCRIPT)
perf = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = perf
SPEC.loader.exec_module(perf)


class CompareDurationTest(unittest.TestCase):
    def _write_csv(self, root, rows, metric="PROF_PipeUtilization"):
        output = root / metric / "PROF_B" / "mindstudio_profiler_output"
        output.mkdir(parents=True)
        with (output / "op_summary_test.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["Op Name", "Task Type", "Task Duration(us)"],
            )
            writer.writeheader()
            for op_name, duration, task_type in rows:
                writer.writerow({
                    "Op Name": op_name,
                    "Task Type": task_type,
                    "Task Duration(us)": duration,
                })

    def _parse(self, rows, warmup, repeats=1):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_csv(Path(tmp), rows)
            return perf._parse_msprof_duration(tmp, warmup=warmup, repeats=repeats)

    def test_single_kernel_discards_warmup(self):
        rows = [("kernel", 10.0, "AI_CORE") for _ in range(4)]
        duration, _name, error = self._parse(rows, warmup=3)
        self.assertIsNone(error)
        self.assertEqual(duration, 10.0)
        self.assertEqual(_name, "kernel")

    def test_multiple_active_runs_are_averaged(self):
        rows = [("kernel", duration, "AI_CORE") for duration in (10.0, 20.0, 30.0)]
        duration, _name, error = self._parse(rows, warmup=1, repeats=2)
        self.assertIsNone(error)
        self.assertEqual(duration, 25.0)

    def test_warmup_only_kernel_uses_position_fallback(self):
        rows = [
            ("preload_stack_16KB", 11.361, "MIX_AIC"),
            ("aclnnPdist_Pdist_Pdist", 330.894, "AI_VECTOR_CORE"),
            ("aclnnPdist_Pdist_Pdist", 332.153, "AI_VECTOR_CORE"),
        ]
        duration, name, error = self._parse(rows, warmup=1)
        self.assertIsNone(error)
        self.assertEqual(duration, 497.28525)
        self.assertEqual(name, "multiple_kernels")

    def test_position_fallback_supports_multiple_active_kernels(self):
        rows = [
            ("preload_stack_16KB", 100.0, "MIX_AIC"),
            ("A", 1.0, "AI_CORE"), ("B", 2.0, "AI_VECTOR_CORE"),
            ("A", 3.0, "AI_CORE"), ("B", 4.0, "AI_VECTOR_CORE"),
            ("A", 5.0, "AI_CORE"), ("B", 6.0, "AI_VECTOR_CORE"),
        ]
        duration, name, error = self._parse(rows, warmup=1, repeats=2)
        self.assertIsNone(error)
        self.assertAlmostEqual(duration, 28 / 3)
        self.assertEqual(name, "multiple_kernels")

    def test_position_fallback_without_warmup(self):
        rows = [
            ("preload_stack_16KB", 100.0, "MIX_AIC"),
            ("kernel", 10.0, "AI_VECTOR_CORE"),
            ("kernel", 20.0, "AI_VECTOR_CORE"),
        ]
        duration, _name, error = self._parse(rows, warmup=0, repeats=2)
        self.assertIsNone(error)
        self.assertAlmostEqual(duration, 65.0)

    def test_multiple_kernels_are_grouped_by_run(self):
        rows = [
            ("A", 1.0, "AI_CORE"), ("B", 2.0, "AI_VECTOR_CORE"),
            ("A", 3.0, "AI_CORE"), ("B", 4.0, "AI_VECTOR_CORE"),
            ("A", 5.0, "AI_CORE"), ("B", 6.0, "AI_VECTOR_CORE"),
        ]
        duration, name, error = self._parse(rows, warmup=1, repeats=2)
        self.assertIsNone(error)
        self.assertEqual(duration, 9.0)
        self.assertEqual(name, "multiple_kernels")

    def test_mismatched_kernel_sequence_uses_position_fallback(self):
        rows = [("A", 1.0, "AI_CORE"), ("B", 2.0, "AI_CORE"),
                ("A", 3.0, "AI_CORE"), ("B", 4.0, "AI_CORE"),
                ("A", 5.0, "AI_CORE"), ("C", 6.0, "AI_CORE")]
        duration, _name, error = self._parse(rows, warmup=1, repeats=2)
        self.assertIsNone(error)
        self.assertEqual(duration, 9.0)

    def test_row_count_mismatch_uses_position_fallback(self):
        rows = [("A", 1.0, "AI_CORE"), ("B", 2.0, "AI_CORE"),
                ("A", 3.0, "AI_CORE"), ("C", 4.0, "AI_CORE")]
        duration, _name, error = self._parse(rows, warmup=1, repeats=2)
        self.assertIsNone(error)
        self.assertEqual(duration, 4.0)

    def test_ai_vector_core_is_a_compute_task_type(self):
        duration, _name, error = self._parse([("kernel", 2.5, "AI_VECTOR_CORE")], warmup=0)
        self.assertIsNone(error)
        self.assertEqual(duration, 2.5)

    def test_zero_warmup_preserves_single_run_semantics(self):
        rows = [("A", 2.0, "AI_CORE"), ("B", 3.0, "AI_VECTOR_CORE")]
        duration, _name, error = self._parse(rows, warmup=0)
        self.assertIsNone(error)
        self.assertEqual(duration, 5.0)

    def test_arbitrary_compute_task_type_is_accepted(self):
        duration, _name, error = self._parse(
            [("kernel", 3.0, "AI_FUTURE_CORE")], warmup=0
        )
        self.assertIsNone(error)
        self.assertEqual(duration, 3.0)

    def test_profiler_control_rows_are_ignored(self):
        rows = [
            ("profiler", 0.0, "PROFILING_ENABLE"),
            ("kernel", 4.0, "AI_VECTOR_CORE"),
            ("profiler", 0.0, "PROFILING_DISABLE"),
            ("profiler", 0.0, "TASK_TIMEOUT_SET"),
            ("profiler", 0.0, ""),
        ]
        duration, _name, error = self._parse(rows, warmup=0)
        self.assertIsNone(error)
        self.assertEqual(duration, 4.0)

    def test_pipe_utilization_is_the_canonical_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_csv(root, [("kernel", 100.0, "AI_CORE")], metric="PROF_ArithmeticUtilization")
            self._write_csv(root, [("kernel", 60.302, "AI_VECTOR_CORE")])
            duration, _name, error = perf._parse_msprof_duration(root, warmup=0, repeats=1)
        self.assertIsNone(error)
        self.assertEqual(duration, 60.302)

    def test_missing_canonical_csv_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_csv(Path(tmp), [("kernel", 10.0, "AI_CORE")], metric="PROF_ArithmeticUtilization")
            duration, _name, error = perf._parse_msprof_duration(tmp, warmup=0)
        self.assertIsNone(duration)
        self.assertEqual(error, "no op_summary csv found for PipeUtilization")

    def test_invalid_repeat_count_is_rejected(self):
        duration, _name, error = self._parse([("kernel", 1.0, "AI_CORE")], warmup=0, repeats=0)
        self.assertIsNone(duration)
        self.assertEqual(error, "invalid warmup/repeats: 0/0")


class CompareWrapperIntegrationTest(unittest.TestCase):
    def _run_with_args(self, args):
        captured = {}
        original_generate = perf._generate_wrapper_script
        original_run = perf._run_msprof_standard
        original_parse = perf._parse_msprof_duration
        try:
            def fake_generate(config):
                captured["config"] = config
                return "synthetic-wrapper"

            def fake_run(wrapper, tmpdir, device_id, warmup):
                return "/tmp/synthetic-prof", None

            def fake_parse(prof_dir, warmup, repeats):
                captured["parse_repeats"] = repeats
                return 1.0, "kernel", None

            perf._generate_wrapper_script = fake_generate
            perf._run_msprof_standard = fake_run
            perf._parse_msprof_duration = fake_parse
            duration, error, _prof_dir = perf._measure_one_impl(
                perf._MeasureInput(
                    Path("/tmp/synthetic-op"), 0, "reference", args, 15, None
                )
            )
        finally:
            perf._generate_wrapper_script = original_generate
            perf._run_msprof_standard = original_run
            perf._parse_msprof_duration = original_parse
        return duration, error, captured

    def test_repeats_flows_from_wrapper_to_parser(self):
        duration, error, captured = self._run_with_args(
            SimpleNamespace(retry=0, seed=0, warmup=3, repeats=2)
        )
        self.assertIsNone(error)
        self.assertEqual(duration, 1.0)
        self.assertEqual(captured["config"].repeats, 2)
        self.assertEqual(captured["parse_repeats"], 2)

    def test_default_repeats_flows_from_wrapper_to_parser(self):
        duration, error, captured = self._run_with_args(
            SimpleNamespace(retry=0, seed=0, warmup=3)
        )
        self.assertIsNone(error)
        self.assertEqual(duration, 1.0)
        self.assertEqual(captured["config"].repeats, 10)
        self.assertEqual(captured["parse_repeats"], 10)


if __name__ == "__main__":
    unittest.main()
