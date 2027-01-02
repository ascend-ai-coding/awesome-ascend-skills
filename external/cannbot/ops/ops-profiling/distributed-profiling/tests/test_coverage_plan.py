# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import capture
import coverage_plan as cp


class DriverEvidence(unittest.TestCase):
    log = ("PIPE_BIU config dev=5 ch=11 bytes=17 loss=1\n"
           "PIPE_BIU start dev=5 ch=11 rc=0\n"
           "PIPE_BIU stop dev=5 ch=11 rc=0\n")

    def status(self, log):
        return cp.driver_status(log, [5], [11])[5, 11][0]

    def test_only_channel_failures_allow_offline_reassessment(self):
        failure = dict(phase="audit", error="rank 2 device 5: core5.cubecore incomplete_biu_end")
        self.assertTrue(cp.channel_failure(failure))
        self.assertFalse(cp.channel_failure(dict(failure, phase="profile")))
        self.assertFalse(cp.channel_failure(dict(failure, error="rank 2 precision failed")))
        self.assertFalse(cp.channel_failure(dict(failure, error=failure["error"] + " other error")))

    def test_requires_v2(self):
        self.assertEqual(self.status(self.log), "usable")
        for log in ["", self.log.split("\n", 1)[1], self.log.replace("loss=1", "loss=0"),
                    self.log.replace("17", "16")]:
            self.assertEqual(self.status(log), "unknown")

    def test_invalid_call_or_loss(self):
        for log in [self.log + self.log, self.log.split("PIPE_BIU stop")[0],
                    self.log.replace("rc=0", "rc=2326"), self.log.replace("rc=0", "rc=-1")]:
            self.assertEqual(self.status(log), "invalid")

    def test_mixed_sources(self):
        observer = ("BIU_START pid=123 dev=5 ch=11 rc=0 bytes=17 loss=1 ns=2\n"
                    "BIU_STOP pid=123 dev=5 ch=11 rc=0 ns=3")
        self.assertEqual(self.status(self.log.split("\n", 1)[1] + observer), "usable")
        self.assertEqual(self.status(observer), "usable")

    def test_unattributed_loss_or_wrong_device(self):
        for text in ["InstrProf channel 11 has data loss", self.log.replace("dev=5", "dev=6")]:
            with self.assertRaises(ValueError):
                self.status(text)


class Scope(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "view"
        self.roots = [Path("run-a"), Path("run-b")]
        self.profile = dict(cards=8, samples=1, roles=list(cp.BIU_ROLES), biu_channels=[26, 27, 28])

    def data(self, omit, identity=1):
        usable = {
            (r, c): ([{"pid": cp.CHANNELS[c]}], {})
            for r in range(8)
            for c in [26, 27, 28]
            if (r, c) != omit
        }
        return self.profile, identity, [], usable

    def run_plan(self, scope, a, b):
        with patch.object(cp, "inspect", side_effect=[a, b]):
            return cp.plan(self.roots, self.out, "sha", scope)

    def test_retry_preserves_source_display_unit_and_timestamps(self):
        first = self.data((0, 26))
        retry = self.data(None)
        event = {"pid": cp.CHANNELS[26], "ts": 3.5, "dur": 1.25}
        retry[3][0, 26] = ([event], {"displayTimeUnit": "us"})
        first[3][1, 26] = ([event], {"displayTimeUnit": "ns"})
        result = self.run_plan("channel", first, retry)
        for unit in result["selected"]:
            item = unit["files"][0]
            trace = json.loads((self.out / item["trace"]).read_text())
            if item["rank"] < 2 and item["channels"] == [26]:
                self.assertEqual(trace["displayTimeUnit"], ("us", "ns")[item["rank"]])
                self.assertEqual(trace["traceEvents"], [event])
            else:
                self.assertNotIn("displayTimeUnit", trace)

    def test_dynamic_ranks(self):
        for n in (2, 3, 4, 9):
            profile = dict(self.profile, cards=n)
            for scope in ("channel", "group", "simultaneous"):
                units = cp.units(profile, scope)
                self.assertEqual({r for unit in units for r, _ in unit}, set(range(n)))

    def test_no_mix_inside_group(self):
        result = self.run_plan("group", self.data((0, 26)), self.data((0, 27)))
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["selected"]), 7)
        self.assertFalse(list(self.out.glob("*rank0*.json")))
        self.assertEqual(json.loads((self.out / "retry.json").read_text())["biu_channels"],
                         [26, 27, 28])

    def test_individual_channel_can_be_replaced(self):
        result = self.run_plan("channel", self.data((0, 26)), self.data((0, 27)))
        self.assertTrue(result["complete"])
        self.assertEqual(len(result["selected"]), 24)
        self.assertFalse((self.out / "retry.json").exists())
        self.assertEqual(len(list(self.out.glob("attempt-1-*.json"))), 1)

    def test_no_cross_rank_stitching(self):
        result = self.run_plan("simultaneous", self.data((0, 26)), self.data((1, 26)))
        self.assertEqual(result["selected"], [])
        self.assertFalse(result["complete"])

    def test_simultaneous_selects_single_attempt(self):
        result = self.run_plan("simultaneous", self.data((0, 26)), self.data(None))
        self.assertTrue(result["complete"])
        self.assertEqual(result["selected"][0]["attempt"], "attempt-1")
        self.assertEqual(len(result["selected"][0]["files"]), 8)

    def test_mismatch_fails_without_partial_view(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.run_plan("group", self.data(None), self.data(None, identity=2))
        self.assertFalse(self.out.exists())

    def test_retry_only_needed_groups(self):
        base = dict(self.profile, samples=2, biu_channels=[11, 12, 13, 26, 27, 28])
        self.assertEqual(cp.retry_profile(base, [((2, 27),)])["biu_channels"], [26, 27, 28])
        with self.assertRaises(ValueError):
            cp.units(dict(self.profile, biu_channels=[26]), "group")

    def test_capture_retry_limit(self):
        args = SimpleNamespace(mode="device", retries=1, out=self.out, scope="group",
                               profile="request", binary="sha")
        with patch.object(capture, "load_profile", return_value=self.profile), \
             patch.object(capture, "capture") as run, \
             patch.object(cp, "inspect", return_value=self.data((0, 26))):
            with self.assertRaises(SystemExit) as stop:
                capture.capture_scoped(args)
            self.assertEqual(stop.exception.code, 2)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.args[0].profile, self.out / "view-0" / "retry.json")
