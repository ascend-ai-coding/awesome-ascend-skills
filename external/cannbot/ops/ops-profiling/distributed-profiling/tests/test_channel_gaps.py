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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import channel_gaps as gaps


def event(pipe, start, duration):
    return dict(pid=gaps.CHANNELS[11], ph="X", tid=pipe, ts=start, dur=duration)


class ChannelGaps(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.events = [event("X", 7, 1), event("X", 1, 3), event("X", 2, 3),
                       event("Y", 4, 2), event("Y", 5, 1), event("Y", 10, 1)]
        self.item = dict(rank=0, channels=[11], trace="attempt-0-rank0-ch11.json")
        self.row = dict(rank=0, device=2, channel=11, status="usable", track=gaps.CHANNELS[11])
        self.identity = dict(devices="2", soc=["chip"], tool="tool", stable=[dict(seed=9)],
                             profile=dict(cards=1, stable_fields=["seed"]))
        self.a = self.view("a")

    def view(self, name):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        data = dict(scope="channel", binary=name * 64, identity=self.identity, target={}, missing=[],
                    attempts=[dict(attempt="attempt-0", channels=[self.row])],
                    selected=[dict(attempt="attempt-0", files=[self.item])])
        (folder / "attempt-0-rank0-ch11.json").write_text(json.dumps(dict(traceEvents=self.events)))
        path = folder / "coverage.json"
        path.write_text(json.dumps(data))
        return path

    def compare(self, digest="b" * 64):
        return gaps.compare(self.a, self.view("b"), "a" * 64, digest, "X", "Y", 2)

    def test_union_internal_only_and_inclusive_threshold(self):
        result = self.compare()
        self.assertEqual(result["quantitative_use"], "unverified")
        m = result["rows"][0]["b"]
        self.assertEqual((m["active_us"], m["gap_count"], m["gap_us"], m["max_gap_us"],
                          m["context_active_us"], m["context_in_gaps_us"]), (5, 1, 2, 2, 3, 1))
        self.assertEqual(gaps.measure(self.events, "X", "Y", 3)["gap_count"], 0)

    def test_wrong_digest(self):
        with self.assertRaises(ValueError):
            self.compare("a" * 64)

    def test_different_inputs(self):
        self.identity["stable"][0]["seed"] = 10
        with self.assertRaises(ValueError):
            self.compare()

    def test_driver_loss(self):
        self.row["status"] = "invalid"
        with self.assertRaises(ValueError):
            self.compare()

    def test_foreign_track(self):
        self.events[0]["pid"] = "other"
        with self.assertRaises(ValueError):
            self.compare()

    def test_no_context(self):
        self.events = self.events[:3]
        with self.assertRaises(ValueError):
            self.compare()

    def test_escape(self):
        self.item["trace"] = "../a/attempt-0-rank0-ch11.json"
        with self.assertRaises(ValueError):
            self.compare()

    def test_bad_duration(self):
        self.events[0]["dur"] = -1
        with self.assertRaises(ValueError):
            self.compare()
