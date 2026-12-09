"""Small CPU tests; no model/device/service. Run: python -B scripts/test_report.py -v"""
import copy
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from runtime import Trace
from report import analyze, load, render


def row(rid="req-0", start=6, count=4, prompt=10):
    return dict(request_id=rid, token_start=start, scheduled_tokens=count, prompt_tokens=prompt)


def fixture(directory, dp=1, hosts=None):
    traces = [Trace(directory, run_id="run", dp_rank=i, host_id=(hosts or ["one"] * dp)[i]) for i in range(dp)]
    for wave in range(dp):
        counts = [4 if i == wave else 1 for i in range(dp)]
        for i, t in enumerate(traces):
            if i == wave:
                with t.batch([row("req-%d" % i)], phase="formal") as bid:
                    if dp > 1:
                        t.sync(wave, counts, phase="formal")
                t.device(bid, 2.5, phase="formal", scope="synthetic test only")
            elif dp > 1:
                t.sync(wave, counts, phase="formal")
    with traces[0].batch([row("warmup")], phase="warmup"):
        pass
    traces[0].lifecycle("enqueued", "req-0", phase="formal")
    for t in traces:
        t.close()
    return load([directory])


class Tests(unittest.TestCase):
    def test_tp_representative_disabled_and_no_prompt_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "unused"
            off = Trace(directory, run_id="run", representative=False)
            with off.batch([{"invalid": "ignored when disabled"}], phase="formal") as bid:
                self.assertIsNone(bid)
            off.sync(None, [], phase="formal")
            off.close()
            self.assertFalse(directory.exists())
            t = Trace(Path(tmp) / "on", run_id="run")
            q = row(); q["prompt_text"] = "must-not-log"; q["token_ids"] = [99]
            with t.batch([q], phase="formal"):
                pass
            t.close()
            self.assertNotIn("must-not-log", t.path.read_text())
            self.assertNotIn("token_ids", t.path.read_text())

    def test_phase_and_dp_idle_waves(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = analyze(fixture(tmp, 4), run_id="run", dp_size=4, budget=4, expected=4, require_device=True, strict_prefill=True)
            self.assertTrue(data["validation"]["passed"])
            self.assertEqual(data["stats"]["requests"], 4)
            self.assertEqual(data["stats"]["verified_dp_rounds"], 4)
            self.assertEqual(data["stats"]["q_balance"], 1)
            self.assertEqual(data["rounds"][0]["q_balance"], .25)
            self.assertNotIn("warmup", json.dumps(data))

    def test_decode_mixed_and_partial_prefill(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Trace(tmp, run_id="run")
            with t.batch([row("decode", 10, 1), row("mixed", 8, 4)], phase="formal"):
                pass
            t.close()
            data = analyze(load([tmp]), run_id="run")
            requests = {r["id"]: r for r in data["requests"]}
            self.assertEqual(requests["decode"]["decode"], 1)
            self.assertEqual(requests["mixed"]["prefill"], 2)
            self.assertEqual(requests["mixed"]["decode"], 2)
            self.assertTrue(data["validation"]["passed"])
            self.assertIsNone(data["stats"]["mean_fill"])
            self.assertFalse(analyze(load([tmp]), run_id="run", strict_prefill=True)["validation"]["passed"])

    def test_wrong_prefix_mixed_batch_and_bad_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = fixture(tmp, 2)
            bad = copy.deepcopy(records)
            sync = next(r for r in bad if r["event"] == "dp_sync" and r["dp_rank"] == 1)
            sync["counts"] = [9, 9]
            with self.assertRaisesRegex(ValueError, "vectors disagree"):
                analyze(bad, run_id="run", dp_size=2)
            t = Trace(Path(tmp) / "mixed", run_id="other")
            with t.batch([row("formal-0"), row("other-0")], phase="formal"):
                pass
            t.close()
            with self.assertRaisesRegex(ValueError, "share a batch"):
                analyze(load([t.path]), run_id="other", prefix="formal-")

    def test_missing_device_and_sync_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = fixture(tmp, 2)
            without = [r for r in records if not (r["event"] == "dp_sync" and r["dp_rank"] == 1)]
            data = analyze(without, run_id="run", dp_size=2)
            self.assertEqual(data["rounds"], [])
            self.assertTrue(any("sync peer" in s for s in data["validation"]["warnings"]))
            data = analyze([r for r in records if r["event"] != "forward_device"], run_id="run", require_device=True)
            self.assertFalse(data["validation"]["passed"])
            self.assertEqual(data["stats"]["device_chunks"], 0)

    def test_error_propagation_and_snapshot_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Trace(tmp, run_id="run")
            with self.assertRaises(RuntimeError):
                with t.batch([row()], phase="formal"):
                    raise RuntimeError("not logged body")
            t.close()
            data = analyze(load([tmp]), run_id="run")
            self.assertFalse(data["validation"]["passed"])
            self.assertNotIn("not logged body", t.path.read_text())
            bad = load([tmp]); next(r for r in bad if r["event"] == "chunk_end")["requests"][0]["token_end"] = 900
            with self.assertRaisesRegex(ValueError, "snapshots differ"):
                analyze(bad, run_id="run")

    def test_multihost_never_aligns_clocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = analyze(fixture(tmp, 2, ["A", "B"]), run_id="run", dp_size=2)
            self.assertEqual(set(data["scope"]["host_relative_axes"]), {"A", "B"})
            self.assertTrue(any("no cross-host" in s for s in data["validation"]["warnings"]))

    def test_legacy_current_schema_is_explicit_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = fixture(tmp, 2)
            legacy = []
            for r in records:
                if r["phase"] != "formal":
                    continue
                r = copy.deepcopy(r)
                for key in ("schema", "run_id", "host_id", "session", "phase"):
                    r.pop(key)
                r["rank"] = r["dp_rank"]; r["pid"] += r["dp_rank"]
                legacy.append(r)
            with self.assertRaisesRegex(ValueError, "Legacy schema"):
                analyze(legacy, run_id="run")
            with self.assertRaisesRegex(ValueError, "request-prefix"):
                analyze(legacy, legacy_host="one")
            data = analyze(legacy, legacy_host="one", prefix="req-", dp_size=2)
            self.assertEqual(data["stats"]["verified_dp_rounds"], 2)
            self.assertIn("legacy-id-filter", data["scope"]["run_id"])
            p = Path(tmp) / "dup.jsonl"; p.write_text("".join(json.dumps(r) + "\n" for r in legacy + legacy))
            self.assertEqual(len(load([p, p])), len(legacy))

    def test_html_script_safe_and_compile_if_node_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = fixture(tmp)
            for r in records:
                for q in r.get("requests", []):
                    q["request_id"] = "</script><img>" if q["request_id"] == "req-0" else q["request_id"]
            page = render(analyze(records, run_id="run"))
            self.assertNotIn("</script><img>", page)
            scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
            if shutil.which("node"):
                r = subprocess.run(["node", "-e", "new (require('vm').Script)(require('fs').readFileSync(0,'utf8'))"],
                    input=scripts[0], text=True, capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
