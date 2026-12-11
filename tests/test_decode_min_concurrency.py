import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1] / "skills/inference/decode-min-concurrency"


class DecodeMinConcurrencyTest(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, str(SKILL / "scripts/calculate.py"), *args],
            capture_output=True,
            text=True,
        )

    def calculate(self, *args):
        process = self.invoke(*args)
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads(process.stdout)

    def test_defaults_match_documentation_and_reference_results(self):
        text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
        template = text.split("```text\n", 1)[1].split("\n```", 1)[0]
        entries = re.findall(r"^(\w+)=(\d+)\s+# .+$", template, re.MULTILINE)
        response = self.calculate()
        self.assertEqual(len(entries), 11)
        self.assertEqual(dict((key, int(value)) for key, value in entries), response["params"])
        self.assertCountEqual(response["defaulted"], response["params"])
        result = response["results"]
        self.assertAlmostEqual(result["c_D_min"], 311.111111111)
        self.assertEqual(result["c_D_integer"], 312)
        self.assertEqual(result["c_max"], 1720)
        self.assertEqual(result["actual_S"], 2000)

    def test_capacity_below_at_and_above_requirement(self):
        for blocks, capacity, fits in [(500, 250, False), (800, 400, True), (1000, 500, True)]:
            with self.subTest(blocks=blocks):
                result = self.calculate(
                    "--L_out", "4096", "--T_limit_ms", "30", "--dp_D", "32",
                    "--num_blocks_D", str(blocks),
                )["results"]
                self.assertEqual(result["c_D_min"], 400)
                self.assertEqual(result["c_max"], capacity)
                self.assertEqual(result["capacity_ok"], fits)
                self.assertEqual(result["integer_capacity_ok"], fits)

    def test_fractional_capacity_can_fit_theory_without_fitting_integer(self):
        result = self.calculate("--dp_D", "1", "--num_blocks_D", "12450")["results"]
        self.assertTrue(result["capacity_ok"])
        self.assertFalse(result["integer_capacity_ok"])

    def test_more_d_instances_scale_system_not_per_instance(self):
        base = self.calculate()["results"]
        response = self.calculate("--N_D", "2")
        self.assertNotIn("N_D", response["defaulted"])
        result = response["results"]
        self.assertEqual(result["c_D_min"], base["c_D_min"])
        self.assertEqual(result["RPS"], 2 * base["RPS"])

    def test_nonpositive_denominator_has_no_finite_solution(self):
        for target in ("3125", "3200"):
            with self.subTest(target=target):
                result = self.calculate("--S", target)["results"]
                self.assertFalse(result["denominator_valid"])
                self.assertNotIn("c_D_min", result)
                self.assertEqual(result["c_max"], 1720)

    def test_invalid_inputs_return_argparse_error(self):
        for flag, value in [("--dp_D", "1.5"), ("--L_in", "0"), ("--S", "NaN"), ("--S", "-1")]:
            with self.subTest(flag=flag, value=value):
                process = self.invoke(flag, value)
                self.assertEqual(process.returncode, 2)
                self.assertIn(flag, process.stderr)