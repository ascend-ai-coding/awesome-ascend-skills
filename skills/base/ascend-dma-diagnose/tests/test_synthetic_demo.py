"""Only invented inputs enter the public demo; no capture is used as an oracle."""
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

SKILL=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(SKILL/'scripts'),str(SKILL/'tests')]
from make_synthetic_demo import build
from dmalib import replay,campaign,benchmark,execution

class SyntheticDemoTests(unittest.TestCase):
    def test_checked_in_example_is_deterministic_and_declares_no_real_origin(self):
        data=json.loads((SKILL/'examples/synthetic-demo.json').read_text())
        self.assertEqual(data,build())
        self.assertEqual(data['format'],'ascend-dma-synthetic-v1')
        self.assertEqual(data['data_origin'],'synthetic')
        top=data['topology'];self.assertFalse(top['provenance']['real_machine_derived'])
        self.assertEqual(top['cpu']['vendor'],'FICTIONAL')
        self.assertFalse(top['io_mapping'])
        self.assertTrue(all(bdf.startswith('fefe:') for bdf in top['devices']))
        self.assertTrue(all(not row['mapping_verified'] for row in top['npu_devices']))

    def test_replay_preserves_synthetic_labels_and_never_claims_hardware_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            top,rows=replay.replay(SKILL/'examples/synthetic-demo.json',out)
            self.assertEqual(top['provenance']['data_origin'],'synthetic')
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(row['measurement_kind'],'synthetic_fixture')
                self.assertEqual(row['status'],'synthetic')
                self.assertIs(row['summary']['verified'],False)
                self.assertIs(row['summary']['hardware_verified'],False)
                self.assertIs(row['summary']['arithmetic_verified'],True)
                raw=[json.loads(line) for line in (out/row['raw_path']).read_text().splitlines()]
                _,summary=replay.validate_synthetic_records(raw)
                self.assertEqual(summary,row['summary'])
                receipt=json.loads((out/row['receipt_path']).read_text())
                self.assertIs(receipt['hardware_verified'],False)

    def test_public_replay_report_keeps_demo_values_out_of_hardware_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            replay.replay(SKILL/'examples/synthetic-demo.json',out)
            campaign.render_run(out)
            loaded=campaign.load_results(out)
            self.assertTrue(all(row['status']=='synthetic' and row['measurement_kind']=='synthetic_fixture' for row in loaded))
            analysis=json.loads((out/'analysis.json').read_text())
            self.assertEqual(analysis['coverage']['complete'],0)
            self.assertFalse(analysis['findings']);self.assertFalse(analysis['hypotheses'])
            with (out/'bandwidth.csv').open() as source:rows=list(csv.DictReader(source))
            self.assertTrue(rows)
            self.assertTrue(all(row['validated']=='False' and row['arithmetic_verified']=='True' for row in rows))
            self.assertTrue(all(row['card_GBs'] and row['measurement_kind']=='synthetic_fixture' for row in rows))
            metadata=json.loads((out/'report-metadata.json').read_text())
            self.assertEqual(metadata['data_origin'],'synthetic')
            html=(out/'report.html').read_text()
            self.assertIn('全虚构合成示例',html)
            self.assertNotIn('历史数据脱敏重放',html)
            for svg in out.rglob('*.svg'):
                text=svg.read_text()
                self.assertIn('data-origin="synthetic"',text,svg.name)
                self.assertIn('SYNTHETIC',text,svg.name)
                self.assertIn('data-fixture-kind="SYNTHETIC_FIXTURE"',text,svg.name)
                self.assertIn('合成示例（非实测）',text,svg.name)
                self.assertNotIn('data-evidence-kind="measured"',text,svg.name)

    def test_demo_is_rejected_before_any_hardware_executor_or_output_creation(self):
        data=build();top=data['topology'];case=data['cases'][0]['case']
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'must-not-be-created'
            with self.assertRaisesRegex(ValueError,'Synthetic'):
                execution.CaseRunner(out,top)
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(benchmark.UnsupportedError,'Synthetic'):
                benchmark.run_case(case,top,out/'raw.jsonl')
            self.assertFalse(out.exists())

    def test_private_legacy_importer_remains_available_using_only_invented_unit_records(self):
        # Build an in-memory legacy protocol fixture, never a public hardware
        # result. These numbers come only from the handwritten demo generator.
        item=build()['cases'][0];case,summary=replay.validate_synthetic(item)
        summary=copy.deepcopy(summary);summary.update(verified=True)
        summary.pop('measurement_kind');summary.pop('hardware_verified');summary.pop('arithmetic_verified')
        samples=copy.deepcopy(item['samples'])
        for row in samples:row.pop('measurement_kind')
        records=[dict(type='run_meta',case=case),dict(type='worker_meta',rank=0,torch='unit-fixture')]
        records+=samples+[dict(type='verified',rank=0,verified=True),summary]
        returned,checked=replay.validate_legacy(records)
        self.assertEqual(returned['cards'],case['cards'])
        self.assertAlmostEqual(checked['total_GBs'],summary['total_GBs'])
        records[0]['data_origin']='synthetic'
        with self.assertRaises(ValueError):replay.validate_legacy(records)

    def test_arithmetic_and_origin_tampering_are_rejected(self):
        first=build()['cases'][0]
        for field in ('bytes','GBs','wall_s'):
            item=copy.deepcopy(first);item['samples'][0][field]+=1
            with self.subTest(field=field),self.assertRaises(ValueError):replay.validate_synthetic(item)
        item=copy.deepcopy(first);item['samples'][0]['measurement_kind']='hardware'
        with self.assertRaises(ValueError):replay.validate_synthetic(item)

if __name__=='__main__':unittest.main()
