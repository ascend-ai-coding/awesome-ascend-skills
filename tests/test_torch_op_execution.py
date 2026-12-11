"""Exercise execution coverage, selective resume and acceptance gates without devices."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

LEAF = Path(__file__).resolve().parents[1] / 'skills/ops/torch-op-validation'
sys.path.insert(0, str(LEAF / 'scripts'))
import check_coverage as coverage
import run_plan as runner
import render_report as report
import export_platform as platform


WORKER = '''import hashlib, json, os, pathlib, sys
request = json.loads(pathlib.Path(os.environ['TORCH_OP_PENDING_FILE']).read_text())
attempt = pathlib.Path(os.environ['TORCH_OP_ATTEMPT_DIR'])
counter = pathlib.Path(sys.argv[1])
count = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(count))
mode = sys.argv[2]
if mode == 'no-receipt': sys.exit(0)
if mode == 'timeout':
    import time
    time.sleep(30)
raw = attempt / 'raw.json'
raw.write_text(json.dumps({'kind': 'CPU control-flow fixture, not ATK or a device test', 'sum': sum([1, 2, 3])}))
for row in request['records']:
    row.update(status='ERROR' if mode == 'transient' and count == 1 else 'COMPLETED',
               exit_code=0, evidence=[dict(path='raw.json', sha256=hashlib.sha256(raw.read_bytes()).hexdigest())],
               numerical_status='FAIL' if mode == 'numeric-fail' else 'NOT_EVALUATED')
pathlib.Path(os.environ['TORCH_OP_RECEIPT_PATH']).write_text(json.dumps(request))
'''


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.plan_file = self.root / 'plan.json'
        self.receipt_file = self.root / 'receipts.json'
        self.raw = self.root / 'raw.log'
        self.raw.write_text('CPU-only synthetic execution fixture')
        self.worker = self.root / 'worker.py'
        self.worker.write_text(WORKER)
        self.counter = self.root / 'invocations.txt'
        self.plan = dict(schema_version=1, id='synthetic-plan', items=[], recipes={
            'operator': dict(argv=[sys.executable, str(self.worker), str(self.counter), 'normal'],
                             preflight=[sys.executable, '-c', 'pass'], timeout_seconds=5,
                             files={'worker.py': coverage.digest(self.worker)})})
        for phase in ('forward', 'backward'):
            for role in ('candidate', 'peer', 'golden'):
                self.plan['items'].append(dict(case_id='sum-1', phase=phase, suite='accuracy',
                    backend='candidate', reference='peer', operator='torch.sum', role=role,
                    device='cpu-fixture-' + role, case_fingerprint='a' * 64, required=True,
                    repeats=2, outputs=['output' if phase == 'forward' else 'input.grad'], recipe_id='operator'))
        self.receipts = dict(schema_version=1, run_id='synthetic-run', records=[])
        self.freeze()
        self.complete()

    def freeze(self):
        self.plan_file.write_text(json.dumps(self.plan))
        self.sha = coverage.digest(self.plan_file)
        self.receipts['plan_sha256'] = self.sha

    def complete(self):
        self.receipts['records'] = [{**item, 'iteration': iteration, 'status': 'COMPLETED', 'exit_code': 0,
            'evidence': [{'path': 'raw.log', 'sha256': coverage.digest(self.raw)}]}
            for item in self.plan['items'] for iteration in range(1, item['repeats'] + 1)]

    def save(self):
        self.receipt_file.write_text(json.dumps(self.receipts))

    def check(self):
        self.save()
        return coverage.check(self.plan_file, self.receipt_file, self.sha, 'synthetic-run')

    def bundle(self):
        self.save()
        return dict(schema_version='1.0', run=dict(id='synthetic-run', standard_id='ascend-operator-precision-2.1',
                    evidence_class='synthetic', metadata={}),
                    results=[{**{field: item[field] for field in (*coverage.RESULT_KEY, 'operator')},
                              'status': 'FAIL', 'detail': 'Synthetic numerical failure; execution completed'}
                             for item in self.plan['items'] if item['role'] == 'candidate'],
                    execution_coverage=dict(plan_file='plan.json', plan_sha256=self.sha, receipts_file='receipts.json'))

    def execute(self, name='execution', resume=False, retries=2):
        self.save()
        return runner.run(self.plan_file, self.sha, self.root / name, 'synthetic-run',
                          self.receipt_file if resume else None, retries)

    def test_complete_receipts_check_every_phase_role_and_iteration(self):
        result = self.check()
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['completed_required_executions'], 12)
        self.assertEqual(result['issues'], [])

    def test_missing_backward_role_is_named_not_hidden_by_total_count(self):
        removed = self.receipts['records'].pop()
        self.receipts['records'].append(copy.deepcopy(self.receipts['records'][0]))
        result = self.check()
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertEqual({row['kind'] for row in result['issues']}, {'missing', 'duplicate'})
        missing = next(row for row in result['issues'] if row['kind'] == 'missing')
        self.assertEqual(missing['operator'], 'torch.sum')
        self.assertEqual((missing['phase'], missing['role'], missing['iteration']),
                         (removed['phase'], removed['role'], removed['iteration']))

    def test_wrong_device_or_role_is_unexpected_and_cannot_fill_the_slot(self):
        for field in ('device', 'role'):
            with self.subTest(field=field):
                self.complete()
                self.receipts['records'][0][field] = 'other'
                self.assertEqual({row['kind'] for row in self.check()['issues']}, {'missing', 'unexpected'})

    def test_wrong_operator_or_case_fingerprint_is_blocked(self):
        for field, value in [('operator', 'torch.add'), ('case_fingerprint', 'b' * 64)]:
            with self.subTest(field=field):
                self.complete()
                self.receipts['records'][0][field] = value
                self.assertEqual(self.check()['issues'][0]['kind'], 'mismatch')

    def test_unfinished_and_nonzero_exit_codes_are_not_completion(self):
        for state in coverage.STATES - {'COMPLETED'}:
            with self.subTest(state=state):
                self.complete()
                self.receipts['records'][0]['status'] = state
                self.assertEqual(self.check()['completed_required_executions'], 11)
        self.complete()
        self.receipts['records'][0]['exit_code'] = 1
        self.assertEqual(self.check()['issues'][0]['kind'], 'unfinished')

    def test_missing_extra_and_empty_outputs_block_completion(self):
        for names in ([], ['output', 'extra'], ['different']):
            with self.subTest(names=names):
                self.complete()
                self.receipts['records'][0]['outputs'] = names
                self.assertEqual(self.check()['issues'][0]['kind'], 'outputs')

    def test_missing_changed_or_absent_evidence_blocks_completion(self):
        for evidence in ([], [{'path': 'missing.log', 'sha256': '0' * 64}],
                         [{'path': 'raw.log', 'sha256': '0' * 64}]):
            with self.subTest(evidence=evidence):
                self.complete()
                self.receipts['records'][0]['evidence'] = evidence
                self.assertEqual(self.check()['issues'][0]['kind'], 'evidence')

    def test_plan_and_receipts_are_bound_by_hash_and_run_id(self):
        self.receipts['plan_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'not bound'):
            self.check()
        self.receipts['plan_sha256'] = self.sha
        self.receipts['run_id'] = 'old-run'
        with self.assertRaisesRegex(ValueError, 'run_id'):
            self.check()
        self.receipts['run_id'] = 'synthetic-run'
        self.plan_file.write_text(self.plan_file.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            self.check()

    def test_empty_duplicate_or_no_required_plan_is_rejected(self):
        original = copy.deepcopy(self.plan)
        for items in ([], original['items'] + [original['items'][0]],
                      [{**item, 'required': False, 'optional_reason': 'explicit test fixture'} for item in original['items']]):
            with self.subTest(length=len(items)):
                self.plan['items'] = items
                self.freeze()
                with self.assertRaises(ValueError):
                    self.check()

    def test_optional_items_are_explicit_and_do_not_waive_required_items(self):
        self.plan['items'][0]['required'] = False
        self.plan['items'][0]['optional_reason'] = 'Optional diagnostic execution, not a required standard case'
        self.freeze()
        self.receipts['records'] = [r for r in self.receipts['records'] if coverage.identity(r) != coverage.identity(self.plan['items'][0])]
        result = self.check()
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(len(result['issues']), 2)
        self.receipts['records'].pop()
        self.assertEqual(self.check()['status'], 'BLOCKED')

    def test_formal_pass_without_plan_is_rejected_in_each_supported_location(self):
        for location in ('run', 'result', 'scope', 'leaf'):
            with self.subTest(location=location):
                bundle = self.bundle()
                bundle.pop('execution_coverage')
                if location == 'run':
                    bundle['run']['metadata']['standard_acceptance'] = {'operators': {'torch.sum': {'status': 'PASS'}}}
                elif location == 'result':
                    bundle['results'][0]['metadata'] = {'standard_acceptance': 'PASS'}
                elif location == 'scope':
                    bundle['results'][0].update(status='PASS', metadata={'assessment_scope': 'operator_acceptance'})
                else:
                    example = json.loads((LEAF / 'assets/report-example.json').read_text())
                    bundle['precision_comparisons'] = example['precision_comparisons']
                    bundle['precision_comparisons'][0]['standard21']['formal_status'] = 'PASS'
                with self.assertRaisesRegex(ValueError, 'formal PASS requires'):
                    report.validate(bundle, self.root)

    def test_coverage_pass_cannot_promote_synthetic_formal_acceptance(self):
        bundle = self.bundle()
        bundle['run']['metadata']['standard_acceptance'] = {'status': 'PASS'}
        with self.assertRaisesRegex(ValueError, 'hardware records'):
            report.validate(bundle, self.root)
        bundle['run']['evidence_class'] = 'hardware'
        self.assertEqual(report.validate_with_coverage(bundle, self.root)[2]['status'], 'PASS')

    def test_missing_and_unexpected_result_rows_block_even_with_full_receipts(self):
        bundle = self.bundle()
        bundle['results'].pop()
        self.assertEqual(report.validate_with_coverage(bundle, self.root)[2]['issues'][0]['kind'], 'result')
        bundle = self.bundle()
        bundle['results'].append({**bundle['results'][0], 'case_id': 'not-planned'})
        self.assertEqual(report.validate_with_coverage(bundle, self.root)[2]['issues'][0]['kind'], 'unexpected_result')

    def test_report_retains_numeric_failure_but_lists_missing_execution(self):
        self.receipts['records'].pop()
        source = self.root / 'bundle.json'
        source.write_text(json.dumps(self.bundle()))
        result = subprocess.run([sys.executable, str(LEAF / 'scripts/render_report.py'), str(source),
                                 '--out', str(self.root / 'report')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        summary = json.loads((self.root / 'report/summary.json').read_text())
        self.assertEqual(summary['execution_coverage']['status'], 'BLOCKED')
        self.assertEqual(summary['status_counts']['FAIL'], 2)
        self.assertTrue((self.root / 'report/coverage.csv').exists())
        self.assertIn('BLOCKED', (self.root / 'report/report.html').read_text())

    def test_allure_carries_coverage_and_does_not_show_incomplete_hardware_green(self):
        self.receipts['records'].pop()
        bundle = self.bundle()
        bundle['run']['evidence_class'] = 'hardware'
        bundle['results'][0]['status'] = 'PASS'
        source = self.root / 'bundle.json'
        source.write_text(json.dumps(bundle))
        platform.export_allure(source, self.root / 'allure')
        results = [json.loads(path.read_text()) for path in (self.root / 'allure').glob('*-result.json')]
        self.assertIn('broken', [row['status'] for row in results])
        attachment = json.loads(next((self.root / 'allure').glob('*-attachment.json')).read_text())
        self.assertEqual(attachment['execution_coverage']['status'], 'BLOCKED')

    def test_first_run_executes_all_slots_and_groups_roles_in_one_command(self):
        result = self.execute()
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['completed_required_executions'], 12)
        self.assertEqual(self.counter.read_text(), '1')

    def test_resume_executes_only_missing_slots_and_keeps_existing_evidence(self):
        removed = self.receipts['records'].pop()
        result = self.execute(resume=True)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(self.counter.read_text(), '1')
        pending = json.loads(next((self.root / 'execution/attempts').glob('*/pending.json')).read_text())
        self.assertEqual(len(pending['records']), 1)
        self.assertEqual(runner.slot(pending['records'][0]), runner.slot(removed))
        self.assertEqual(self.receipt_file.read_text(), json.dumps(self.receipts))

    def test_complete_resume_runs_no_commands(self):
        self.assertEqual(self.execute(resume=True)['status'], 'PASS')
        self.assertFalse(self.counter.exists())
        self.assertEqual(json.loads((self.root / 'execution/attempts.json').read_text()), [])

    def test_transient_execution_error_is_automatically_retried(self):
        self.plan['recipes']['operator']['argv'][-1] = 'transient'
        self.freeze()
        self.assertEqual(self.execute()['status'], 'PASS')
        self.assertEqual(self.counter.read_text(), '2')
        self.assertEqual(len(json.loads((self.root / 'execution/attempts.json').read_text())), 2)

    def test_missing_receipt_is_not_success_and_same_failure_stops(self):
        self.plan['recipes']['operator']['argv'][-1] = 'no-receipt'
        self.freeze()
        result = self.execute()
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertEqual(self.counter.read_text(), '2')

    def test_numerical_failure_is_complete_and_never_retried_to_pass(self):
        self.plan['recipes']['operator']['argv'][-1] = 'numeric-fail'
        self.freeze()
        self.assertEqual(self.execute()['status'], 'PASS')
        self.assertEqual(self.counter.read_text(), '1')
        records = json.loads((self.root / 'execution/execution-receipts.json').read_text())['records']
        self.assertTrue(all(row['numerical_status'] == 'FAIL' for row in records))

    def test_failed_preflight_does_not_launch_or_retry_workload(self):
        self.plan['recipes']['operator']['preflight'] = [sys.executable, '-c', 'raise SystemExit(3)']
        self.freeze()
        self.assertEqual(self.execute()['status'], 'BLOCKED')
        self.assertFalse(self.counter.exists())
        attempts = json.loads((self.root / 'execution/attempts.json').read_text())
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]['preflight_exit_code'], 3)

    def test_frozen_recipe_change_prevents_workload_execution(self):
        self.worker.write_text(WORKER + '\n')
        with self.assertRaisesRegex(ValueError, 'recipe file SHA256 mismatch'):
            self.execute()
        self.assertFalse(self.counter.exists())

    def test_duplicate_receipts_are_replaced_by_one_fresh_execution_not_silently_deduplicated(self):
        duplicate = copy.deepcopy(self.receipts['records'][0])
        self.receipts['records'].append(duplicate)
        result = self.execute(resume=True)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(self.counter.read_text(), '1')
        initial = json.loads((self.root / 'execution/initial-receipts.json').read_text())
        final = json.loads((self.root / 'execution/execution-receipts.json').read_text())
        self.assertEqual(len(initial['records']), 13)
        self.assertEqual(len(final['records']), 12)

    def test_public_demo_is_executable_and_complete_resume_launches_nothing(self):
        plan = LEAF / 'assets/execution-demo/plan.json'
        first, second = self.root / 'demo-first', self.root / 'demo-resumed'
        for output, receipts in ((first, []), (second, ['--receipts', str(first / 'execution-receipts.json')])):
            done = subprocess.run([sys.executable, str(LEAF / 'scripts/run_plan.py'), str(plan),
                                   '--plan-sha256', coverage.digest(plan), '--run-id', 'execution-demo',
                                   '--out', str(output), *receipts], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(json.loads((first / 'attempts.json').read_text())), 1)
        self.assertEqual(json.loads((second / 'attempts.json').read_text()), [])

    def test_command_timeout_is_incomplete_and_leaves_an_attempt_log(self):
        self.plan['recipes']['operator'].update(timeout_seconds=1)
        self.plan['recipes']['operator']['argv'][-1] = 'timeout'
        self.freeze()
        self.assertEqual(self.execute(retries=0)['status'], 'BLOCKED')
        records = json.loads((self.root / 'execution/execution-receipts.json').read_text())['records']
        self.assertTrue(all(row['status'] == 'TIMEOUT' for row in records))


if __name__ == '__main__':
    unittest.main()
