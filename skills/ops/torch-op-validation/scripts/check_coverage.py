#!/usr/bin/env python3
"""Reconcile a frozen execution plan with per-call receipts; no device dependencies."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

RESULT_KEY = ('case_id', 'phase', 'suite', 'backend', 'reference')
ITEM_KEY = (*RESULT_KEY, 'role', 'device')
SUITES = {'function', 'accuracy', 'memory', 'performance', 'determinism'}
STATES = {'COMPLETED', 'ERROR', 'TIMEOUT', 'BLOCKED', 'NOT_RUN', 'UNSUPPORTED', 'NOT_APPLICABLE'}
PENDING_RESULTS = {'ERROR', 'TIMEOUT', 'BLOCKED', 'NOT_RUN', 'UNSUPPORTED', 'NOT_APPLICABLE'}


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def read_json(path):
    def invalid(value):
        raise ValueError('nonfinite JSON value: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'),
                      object_pairs_hook=unique_keys, parse_constant=invalid)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def sha(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('SHA256 must contain 64 lowercase hexadecimal characters')
    return value


def text(value, label, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()) or '\0' in value:
        raise ValueError(label + ' must be a string' + ('' if empty else ' with nonblank content'))
    return value


def positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(label + ' must be a positive integer')
    return value


def local_path(root, value):
    root = Path(root).resolve()
    text(value, 'file path')
    if any(part in {'', '.', '..'} for part in value.split('/')) or any(c in value for c in '\\:'):
        raise ValueError('file path must be a safe relative POSIX path')
    path = (root / value).resolve()
    if root not in path.parents:
        raise ValueError('file path resolves outside the record directory')
    return path


def identity(row):
    if not isinstance(row, dict):
        raise ValueError('plan items and receipts must be objects')
    for field in (*ITEM_KEY, 'operator', 'device'):
        text(row.get(field), field, empty=field == 'reference')
    if row['suite'] not in SUITES:
        raise ValueError('unknown suite')
    sha(row.get('case_fingerprint'))
    return tuple(row[field] for field in ITEM_KEY)


def output_names(value, allow_empty=False):
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ValueError('outputs must be a nonempty list of leaf names')
    for name in value:
        text(name, 'output name')
    if len(set(value)) != len(value):
        raise ValueError('duplicate output leaf name')
    return set(value)


def check(plan_path, receipts_path, expected_sha256, run_id=None):
    plan_path, receipts_path = Path(plan_path).resolve(), Path(receipts_path).resolve()
    expected_sha256 = sha(expected_sha256)
    if digest(plan_path) != expected_sha256:
        raise ValueError('frozen plan SHA256 mismatch')
    plan, receipts = read_json(plan_path), read_json(receipts_path)
    if not isinstance(plan, dict) or plan.get('schema_version') != 1:
        raise ValueError('plan schema_version must be 1')
    if not isinstance(receipts, dict) or receipts.get('schema_version') != 1:
        raise ValueError('receipts schema_version must be 1')
    text(plan.get('id'), 'plan.id')
    text(receipts.get('run_id'), 'receipts.run_id')
    if run_id is not None and receipts['run_id'] != run_id:
        raise ValueError('receipt run_id does not match bundle run.id')
    if receipts.get('plan_sha256') != expected_sha256:
        raise ValueError('receipts are not bound to the frozen plan SHA256')
    items, records = plan.get('items'), receipts.get('records')
    if not isinstance(items, list) or not items or not isinstance(records, list):
        raise ValueError('plan.items must be nonempty and receipts.records must be an array')
    planned = {}
    for item in items:
        key = identity(item)
        if key in planned:
            raise ValueError('duplicate plan item: ' + repr(key))
        positive_int(item.get('repeats'), 'repeats')
        if type(item.get('required')) is not bool:
            raise ValueError('required must be an explicit boolean')
        if not item['required']:
            text(item.get('optional_reason'), 'optional_reason')
        output_names(item.get('outputs'))
        planned[key] = item
    if not any(item['required'] for item in items):
        raise ValueError('plan must contain at least one required item')

    issues, seen, completed, hashes = [], Counter(), set(), {}

    def issue(kind, key, iteration, detail, required=True, operator=None):
        issues.append(dict(zip(ITEM_KEY, key), kind=kind, iteration=iteration,
                           operator=operator or planned.get(key, {}).get('operator', ''),
                           detail=detail, required=required))

    for record in records:
        key = identity(record)
        iteration = positive_int(record.get('iteration'), 'iteration')
        state = record.get('status')
        if state not in STATES:
            raise ValueError('unknown receipt status')
        slot = (key, iteration)
        seen[slot] += 1
        if seen[slot] > 1:
            issue('duplicate', key, iteration, 'More than one receipt for this execution slot')
        item = planned.get(key)
        if item is None or iteration > item['repeats']:
            issue('unexpected', key, iteration, 'Execution slot is not in the frozen plan', operator=record['operator'])
            continue
        required = item['required']
        mismatched = [field for field in ('operator', 'device', 'case_fingerprint')
                      if record[field] != item[field]]
        if mismatched:
            issue('mismatch', key, iteration, 'Different ' + ', '.join(mismatched), required)
            continue
        if state != 'COMPLETED' or type(record.get('exit_code')) is not int or record['exit_code'] != 0:
            issue('unfinished', key, iteration, 'status=' + state + '; exit_code=' + str(record.get('exit_code')), required)
            continue
        actual = output_names(record.get('outputs'), allow_empty=True)
        if actual != set(item['outputs']):
            issue('outputs', key, iteration, 'Missing=' + repr(sorted(set(item['outputs']) - actual))
                  + '; unexpected=' + repr(sorted(actual - set(item['outputs']))), required)
            continue
        evidence = record.get('evidence')
        valid = isinstance(evidence, list) and bool(evidence)
        if valid:
            for entry in evidence:
                if not isinstance(entry, dict):
                    raise ValueError('evidence entries must be objects with path and sha256')
                path = local_path(receipts_path.parent, entry.get('path'))
                expected = sha(entry.get('sha256'))
                if not path.is_file():
                    valid = False
                    break
                if path not in hashes:
                    hashes[path] = digest(path)
                if hashes[path] != expected:
                    valid = False
                    break
        if not valid:
            issue('evidence', key, iteration, 'Missing or mismatched execution evidence', required)
            continue
        completed.add(slot)

    for key, item in planned.items():
        for iteration in range(1, item['repeats'] + 1):
            if (key, iteration) not in seen:
                issue('missing', key, iteration, 'No execution receipt', item['required'])
    return {
        'schema_version': 1, 'plan_id': plan['id'], 'plan_sha256': expected_sha256,
        'run_id': receipts['run_id'],
        'status': 'BLOCKED' if any(row['required'] for row in issues) else 'PASS',
        'required_executions': sum(item['repeats'] for item in items if item['required']),
        'completed_required_executions': sum(planned[key]['required'] for key, _ in completed),
        'receipt_count': len(records), 'issues': issues,
        'scope': 'Execution coverage only; not numerical accuracy or full standard 2.1 acceptance.',
    }


def from_bundle(bundle, root):
    binding = bundle.get('execution_coverage')
    if binding is None:
        return {'status': 'NOT_CHECKED', 'issues': [], 'scope': 'No frozen plan and receipts supplied.'}
    if not isinstance(binding, dict):
        raise ValueError('execution_coverage must be an object')
    coverage = check(local_path(root, binding.get('plan_file')),
                     local_path(root, binding.get('receipts_file')),
                     binding.get('plan_sha256'), bundle['run']['id'])
    plan = read_json(local_path(root, binding['plan_file']))
    actual = {tuple(row.get(field) for field in RESULT_KEY): row for row in bundle['results']}
    checked = set()
    for item in plan['items']:
        key = tuple(item[field] for field in RESULT_KEY)
        if not item['required'] or key in checked:
            continue
        checked.add(key)
        row = actual.get(key)
        detail = ('Required result row is missing' if row is None else
                  'Result operator differs from plan' if row['operator'] != item['operator'] else
                  'Result is not complete: ' + row['status'] if row['status'] in PENDING_RESULTS else None)
        if detail:
            coverage['issues'].append(dict(zip(ITEM_KEY, (*key, item['role'], item['device'])),
                                           operator=item['operator'], kind='result', iteration=None, detail=detail, required=True))
    expected = {tuple(item[field] for field in RESULT_KEY) for item in plan['items']}
    for key, row in actual.items():
        if key not in expected:
            coverage['issues'].append(dict(zip(ITEM_KEY, (*key, '', '')),
                                           operator=row['operator'],
                                           kind='unexpected_result', iteration=None,
                                           detail='Result row is not in the frozen plan', required=True))
    if any(row['required'] for row in coverage['issues']):
        coverage['status'] = 'BLOCKED'
    return coverage


def require_coverage_for_formal_pass(bundle, coverage):
    def claims_pass(value):
        if value == 'PASS':
            return True
        if isinstance(value, dict):
            return any((k in {'status', 'formal_status'} and v == 'PASS') or
                       (isinstance(v, (dict, list)) and claims_pass(v)) for k, v in value.items())
        return isinstance(value, list) and any(claims_pass(v) for v in value)
    claimed = claims_pass(bundle['run'].get('metadata', {}).get('standard_acceptance'))
    claimed = claimed or any(
        claims_pass(row.get('metadata', {}).get('standard_acceptance')) or
        row.get('metadata', {}).get('formal_status') == 'PASS' or
        (row.get('metadata', {}).get('assessment_scope') in {'operator_acceptance', 'formal_acceptance'} and row['status'] == 'PASS')
        for row in bundle['results'])
    claimed = claimed or any(row['standard21'].get('formal_status') == 'PASS'
                             for row in bundle.get('precision_comparisons', []))
    if claimed and (coverage['status'] != 'PASS' or bundle['run']['evidence_class'] != 'hardware'):
        raise ValueError('formal PASS requires hardware records and a passing execution coverage check')


def write_report(output, coverage, *, create=True):
    if create:
        output.mkdir(parents=True, exist_ok=False)
    (output / 'coverage.json').write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (output / 'coverage.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=(*ITEM_KEY, 'operator', 'iteration', 'kind', 'required', 'detail'))
        writer.writeheader()
        for row in coverage['issues']:
            # Keep spreadsheet consumers from evaluating case IDs or other text.
            writer.writerow({key: "'" + value if isinstance(value, str) and
                             (value.startswith(("'", '\t', '\r', '\n')) or value.lstrip().startswith(('=', '+', '-', '@')))
                             else value for key, value in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--receipts', required=True, type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    try:
        coverage = check(args.plan, args.receipts, args.plan_sha256)
        write_report(args.out, coverage)
    except (ValueError, OSError, TypeError) as error:
        parser.exit(2, f'coverage: {error}\n')
    print('Execution coverage:', coverage['status'])
    return 0 if coverage['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
