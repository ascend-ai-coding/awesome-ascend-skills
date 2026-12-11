#!/usr/bin/env python3
"""Run verified recipes for missing execution slots and resume from prior receipts."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import check_coverage as coverage


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def slot(row):
    return tuple(row[field] for field in coverage.ITEM_KEY), row['iteration']


def argv(value):
    if not isinstance(value, list) or not value:
        raise ValueError('recipe commands must be nonempty argv arrays')
    return [coverage.text(arg, 'command argument', empty=index > 0) for index, arg in enumerate(value)]


def relocate(records, source_root, output, prefix):
    """Copy only explicitly referenced evidence, retaining its recorded digest."""
    result = json.loads(json.dumps(records))
    for record in result:
        for entry in record.get('evidence', []):
            original = coverage.local_path(source_root, entry['path'])
            relative = (Path(prefix) / entry['path']).as_posix()
            target = coverage.local_path(output, relative)
            if original.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                if original != target:
                    shutil.copyfile(original, target)
            entry['path'] = relative
    return result


def launch(command, cwd, env, log, timeout):
    with log.open('wb') as stream:
        try:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                return process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as interrupted:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                if isinstance(interrupted, KeyboardInterrupt):
                    raise
                return None
        except OSError as error:
            stream.write(str(error).encode())
            return 127


def run(plan_path, expected_sha256, output, run_id, receipts_path=None, max_retries=2):
    plan_path, output = Path(plan_path).resolve(strict=True), Path(output).resolve()
    coverage.text(run_id, 'run_id')
    if type(max_retries) is not int or not 0 <= max_retries <= 2:
        raise ValueError('max_retries must be between 0 and 2')
    if coverage.digest(plan_path) != coverage.sha(expected_sha256):
        raise ValueError('frozen plan SHA256 mismatch')
    plan = coverage.read_json(plan_path)
    if not isinstance(plan, dict):
        raise ValueError('plan must be an object')
    recipes = plan.get('recipes')
    if not isinstance(recipes, dict) or not recipes:
        raise ValueError('run_plan requires verified recipes in the frozen plan')
    for recipe in recipes.values():
        if not isinstance(recipe, dict):
            raise ValueError('recipe must be an object')
        argv(recipe.get('argv'))
        argv(recipe.get('preflight'))
        coverage.positive_int(recipe.get('timeout_seconds'), 'timeout_seconds')
        if not isinstance(recipe.get('files'), dict):
            raise ValueError('recipe.files must map frozen relative paths to SHA256 digests')
        for path, expected in recipe['files'].items():
            coverage.local_path(plan_path.parent, path)
            coverage.sha(expected)
    for item in plan.get('items', []):
        if item.get('recipe_id') not in recipes:
            raise ValueError('each plan item must reference an existing recipe_id')

    initial = (coverage.read_json(receipts_path) if receipts_path else
               dict(schema_version=1, run_id=run_id, plan_sha256=expected_sha256, records=[]))
    # Validate the full contract before running any user-provided command.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        probe = Path(receipts_path).resolve() if receipts_path else Path(directory) / 'receipts.json'
        if receipts_path is None:
            save(probe, initial)
        coverage.check(plan_path, probe, expected_sha256, run_id)
    output.mkdir(parents=True, exist_ok=False)
    source_root = Path(receipts_path).resolve().parent if receipts_path else output
    save(output / 'initial-receipts.json', initial)
    current = {**initial, 'records': relocate(initial['records'], source_root, output, 'imported')}
    target = output / 'execution-receipts.json'
    save(target, current)
    planned = {coverage.identity(item): item for item in plan['items']}
    attempts, stop = [], False
    save(output / 'attempts.json', attempts)
    previous_failures = {}
    for round_index in range(max_retries + 1):
        checked = coverage.check(plan_path, target, expected_sha256, run_id)
        if checked['status'] == 'PASS':
            break
        groups = {}
        for issue in checked['issues']:
            key = tuple(issue[field] for field in coverage.ITEM_KEY)
            item = planned.get(key)
            iteration = issue['iteration']
            if not issue['required'] or item is None or iteration is None or iteration > item['repeats']:
                continue
            group = groups.setdefault(item['recipe_id'], {})
            group[(key, iteration)] = item
        if not groups:
            break
        for recipe_id, pending in groups.items():
            # Every attempt is separate; numeric failures remain COMPLETED and are not retried here.
            attempt = output / 'attempts' / f'round-{round_index + 1}-job-{len(attempts) + 1}'
            attempt.mkdir(parents=True)
            recipe = recipes[recipe_id]
            for path, expected in recipe['files'].items():
                if coverage.digest(coverage.local_path(plan_path.parent, path)) != expected:
                    raise ValueError('frozen recipe file SHA256 mismatch: ' + path)
            request = dict(schema_version=1, run_id=run_id, plan_sha256=expected_sha256,
                           records=[{**item, 'iteration': iteration} for (_, iteration), item in pending.items()])
            save(attempt / 'pending.json', request)
            env = dict(os.environ, TORCH_OP_PENDING_FILE=str(attempt / 'pending.json'),
                       TORCH_OP_RECEIPT_PATH=str(attempt / 'receipt.json'),
                       TORCH_OP_ATTEMPT_DIR=str(attempt), TORCH_OP_PLAN_SHA256=expected_sha256,
                       TORCH_OP_RUN_ID=run_id)
            started = time.time()
            preflight = launch(argv(recipe['preflight']), plan_path.parent, env,
                               attempt / 'preflight.log', 60)
            code, records, error = None, [], None
            if preflight == 0:
                code = launch(argv(recipe['argv']), plan_path.parent, env,
                              attempt / 'console.log', recipe['timeout_seconds'])
                if code == 0:
                    try:
                        emitted = coverage.read_json(attempt / 'receipt.json')
                        if (emitted.get('schema_version') != 1 or emitted.get('run_id') != run_id or
                                emitted.get('plan_sha256') != expected_sha256):
                            raise ValueError('recipe receipt identity differs from request')
                        records = emitted['records']
                        for record in records:
                            coverage.identity(record)
                            coverage.positive_int(record.get('iteration'), 'iteration')
                        emitted_slots = [slot(record) for record in records]
                        if set(emitted_slots) != set(pending) or len(emitted_slots) != len(pending):
                            raise ValueError('recipe must return exactly the requested execution slots')
                        # Validate statuses, outputs, hashes and paths before importing evidence.
                        coverage.check(plan_path, attempt / 'receipt.json', expected_sha256, run_id)
                        records = relocate(records, attempt, output, attempt.relative_to(output).as_posix() + '/evidence')
                    except (ValueError, OSError, KeyError, TypeError) as failure:
                        error, records = str(failure), []
            else:
                stop = True  # A busy device or failed setup must not be bypassed by retries.
            if not records:
                log = attempt / ('preflight.log' if preflight != 0 else 'console.log')
                records = [{**{field: item[field] for field in (*coverage.ITEM_KEY, 'operator', 'case_fingerprint')},
                            'iteration': iteration, 'status': 'BLOCKED' if preflight != 0 else 'TIMEOUT' if code is None else 'ERROR',
                            'exit_code': code, 'outputs': [],
                            'evidence': [{'path': log.relative_to(output).as_posix(), 'sha256': coverage.digest(log)}]}
                           for (_, iteration), item in pending.items()]
            current['records'] = [record for record in current['records'] if slot(record) not in pending] + records
            save(target, current)
            receipt = dict(recipe_id=recipe_id, requested_executions=len(pending), round=round_index + 1,
                           preflight_exit_code=preflight, exit_code=code, error=error,
                           started_at_seconds=started, finished_at_seconds=time.time(),
                           directory=attempt.relative_to(output).as_posix(), argv=recipe['argv'])
            attempts.append(receipt)
            save(output / 'attempts.json', attempts)
            # Repeated identical execution failures stop this run instead of looping to a lucky result.
            now = coverage.check(plan_path, target, expected_sha256, run_id)
            failures = [(issue['kind'], issue['detail']) for issue in now['issues']
                        if (tuple(issue[field] for field in coverage.ITEM_KEY), issue['iteration']) in pending]
            signature = json.dumps(failures, sort_keys=True)
            group_key = recipe_id
            if failures and previous_failures.get(group_key) == signature:
                stop = True
            previous_failures[group_key] = signature
            if stop:
                break
        if stop:
            break
    checked = coverage.check(plan_path, target, expected_sha256, run_id)
    coverage.write_report(output / 'coverage', checked)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--receipts', type=Path, help='resume this run from its existing receipts')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--max-retries', type=int, default=2)
    args = parser.parse_args()
    try:
        result = run(args.plan, args.plan_sha256, args.out, args.run_id, args.receipts, args.max_retries)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'run-plan: {error}\n')
    except KeyboardInterrupt:
        parser.exit(130, 'run-plan: interrupted; retain receipts and resume in a new output directory\n')
    print('Execution coverage:', result['status'])
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
