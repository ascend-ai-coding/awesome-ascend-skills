"""CPU-only execution-controller demonstration; not an ATK or precision test."""

import hashlib
import json
import os
from pathlib import Path

definition = {'operator': 'python.sum', 'values': [1, 2, 3]}
fingerprint = hashlib.sha256(json.dumps(definition, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
request = json.loads(Path(os.environ['TORCH_OP_PENDING_FILE']).read_text())
attempt = Path(os.environ['TORCH_OP_ATTEMPT_DIR'])
for row in request['records']:
    if row['case_fingerprint'] != fingerprint or row['role'] != 'cpu_demo' or row['device'] != 'cpu':
        raise ValueError('demo request differs from the frozen definition')
    result = sum(definition['values'])
    if result != 6:
        raise AssertionError('unexpected demonstration result')
    raw = attempt / f"output-{row['iteration']}.json"
    raw.write_text(json.dumps({'evidence_class': 'synthetic', 'output': result,
                               'scope': 'Python CPU control-flow demonstration, not Torch/ATK accuracy.'}), encoding='utf-8')
    row.update(status='COMPLETED', exit_code=0, outputs=['output'],
               evidence=[{'path': raw.name, 'sha256': hashlib.sha256(raw.read_bytes()).hexdigest()}])
Path(os.environ['TORCH_OP_RECEIPT_PATH']).write_text(json.dumps(request, indent=2) + '\n', encoding='utf-8')
