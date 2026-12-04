"""Static work-depth decisions retain semantic admission and named evidence."""
import json
from pathlib import Path
import subprocess
import sys
opt, directory = sys.argv[1], Path(sys.argv[2])
source = (directory / 'l1-prefetch-analyze-parameterized.mlir').read_text().split('// -----')[0]
source = source.replace('%c4_i32 = arith.constant 4', '%c4_i32 = arith.constant 1').replace('8192', '2048')
for rows, filtered in [(1, True), (4, True), (5, False)]:
    text = source.replace('%cRows_i32 = arith.constant 6', f'%cRows_i32 = arith.constant {rows}')
    p = subprocess.run([opt, '--l1-prefetch-analyze'], input=text, text=True, capture_output=True, check=True)
    records = [json.loads(line.split('] ', 1)[1]) for line in p.stderr.splitlines()
               if line.startswith('[program-split-profitability] ')]
    assert len(records) == 1, p.stderr
    record = records[0]
    assert 'l1_prefetch_ps.accepted' in p.stdout
    assert (record['decision'] == 'filtered') == filtered, record
    domain = record['candidate']['geometry']['fixed_work_domain']
    assert domain == dict(persistent_steps=5, row_tasks=rows, stride=2048), domain
    if filtered:
        assert record['reason'] == 'at_most_one_work_tile_per_aiv', record
# The zero-step semantic rejection remains a rejection, not a profitability fact.
p = subprocess.run([opt, '--l1-prefetch-analyze'], input=source.replace('%cSteps_i32 = arith.constant 5', '%cSteps_i32 = arith.constant 0'), text=True, capture_output=True, check=True)
assert 'unsupported_persistent_loop' in p.stdout
assert '[program-split-profitability]' not in p.stderr
print('Fixed active-work depth 1/2, padded rounds and zero-domain boundary: PASS')
