"""Opposite-direction reuse is legal; same-direction collisions are not."""
from pathlib import Path
import subprocess
import sys

opt, fixture = sys.argv[1:]
source = '\n'.join(line for line in Path(fixture).read_text().splitlines()
                   if not line.lstrip().startswith('//'))

def run(text):
    return subprocess.run([opt, '--l1-prefetch-consumer-handoff'], input=text,
                          text=True, capture_output=True)

# Same numeric flag for incoming V->MTE1 and outgoing MTE1->V events.
release = 'hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 2'
shared = source.replace(release, release.replace('flag = 2', 'flag = 1'))
result = run(shared)
assert result.returncode == 0, result.stderr
lines = result.stdout.splitlines()
groups = 0
for i, line in enumerate(lines):
    if 'hivm.WAIT.INTRA.BLOCKI.mode' in line and 'l12ub' in lines[i + 1]:
        groups += 1
        flag = 17 if 'sub_blockid = true' in lines[i + 1] else 1
        assert f'sync_id = {flag} :' in line
        assert 'hivm.SET.INTRA.BLOCKI.mode' in lines[i + 2]
        assert f'sync_id = {flag} :' in lines[i + 2]
assert groups == 4
# The loop refinement does not absorb the final paired drain.
assert 'sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1' in result.stdout

# Distinct ready pipes still cannot share an ID in the same SET direction.
bad_ready = source.replace('<PIPE_MTE3>] flag = 0', '<PIPE_MTE3>] flag = 1')
# Distinct release pipes still cannot share an ID in their SET direction.
bad_release = source.replace(release, release + '\n' + release.replace('<PIPE_MTE3>', '<PIPE_V>'))
for text in (bad_ready, bad_release):
    failed = run(text)
    assert failed.returncode != 0 and 'L1 consumer sync: invalid' in failed.stderr, failed.stderr
print('PASS: directional ID reuse, same-direction collisions, drain preservation')
