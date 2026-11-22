"""Physical final-reader selection, including reused/overlapping output storage."""
from pathlib import Path
import re
import subprocess
import sys

opt, fixture = sys.argv[1:]
source = Path(fixture).read_text()

def run(text, *passes):
    p = subprocess.run([opt, *passes], input=text, text=True, capture_output=True)
    assert p.returncode == 0, p.stderr
    return p.stdout

for address, store_reads_input in ((64, False), (0, True), (32, True)):
    text = source.replace('%output_address = arith.constant 64',
                          f'%output_address = arith.constant {address}')
    result = run(text, '--hivm-delayed-cross-core-gss')
    aic = result.split('func.func @reader_mix_aic', 1)[1].split('func.func', 1)[0]
    aiv = result.split('func.func @reader_mix_aiv', 1)[1]
    assert 'sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>]' in aic
    store_release = 'sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>]'
    assert (store_release in aic) == store_reads_input, aic
    assert ('sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>]' in aiv) == store_reads_input
    # One wait in the loop and a final drain; one initial and one loop signal.
    assert aic.count('sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>]') == 2
    assert aiv.count('sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>]') == 2

# The interpretation of explicit additional reads remains unchanged outside L1.
ordinary = run(source.replace('program_split.transformed, ', ''),
               '--hivm-delayed-cross-core-gss')
assert 'sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>]' in ordinary

# Both possible completion engines, and their conjunction, use the existing
# per-consumer handoff including the inactive-pair branch and terminal drain.
handoff = '\n'.join(line for line in Path(fixture).with_name('consumer-sync.mlir').read_text().splitlines() if not line.lstrip().startswith('//'))
for extra in (False, True):
    old_release = '<PIPE_MTE3>, <PIPE_MTE1>] flag = 2'
    assert handoff.count(old_release) == 2  # Loop release and terminal drain.
    text = handoff.replace(old_release, '<PIPE_V>, <PIPE_MTE1>] flag = 2', 2)
    release = 'hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 2'
    extra_release = 'hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 3'
    if extra:
        text = text.replace(release, release + '\n    ' + extra_release, 2)
    result = run(text, '--l1-prefetch-consumer-handoff')
    function = result.split('func.func @consumer_handoff', 1)[1].split('func.func', 1)[0]
    body = function[function.index('scf.for'):]
    # Isolate the loop structurally: a surviving post-loop drain cannot satisfy
    # any assertion about per-consumer release events inside it.
    begin = body.index('{')
    depth = 1
    end = begin + 1
    while depth:
        depth += (body[end] == '{') - (body[end] == '}')
        end += 1
    loop, drain = body[begin:end], body[end:]
    assert 'sync_block_wait' not in loop
    assert drain.count(release) == 1
    assert drain.count(extra_release) == int(extra)
    def events(region):
        return re.findall(r'hivm\.(WAIT|SET)\.INTRA\.BLOCKI\.mode.*?pipe = 3 : i64, sync_id = (\d+) : i64', region)
    groups = []
    for stream in (0, 1):
        base = 16 * stream
        groups.extend([('WAIT', str(base + 2))])
        if extra:
            groups.append(('WAIT', str(base + 3)))
        groups.extend([('SET', str(base + 1)), ('SET', str(base))])
    assert events(loop) == groups * 3  # Both banks, then inactive consumers.
    assert events(loop.rsplit('} else {', 1)[1]) == groups
    lines = loop.splitlines()
    copies = 0
    for i, line in enumerate(lines):
        if 'hivm.hir.l12ub' not in line:
            continue
        copies += 1
        base = 16 if 'sub_blockid = true' in line else 0
        expected = [('WAIT', str(base + 2))]
        if extra:
            expected.append(('WAIT', str(base + 3)))
        assert events('\n'.join(lines[i-len(expected):i])) == expected
        assert events('\n'.join(lines[i+1:i+3])) == [('SET', str(base + 1)), ('SET', str(base))]
    assert copies == 4
print('PASS: physical aliases, final-reader engines, ordinary control, inactive handoff and drains')

# A damaged anchor record must fail with a diagnostic, not a solver crash.
prefix, vector = source.split('func.func @reader_mix_aiv', 1)
bad = prefix + 'func.func @reader_mix_aiv' + vector.replace(
    'hivm.hir.anchor {id = 3 : i64}', '')
p = subprocess.run([opt, '--hivm-delayed-cross-core-gss'], input=bad,
                   text=True, capture_output=True)
assert p.returncode > 0 and 'l1_delayed_sync_anchor_structure_mismatch' in p.stderr

# Uniform damage used to pass map equality and dereference a missing interval.
for bad in (
    source.replace('hivm.hir.anchor {id = 3 : i64}', ''),
    source.replace('id = 3 : i64', 'id = 4 : i64'),
    re.sub(r'hivm.hir.anchor \{id = \d+ : i64\}', '', source),
    source.replace('id = 0 : i64', 'id = -9223372036854775808 : i64')
          .replace('id = 6 : i64', 'id = 9223372036854775807 : i64'),
):
    p = subprocess.run([opt, '--hivm-delayed-cross-core-gss'], input=bad,
                       text=True, capture_output=True)
    assert p.returncode > 0 and 'l1_delayed_sync_anchor_structure_mismatch' in p.stderr

# Contiguity does not impose an arbitrary zero-based ID requirement.
for start in (17, -(2**63), 2**63 - 7):
    shifted = re.sub(r'id = (\d+) : i64',
                     lambda m: f'id = {int(m[1]) + start} : i64', source)
    run(shifted, '--hivm-delayed-cross-core-gss')
