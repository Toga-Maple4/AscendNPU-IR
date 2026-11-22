"""Exercise split, early balance, delayed solve, explicit cleanup and late balance."""
from pathlib import Path
import re
import subprocess
import sys

opt, fixture = sys.argv[1:]
source = Path(fixture).read_text()
marker = 'program_split.sync_guard'

def run(text, *passes):
    p = subprocess.run([opt, *passes], input=text, text=True, capture_output=True)
    assert p.returncode == 0, p.stderr
    return p.stdout

def function(text, name):
    return re.search(r'(?ms)^  func.func @' + name + r'\(.*?^  }\n', text).group()

def region(text, condition):
    start = text.index('scf.if ' + condition + ' {')
    begin = text.index('{', start)
    depth, end = 1, begin + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return start, begin, end

prepared = run(source, '--hivm-mark-real-core-type',
               '--hivm-cross-core-gss=enable-cv-patterns=false',
               '--hivm-insert-anchors-and-backup=insert-anchor-before-cube-and-vector-ops=true insert-anchor-only-before-cube-ops=false')
# bishengir-compile's BiShengIRPassManager excludes the backup using its
# annotation.filter_passes. Standalone bishengir-opt uses the upstream manager;
# keep the exact backup aside during those passes to reproduce that policy.
backup = function(prepared, 'guarded_reader_backup')
split = run(prepared.replace(backup, ''), '--hivm-split-mix-kernel',
            '--l1-prefetch-balance-sync', '--hivm-mark-real-core-type')
for name in ('guarded_reader_mix_aic', 'guarded_reader_mix_aiv'):
    body = function(split, name)
    assert body.count(marker) == 2
    for cond in ('%arg1', '%arg2'):
        _, _, end = region(body, cond)
        assert body[end:].startswith(' {' + marker + '}')
    _, _, end = region(body, '%arg3')
    assert not body[end:].startswith(' {' + marker)

solved = run(split.replace('\n  func.func', '\n' + backup + '  func.func', 1),
             '--hivm-delayed-cross-core-gss')

# The actual solver placement must survive cleanup and balance; every loop
# handshake is outside both independently varying worker predicates.
def check_balanced(text):
    result = run(text, '--hivm-insert-anchors-and-backup=cleanup=true',
                 '--l1-prefetch-balance-sync')
    assert marker not in result and 'hivm.hir.anchor' not in result
    for name in ('guarded_reader_mix_aic', 'guarded_reader_mix_aiv'):
        body = function(result, name)
        for cond in ('%arg1', '%arg2', '%arg3'):
            _, begin, end = region(body, cond)
            assert 'sync_block_' not in body[begin:end]
        if name.endswith('aic'):
            assert body.count('sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>]') == 2
            assert body.count('sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_V>]') == 1
        else:
            assert body.count('sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_V>]') == 1
            assert body.count('sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>]') == 2
    return result

check_balanced(solved)

# Explicitly exercise the permitted alternative placement inside an empty
# selected-work shell. Do not claim the current solver naturally chooses it.
# The readiness wait still precedes the vector read; its cube-work predicate
# must not suppress participation by an inactive vector peer.
aiv = function(solved, 'guarded_reader_mix_aiv')
wait = re.search(r'(?m)^\s*hivm.hir.sync_block_wait\[<VECTOR>, <PIPE_MTE1>, <PIPE_V>\] flag = \d+\n', aiv).group()
moved = aiv.replace(wait, '', 1)
_, begin, end = region(moved, '%arg1')
moved = moved[:end-1] + '\n' + wait + '      ' + moved[end-1:]
variant = solved.replace(aiv, moved)
check_balanced(variant)
# The same boundary works while anchors are still present, and remains recorded
# until the explicit cleanup. Running the late balancing twice is harmless.
early = run(variant, '--l1-prefetch-balance-sync')
assert marker in early and 'hivm.hir.anchor' in early
check_balanced(early)

# Outside New-L1, core splitting must not introduce this private boundary.
ordinary = run(source.replace('program_split.transformed, ', ''),
               '--hivm-mark-real-core-type', '--hivm-split-mix-kernel')
assert marker not in ordinary
print('PASS: solver placement, preserved shells, inactive participation, cleanup, unrelated guards and ordinary control')
