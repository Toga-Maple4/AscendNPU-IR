"""Exercise conditional pair participation, including a non-filling peer."""
import pathlib
import subprocess
import sys

opt, fixture = sys.argv[1:]
source = pathlib.Path(fixture).read_text()
for active, partial, pair in [(True, True, True), (True, False, True),
                              (False, False, True), (True, False, False),
                              (False, False, False)]:
    text = source
    for name, value in [("active", active), ("partial", partial), ("pair", pair)]:
        text = text.replace(f"%{name}: i1", f"%unused_{name}: i1")
        text = text.replace("%c0 = arith.constant 0 : index",
                            f"%{name} = arith.constant {str(value).lower()}\n"
                            "%c0 = arith.constant 0 : index")
    result = subprocess.run([opt, '--l1-prefetch-balance-sync',
                             '--l1-prefetch-balance-sync',
                             '--l1-prefetch-consumer-handoff', '--canonicalize'],
                            input=text, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    ir = result.stdout
    assert ir.count('hivm.hir.sync_block_wait') == int(pair), (active, partial, pair, ir)
    assert ir.count('hivm.hir.sync_block_set') == int(pair), (active, partial, pair, ir)
    assert ir.count('flag = 5') == 2 * int(pair), ir
    assert ir.count('hivm.hir.vbrc') == int(active and partial), ir
    assert 'program_split.init_' not in ir, ir
print('Pair initialization endpoints match for full, partial, mixed and inactive peers')
