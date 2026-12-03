"""Compile synthetic single/equal-geometry controls; inspect final IR only."""
from pathlib import Path
import json
import subprocess
import sys
from check_initialization_participation import verify

fixture, compiler, output = sys.argv[1:]
original = Path(fixture).read_text()
original = original[original.index('module attributes'):]
original = original.split('// RUN:')[0]
start = original.index('    %reinterpret_cast_10 =')
end = original.index('    %42 =', start)
single = original[:start] + original[end:]
single = single.replace('tensor.extract_slice %41[', 'tensor.extract_slice %36[')
# A second full-row input, not a broadcast vector. Its original live rectangle
# and initialization predicate match X; the computation still uses both inputs.
w_end = original.index('    %reinterpret_cast_14 =', start)
w = original[start:w_end]
w = w.replace('1x2048', '8x2048').replace('[1, 2048]', '[8, 2048]')
w = w.replace('[1, %15]', '[%17, %19]').replace('1x?xf32', '?x?xf32')
w = w.replace('scf.if %37', 'scf.if %22')
equal = (original[:start].replace('    %24 =', w + '    %24 =', 1) +
         '    %scaled = arith.mulf %36, %38 : tensor<8x2048xf32>\n' +
         original[end:]).replace('tensor.extract_slice %41[', 'tensor.extract_slice %scaled[')
for name, text, inputs in [('single', single, 1), ('equal', equal, 2)]:
    base = Path(output + '-' + name)
    path = base.with_suffix('.mlir')
    path.write_text(text)
    temps = Path(str(base) + '.temps')
    temps.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([compiler, str(path), '--target=Ascend950PR_9579',
        '--disable-ffts', '--enable-lib-call-no-inline=false',
        '--enable-hfusion-compile=true', '--enable-hivm-compile=true',
        '--enable-triton-kernel-compile=true', '--enable-auto-blockify-loop=true',
        '--enable-auto-multi-buffer=true', '--enable-program-split-mix=true',
        '--enable-vf-fusion=true', '--enable-auto-bind-sub-block=true',
        '--limit-auto-multi-buffer-of-local-buffer=no-limit',
        '--enable-vf-merge-level=1', '--save-temps=' + str(temps), '-o', str(base)],
        text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    contract = json.loads(Path(str(base) + '.program_split.json').read_text())
    assert contract['kind'] == 'split_mix_half_grid', contract
    assert len(contract['guard']['roles']['inputs']) == inputs
    verify((temps/'module.hivm.opt.mlir').read_text())
print('Single-input and equal-geometry controls retain initialization/reuse obligations')
