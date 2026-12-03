"""An earlier AIV computation must not be duplicated to initialize delivery UB."""
from pathlib import Path
import json
import re
import subprocess
import sys

fixture, opt, compiler, output = sys.argv[1:]
original = Path(fixture).read_text()
original = original[original.index("module attributes"): ]
for name, pad, prefix, direct in [
    ('argument', '%arg10', '', True),
    ('computed', '%computed_pad', '    %computed_pad = arith.addf %arg10, %arg10 : f32\n', False),
]:
    source = original.replace('    %20 = arith.cmpi', prefix + '    %20 = arith.cmpi', 1)
    source = source.replace('linalg.fill ins(%cst_0 : f32) outs(%alloc : memref<8x2048xf32>)',
                            f'linalg.fill ins({pad} : f32) outs(%alloc : memref<8x2048xf32>)', 1)
    p = subprocess.run([opt, '--l1-prefetch-analyze', '--l1-prefetch-normalize'],
                       input=source, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    # X carries the marker only for same-buffer (entry-constant) padding.
    # The staged W/B vectors always preserve their original initialization.
    assert p.stdout.count('program_split.preserve_padding') == (3 if direct else 2), p.stdout
    before_reduction = p.stdout.split('linalg.reduce', 1)[0]
    assert ('tensor.insert_slice' in before_reduction) != direct, p.stdout
    if not direct:
        assert p.stdout.count('arith.addf %arg10, %arg10') == 1, p.stdout
    path = Path(output + '-' + name + '.mlir')
    path.write_text(source)
    binary = Path(output + '-' + name)
    temps = Path(str(binary) + '-temps')
    temps.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([compiler, str(path), '--target=Ascend950PR_9579',
        '--enable-lib-call-no-inline=false', '--enable-hfusion-compile=true',
        '--enable-hivm-compile=true', '--enable-triton-kernel-compile=true',
        '--enable-auto-blockify-loop=true', '--enable-auto-multi-buffer=true',
        '--enable-program-split-mix=true', '--enable-vf-fusion=true',
        '--enable-auto-bind-sub-block=true', '--limit-auto-multi-buffer-of-local-buffer=no-limit',
        '--enable-vf-merge-level=1', '--save-temps=' + str(temps), '-o', str(binary)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    contract = json.loads(Path(str(binary) + '.program_split.json').read_text())
    assert contract['guard']['kind'] == 'program_tiles', contract
    final_ir = (temps / 'module.hivm.opt.mlir').read_text()
    copies = re.findall(r'^\s*(?:func\.)?call @copy_ubuf_to_ubuf_', final_ir, re.M)
    # The original variance copy remains. Only reconstruction of the input
    # disappears, including the full-tile branch of a dynamic-width kernel.
    assert (len(copies) == 1) if direct else (len(copies) > 1), len(copies)
    assert not re.search(r'program_split\.(?:preserve_padding|init_guard|init_dependency)', final_ir)

print('Argument and computed padding retain support through the launch contract')
