"""Integer payload ABI, complete lowering and unsupported-width negative twin."""
from pathlib import Path
import json
import subprocess
import sys

opt, compiler, source, prefix = sys.argv[1:]
text = Path(source).read_text()
flags = ['--target=Ascend950PR_9579', '--enable-lib-call-no-inline=false',
         '--enable-hfusion-compile=true', '--enable-hivm-compile=true',
         '--enable-triton-kernel-compile=true', '--enable-auto-blockify-loop=true',
         '--enable-auto-multi-buffer=true', '--enable-program-split-mix=true',
         '--enable-vf-fusion=true', '--enable-auto-bind-sub-block=true',
         '--limit-auto-multi-buffer-of-local-buffer=no-limit', '--enable-vf-merge-level=1']
for bits in (8, 16, 32, 64):
    rows = 4096 // bits
    ir = text.replace('128x128xi32', f'{rows}x128xi{bits}')
    ir = ir.replace('memref<?xi32>', f'memref<?xi{bits}>')
    ir = ir.replace('sizes: [128, 128]', f'sizes: [{rows}, 128]')
    ir = ir.replace('32768 : index', f'{rows * 256} : index')
    path = Path(f'{prefix}.{bits}.mlir')
    path.write_text(ir)
    analysis = subprocess.run([opt, str(path), '--l1-prefetch-analyze',
                               '--l1-prefetch-normalize'], capture_output=True,
                              text=True, check=True).stdout
    assert 'program_split.transformed' in analysis, analysis
    binary = str(Path(prefix + '.integer') / str(bits) / 'kernel')
    Path(binary).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([compiler, str(path), *flags, f'--save-temps={binary}.temps',
                    '-o', binary], check=True)
    contract = json.loads(Path(binary + '.program_split.json').read_text())
    assert contract['kind'] == 'split_mix_half_grid', contract
    final = Path(binary + '.temps/module.hivm.opt.mlir').read_text()
    assert f'call @load_gm_to_cbuf_2d_int{bits}_t_program_split' in final
    assert f'call @l12ub_2d_to_2d_int{bits}_t' in final
    assert 'program_split.stable_read' not in final
    assert Path(binary + '.o').stat().st_size > 0
# DMA has no i24 element ABI; changing byte count alone cannot justify it.
invalid = text.replace('xi32', 'xi24')
path = Path(prefix + '.unsupported.mlir')
path.write_text(invalid)
rejected = subprocess.run([opt, str(path), '--l1-prefetch-analyze'],
                          capture_output=True, text=True, check=True).stdout
assert 'program_unsupported_selected_tile' in rejected, rejected
assert 'l1_prefetch_ps.accepted' not in rejected
print('integer widths 8/16/32/64 fully compiled; unsupported-width rejection verified')
