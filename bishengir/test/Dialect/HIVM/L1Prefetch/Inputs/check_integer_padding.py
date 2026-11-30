"""Check observable i8 padding through native delivery and its negative twin."""
from pathlib import Path
import json
import re
import subprocess
import sys

opt, compiler, source, prefix = sys.argv[1:]
flags = [
    '--target=Ascend950PR_9579', '--enable-lib-call-no-inline=false',
    '--enable-hfusion-compile=true', '--enable-hivm-compile=true',
    '--enable-triton-kernel-compile=true', '--enable-auto-blockify-loop=true',
    '--enable-auto-multi-buffer=true', '--enable-program-split-mix=true',
    '--enable-vf-fusion=true', '--enable-auto-bind-sub-block=true',
    '--limit-auto-multi-buffer-of-local-buffer=no-limit', '--enable-vf-merge-level=1',
]
subprocess.run([compiler, source, *flags, f'--save-temps={prefix}.temps',
                '-o', prefix], check=True)
contract = json.loads(Path(prefix + '.program_split.json').read_text())
assert contract['kind'] == 'split_mix_half_grid', contract
assert contract['guard']['tile']['element_bits'] == 8, contract
assert contract['guard']['tile_mode'] == 'partial', contract
text = Path(prefix + '.temps/module.hivm.opt.mlir').read_text()
functions = text.split('\n  func.func @')[1:]
entry = next(f for f in functions if 'hacc.entry' in f.splitlines()[0]
             and 'hivm.func_core_type<AIV>' in f.splitlines()[0])
vector_functions = [f for f in functions if 'hivm.vector_function' in f.splitlines()[0]]
tails = [f for f in vector_functions
         if 'memref<512xi8, strided<[128], offset: 127>' in f.splitlines()[0]]
assert len(tails) == 2, [f.splitlines()[0] for f in vector_functions]
assert all('hivm.vdups' in f for f in tails)
initial = next(f for f in vector_functions if 'hivm.vdups' in f
               and 'memref<65536xi8' in f.splitlines()[0])
compute = next(f for f in vector_functions if 'hivm.vadd' in f)
call = lambda f: entry.index('call @' + f.split('(', 1)[0] + '(')
arrival = entry.index('sync_block_wait[<VECTOR>, <PIPE_MTE1>')
assert call(initial) < arrival < min(map(call, tails))
assert max(map(call, tails)) < call(compute) < entry.index('call @store_ubuf_to_gm_2d_int8_t(')
assert 'call @load_gm_to_ubuf_' not in entry
assert 'sizes: [512, 127], strides: [256, 1]' in text
assert 'call @load_gm_to_cbuf_2d_int8_t_program_split(' in text
assert 'call @l12ub_2d_to_2d_int8_t(' in text
# The compiler replaces an output suffix (lit supplies .tmp), rather than
# appending .o to it. The sidecar intentionally keeps the original prefix.
assert Path(prefix).with_suffix('.o').stat().st_size > 0
# The source stores all 128 columns. Without initialization the omitted last
# input column has no established value and must not gain staging approval.
invalid = '\n'.join(line for line in Path(source).read_text().splitlines()
                    if 'linalg.fill' not in line) + '\n'
negative = Path(prefix + '.missing-init.mlir')
negative.write_text(invalid)
rejected = subprocess.run([opt, str(negative), '--l1-prefetch-analyze'],
                          check=True, capture_output=True, text=True).stdout
assert 'program_observable_or_unproved_padding' in rejected, rejected
assert 'l1_prefetch_ps.accepted' not in rejected
print('native i8 partial delivery retains initialization, arrival, tail repair and compute order')
