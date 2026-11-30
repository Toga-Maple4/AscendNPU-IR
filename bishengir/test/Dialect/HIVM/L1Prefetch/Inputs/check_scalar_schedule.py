"""End-to-end scalar side-read coverage for each existing loop schedule."""
from pathlib import Path
import json
import re
import subprocess
import sys

schedule, source_path, opt, compiler, output = sys.argv[1:]
original = Path(source_path).read_text()
source = original[original.index('module attributes'):]
output = Path(output)
output.mkdir(parents=True, exist_ok=True)

if schedule == 'flat':
    pointer, output_pointer, dtype, ir_type = '%arg3', '%arg2', 'f16', 'half'
    code = ('    %scalar_index = arith.index_cast %arg9 : i32 to index\n'
            '    %scalar = memref.load %arg3[%scalar_index] : memref<?xf16>\n'
            '    %scale = arith.extf %scalar : f16 to f32\n')
    source = source.replace('    %0 = tensor.empty()', code + '    %0 = tensor.empty()', 1)
    source = source.replace('linalg.fill ins(%cst_1 : f32)', 'linalg.fill ins(%scale : f32)', 1)
    kind = 'flat_tiles'
elif schedule == 'nested':
    pointer, output_pointer, dtype, ir_type = '%arg2', '%arg3', 'f16', 'half'
    code = ('        %scalar = memref.load %arg2[%11] : memref<?xf16>\n'
            '        %scale = arith.extf %scalar : f16 to f32\n'
            '        %scalar_tensor = linalg.fill ins(%scale : f32) outs(%0 : tensor<32x2048xf32>) -> tensor<32x2048xf32>\n')
    source = source.replace('        %29 = bufferization.to_tensor', code + '        %29 = bufferization.to_tensor')
    source = source.replace('arith.mulf %32, %4 :', 'arith.mulf %32, %scalar_tensor :')
    kind = 'tiles_2d'
else:
    assert schedule == 'persistent'
    pointer, output_pointer, dtype, ir_type = '%arg2', '%arg3', 'f32', 'float'
    code = ('        %scalar = memref.load %arg2[%14] : memref<?xf32>\n'
            '        %scalar_tensor = linalg.fill ins(%scalar : f32) outs(%0 : tensor<16x2048xf32>) -> tensor<16x2048xf32>\n')
    source = source.replace('        %15 = bufferization.to_tensor', code + '        %15 = bufferization.to_tensor')
    source = source.replace('arith.mulf %17, %3 :', 'arith.mulf %17, %scalar_tensor :')
    kind = 'fixed_programs'


def run(text, *passes):
    return subprocess.check_output([opt, *passes], input=text, text=True)


def reject(name, text, reason):
    actual = run(text, '--l1-prefetch-analyze')
    marker = f'l1_prefetch_ps.reject_reason = "{reason}", '
    assert marker in actual, (name, actual)
    assert 'l1_prefetch_ps.accepted' not in actual
    assert run(actual.replace(marker, '')) == run(text), name + ': mutated before rejection'
    print('PASS', schedule, name, reason)


normalized = run(source, '--l1-prefetch-analyze', '--l1-prefetch-normalize')
assert 'program_split.transformed' in normalized
assert normalized.count('memref.load') == 1
assert 'program_split.metadata' not in normalized
reject('readonly source aliases completion', source.replace(
    f'memref.load {pointer}[', f'memref.load {output_pointer}['),
    'unproved_scalar_read_storage')
# No scalar admission rule may hide a write just because the read was accounted.
scalar_line = next(line for line in source.splitlines() if '%scalar = memref.load' in line)
index = re.search(r'\[([^]]+)\]', scalar_line).group(1)
conflict = source.replace(scalar_line, scalar_line + '\n' +
                         f'    memref.store %scalar, {pointer}[{index}] : memref<?x{dtype}>')
reason = {'flat': 'flat_unsupported_memory_or_control_flow',
          'nested': 'nested_unsupported_memory_or_control_flow',
          'persistent': 'unsupported_memory_or_control_flow'}[schedule]
reject('conflicting write', conflict, reason)
# A scalar may feed computation, but never acquires selected-address permission.
extra = (f'    %address_zero = arith.constant 0 : index\n'
         f'    %address_value = memref.load {pointer}[%address_zero] : memref<?x{dtype}>\n'
         f'    %address_integer = arith.fptosi %address_value : {dtype} to i32\n'
         '    %address_index = arith.index_cast %address_integer : i32 to index\n')
pos = source.index('\n    %') + 1
address = source[:pos] + extra + source[pos:]
address = re.sub(r'(memref.reinterpret_cast ' + re.escape(pointer) +
                 r' to offset: )\[[^]]+\]', r'\1[%address_index]', address, count=1)
reason = {'flat': 'flat_unproved_program_ownership',
          'nested': 'nested_unproved_store_partition',
          'persistent': 'unproved_store_partition'}[schedule]
reject('unproved scalar selected address', address, reason)
fixture = output / 'input.mlir'
fixture.write_text(source)
target = re.search(r'#hacc.target<"([^"]+)"', source).group(1)
argv = [compiler, str(fixture), '--target=' + target,
        '--enable-lib-call-no-inline=false', '--enable-hfusion-compile=true',
        '--enable-hivm-compile=true', '--enable-triton-kernel-compile=true',
        '--enable-auto-blockify-loop=true', '--enable-auto-multi-buffer=true',
        '--enable-program-split-mix=true', '--enable-vf-fusion=true',
        '--enable-auto-bind-sub-block=true',
        '--limit-auto-multi-buffer-of-local-buffer=no-limit', '--enable-vf-merge-level=1',
        '--mlir-disable-threading', '--mlir-print-ir-after=l1-prefetch-materialize',
        '--save-temps=' + str(output), '-o', str(output / 'kernel.o')]
(output / 'command.json').write_text(json.dumps(argv, indent=2))
r = subprocess.run(argv, text=True, capture_output=True)
(output / 'compile.log').write_text(r.stdout + r.stderr)
assert r.returncode == 0, r.stderr
assert (output / 'kernel.o').exists()
contract = json.loads((output / 'kernel.o.program_split.json').read_text())
assert contract['kind'] == 'split_mix_half_grid', contract
assert kind in json.dumps(contract), contract
assert r.stderr.count('memref.load') == 1, r.stderr
assert 'program_split.metadata' not in r.stderr
# The final core split, not just acceptance, must retain exactly one AIV scalar
# GM load and no AIC copy of it in either prologue or lookahead.
aics = list(output.glob('*_mix_aic.ll'))
aivs = list(output.glob('*_mix_aiv.ll'))
assert len(aics) == len(aivs) == 1
assert f'load {ir_type},' not in aics[0].read_text()
assert aivs[0].read_text().count(f'load {ir_type},') == 1
print('PASS', schedule, 'full compiler, contract, AIV scalar load; no AIC hoist')
