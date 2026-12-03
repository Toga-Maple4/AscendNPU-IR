"""Original padding computations remain AIV work; transports use narrow inputs."""
import json
from pathlib import Path
import subprocess
import sys

fixture, compiler, output = sys.argv[1:4]
loop = sys.argv[4:] == ["--program-loop"]
text = Path(fixture).read_text()
text = text[text.index('module attributes'):]
for label, end_label, width, dtype, value in [
    ('%reinterpret_cast_10', '%zero_bf16', 1024, 'f16', '%wide_w'),
    ('%reinterpret_cast_14', '%collapsed =', 512, 'bf16', '%wide_b')]:
    start = text.index('    ' + label + ' =')
    end = text.index('    ' + end_label, start)
    block = text[start:end]
    block = block.replace('2048', str(width))
    block = block.replace('%15', '%live_' + dtype)
    # The full-width tensor is original AIV computation, not a DMA expansion.
    block += (f'    %empty_{dtype} = tensor.empty() : tensor<1x2048xf32>\n'
              f'    %pad_{dtype} = linalg.fill ins(%cst_0 : f32) outs(%empty_{dtype} : tensor<1x2048xf32>) -> tensor<1x2048xf32>\n'
              f'    %padded_{dtype} = tensor.insert_slice {value} into %pad_{dtype}[0, 0] [1, {width}] [1, 1] : tensor<1x{width}xf32> into tensor<1x2048xf32>\n')
    prefix = (f'    %c{width} = arith.constant {width} : index\n'
              f'    %live_{dtype} = arith.minsi %15, %c{width} : index\n')
    text = text[:start] + prefix + block + text[end:]
    text = text.replace('tensor.collapse_shape ' + value + ' ', 'tensor.collapse_shape %padded_' + dtype + ' ')
# Each preserved fill must test its own live width, not the wider neighbour.
text = text.replace('scf.if %37 {\n      linalg.fill ins(%zero_bf16',
                    'scf.if %b_partial {\n      linalg.fill ins(%zero_bf16')
text = text.replace('    %alloc_15 =', '    %b_partial = arith.cmpi slt, %live_bf16, %c512 : index\n    %alloc_15 =')
if loop:
    begin = text.index('    %0 = tensor.empty')
    end = text.index('    return', begin)
    text = (text[:begin] +
            '    %loop_zero = arith.constant 0 : i32\n'
            '    %loop_one = arith.constant 1 : i32\n'
            '    %loop_two = arith.constant 2 : i32\n'
            '    scf.for %iteration = %loop_zero to %loop_two step %loop_one : i32 {\n' +
            text[begin:end] + '    }\n' + text[end:])
path = Path(output + '.mlir');path.write_text(text)
temps = Path(output + '.temps');temps.mkdir(parents=True, exist_ok=True)
args = [compiler, str(path), '--target=Ascend950PR_9579', '--disable-ffts',
        '--enable-lib-call-no-inline=false', '--enable-hfusion-compile=true',
        '--enable-hivm-compile=true', '--enable-triton-kernel-compile=true',
        '--enable-auto-blockify-loop=true', '--enable-auto-multi-buffer=true',
        '--enable-program-split-mix=true', '--enable-vf-fusion=true',
        '--enable-auto-bind-sub-block=true', '--limit-auto-multi-buffer-of-local-buffer=no-limit',
        '--enable-vf-merge-level=1', '--save-temps=' + str(temps), '-o', output]
result = subprocess.run(args, text=True, capture_output=True)
assert result.returncode == 0, result.stderr
contract = json.loads(Path(output + '.program_split.json').read_text())
assert contract['kind'] == 'split_mix_half_grid', contract
assert contract['guard']['kind'] == ('program_loop_tiles' if loop else 'program_tiles')
assert [x['cols'] for x in contract['guard']['input_tiles']] == [2048, 1024, 512]
final = (temps/'module.hivm.opt.mlir').read_text()
assert 'input_tile_cols = array<i64: 2048, 1024, 512>' in final
for dtype in ('float', 'half', 'bfloat16_t'):
    assert 'call @l12ub_2d_to_2d_' + dtype + '(' in final
print('Distinct per-input widths and types reach final DMA, with original AIV tensor expansion retained')
