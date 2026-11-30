"""Scalar side reads are not partition metadata or permission to prefetch reads."""
from pathlib import Path
import json
import subprocess
import sys

opt, compiler, source_path, offset_path, output = sys.argv[1:]
source = Path(source_path).read_text()
offset = Path(offset_path).read_text()
output = Path(output)
output.mkdir(parents=True, exist_ok=True)


def run(text, *passes):
    return subprocess.check_output([opt, *passes], input=text, text=True)


def accepted(text):
    result = run(text, '--l1-prefetch-analyze', '--l1-prefetch-normalize')
    assert 'program_split.transformed' in result
    assert 'program_tile = 1 : i32' in result
    assert result.count('memref.load') == 1
    assert 'program_split.metadata' not in result
    return result


def rejected(name, text, reason):
    result = run(text, '--l1-prefetch-analyze')
    marker = f'l1_prefetch_ps.reject_reason = "{reason}", '
    assert marker in result, (name, result)
    assert 'l1_prefetch_ps.accepted' not in result
    assert run(result.replace(marker, '')) == run(text), name
    print('PASS', name, reason)


accepted(source)
# A read through a representation-only view has the same root/storage proof.
view = source.replace(
    '%scalar = memref.load %arg2[%scalar_index] : memref<?xbf16>',
    '%scalar_zero = arith.constant 0 : index\n'
    '    %scalar_view = memref.reinterpret_cast %arg2 to offset: [%scalar_index], '
    'sizes: [1], strides: [1] : memref<?xbf16> to '
    'memref<1xbf16, strided<[1], offset: ?>>\n'
    '    %scalar = memref.load %scalar_view[%scalar_zero] : '
    'memref<1xbf16, strided<[1], offset: ?>>')
accepted(view)
rejected('read/write alias', source.replace('memref.load %arg2[', 'memref.load %arg4['),
         'program_unproved_scalar_read_storage')
conflict = source.replace('    return',
                          '    memref.store %scalar, %arg2[%scalar_index] : memref<?xbf16>\n    return')
rejected('unaccounted conflicting write', conflict, 'program_unmodelled_memory_dependency')
rejected('missing noalias', source.replace('ascend.memory.pointer_args_noalias, ', ''),
         'missing_pointer_noalias_contract')
# Every output participates, including an earlier store not named by output_arg.
multiple = Path(source_path).with_name('program-side-inputs.mlir').read_text()
multiple = multiple.replace('    return',
                            '    %scalar_alias = memref.load %arg6[%c0] : memref<?xf32>\n    return')
rejected('non-representative output alias', multiple,
         'program_unproved_scalar_read_storage')
address = source.replace(
    '%6 = arith.addi %2, %5 : index',
    '%scalar_int = arith.fptosi %scale : f32 to i64\n'
    '    %scalar_offset = arith.index_cast %scalar_int : i64 to index\n'
    '    %original_offset = arith.addi %2, %5 : index\n'
    '    %6 = arith.addi %original_offset, %scalar_offset : index')
rejected('scalar controls selected address', address,
         'program_unmodelled_access_dependency')
extent = source.replace(
    '%16 = arith.subi %15, %3 : index',
    '%scalar_int = arith.fptosi %scale : f32 to i64\n'
    '    %scalar_extent = arith.index_cast %scalar_int : i64 to index\n'
    '    %bounded_extent = arith.subi %15, %3 : index\n'
    '    %16 = arith.minsi %bounded_extent, %scalar_extent : index')
rejected('scalar controls live extent', extent, 'program_unproved_live_rectangle')
control = source.replace('%17 = arith.cmpi slt, %16, %c256 : index',
                         '%17 = arith.cmpf olt, %scale, %cst : f32')
rejected('scalar controls padding guard', control, 'program_unproved_padding')
# Loop-carried state remains a separate unsupported schedule; a scalar read must
# neither disguise it as offset metadata nor authorize its movement.
loop = source.replace(
    '%scalar = memref.load %arg2[%scalar_index] : memref<?xbf16>',
    '%scalar_one = arith.constant 1 : index\n'
    '    %scalar_zero = arith.constant 0 : index\n'
    '    %scalar = scf.for %iteration = %scalar_zero to %scalar_one step '
    '%scalar_one iter_args(%state = %cst_0) -> (bf16) {\n'
    '      %next = memref.load %arg2[%scalar_index] : memref<?xbf16>\n'
    '      scf.yield %next : bf16\n    }')
rejected('loop-carried scalar', loop, 'unsupported_memory_or_control_flow')
# Real offset-bound metadata remains selected. A computational read alongside it
# is retained, but never receives the partition metadata marker.
extra = offset.replace('    %5 = arith.extsi',
                       '    %side = memref.load %arg2[%c0] : memref<?xbf16>\n'
                       '    %5 = arith.extsi')
normalized = run(extra, '--l1-prefetch-analyze', '--l1-prefetch-normalize')
assert normalized.count('program_split.metadata') == 2
assert normalized.count('memref.load') == 3
assert 'jagged_copy = 1 : i32' in normalized
print('PASS real partition metadata stays distinct from scalar side input')
rejected('offset-bound scalar source aliases completion',
         extra.replace('memref.load %arg2[%c0]', 'memref.load %arg5[%c0]'),
         'unproved_scalar_read_storage')

# Metadata roles follow loop bounds, not the textual order of independent reads.
start = offset.index('    %reinterpret_cast = ')
end = offset.index('    %2 = arith.addi', start)
first_read = offset[start:end]
reordered = offset[:start] + offset[end:]
reordered = reordered.replace('    %5 = arith.extsi', first_read + '    %5 = arith.extsi')
assert 'jagged_copy = 1 : i32' in run(
    reordered, '--l1-prefetch-analyze', '--l1-prefetch-normalize')
print('PASS metadata read ordering follows work domain')
# None/unique/ambiguous are distinct routing results. Program above covers none;
# the real offset fixture covers unique. A second independent loaded-bound loop
# is a domain ambiguity, not a reason to try another recognizer.
ambiguous = offset.replace('    return',
    '    scf.for %other = %1 to %4 step %c256_i64 : i64 {\n    }\n    return')
rejected('multiple loaded-bound domains', ambiguous, 'ambiguous_loaded_loop_domain')
rejected('identical bound read', offset.replace('to %4 step', 'to %1 step'),
         'jagged_unproved_loop_domain')

# Full compilation proves that acceptance survives the downstream dependency
# checks, materializer and contract emission. Inspect the actual materializer
# output too: the one scalar read stays in the guarded AIV computation, and is
# not duplicated into the AIC prologue or lookahead.
fixture = output / 'input.mlir'
fixture.write_text(source)
args = [compiler, str(fixture), '--target=Ascend950PR_9579',
        '--enable-lib-call-no-inline=false', '--enable-hfusion-compile=true',
        '--enable-hivm-compile=true', '--enable-triton-kernel-compile=true',
        '--enable-auto-blockify-loop=true', '--enable-auto-multi-buffer=true',
        '--enable-program-split-mix=true', '--enable-vf-fusion=true',
        '--enable-auto-bind-sub-block=true',
        '--limit-auto-multi-buffer-of-local-buffer=no-limit',
        '--enable-vf-merge-level=1', '--mlir-disable-threading',
        '--mlir-print-ir-after=l1-prefetch-materialize',
        '--save-temps=' + str(output), '-o', str(output / 'kernel.o')]
(output / "command.json").write_text(json.dumps(args, indent=2))
result = subprocess.run(args, text=True, capture_output=True)
(output / 'compile.log').write_text(result.stdout + result.stderr)
assert result.returncode == 0, result.stderr
contract = json.loads((output / 'kernel.o.program_split.json').read_text())
assert 'program_tiles' in json.dumps(contract)
assert (output / 'kernel.o').exists()
assert result.stderr.count('memref.load') == 1, result.stderr
line = next(line for line in result.stderr.splitlines() if 'memref.load' in line)
assert line.startswith('      %'), line # Guarded payload, not the entry prologue.
assert 'program_split.metadata' not in result.stderr
aic = (output / 'kernel_mix_aic.ll').read_text()
aiv = (output / 'kernel_mix_aiv.ll').read_text()
assert 'load bfloat,' not in aic
assert aiv.count('load bfloat,') == 1
print('PASS full compilation, launch contract, AIV-only scalar read')
