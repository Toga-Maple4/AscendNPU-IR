"""A proved allocation rectangle, not assumed positivity, licenses relocation."""
from pathlib import Path
import subprocess
import sys

source, tool = sys.argv[1:]
text = Path(source).read_text()

def analyze(ir, normalize=False):
    cmd = [tool, '--l1-prefetch-analyze']
    if normalize:
        cmd.append('--l1-prefetch-normalize')
    p = subprocess.run(cmd, input=ir, text=True, capture_output=True)
    assert p.returncode == 0, p.stderr
    return p.stdout

accepted = analyze(text, True)
assert 'program_split.transformed' in accepted
assert 'linalg.fill' in accepted and 'program_split.preserve_padding' in accepted
assert 'arith.mulf' in accepted
for old, new in [
    ('%offset = arith.minsi %wide_begin, %bounded_end : index',
     '%offset = arith.addi %wide_begin, %bounded_end : index'),
    ('%nonnegative_begin = arith.maxsi %begin, %zero32 : i32',
     '%nonnegative_begin = arith.addi %begin, %zero32 : i32'),
    ('%live = arith.subi %bounded_end, %offset : index',
     '%live = arith.addi %bounded_end, %offset : index'),
    ('%rows = arith.constant 16 : index',
     '%rows = arith.constant 32 : index'),
]:
    assert old in text
    output = analyze(text.replace(old, new))
    assert 'l1_prefetch_ps.reject_reason = "program_unproved_live_rectangle"' in output
    assert 'l1_prefetch_ps.accepted' not in output

# Static column origins are accepted only with 32-byte alignment. Dynamic
# alignment is deliberately not inferred from a possibly empty DMA.
columns = text.replace('[%live, 2048]', '[%live, 2040]')
columns = columns.replace('%buffer[%offset, 0]', '%buffer[%offset, 8]')
columns = columns.replace('memref<?x2048xf32', 'memref<?x2040xf32')
assert 'program_split.transformed' in analyze(columns, True)
unaligned = columns.replace('[%offset, 8]', '[%offset, 7]')
assert 'l1_prefetch_ps.reject_reason = "program_unsupported_transfer_alignment"' in analyze(unaligned)

# Fresh local tensor allocation stays in the AIV body and grants no address
# reproduction permission. Its allocate effect is not an external writer.
local = text.replace('    %tensor = bufferization.to_tensor',
                     '    %scratch = bufferization.alloc_tensor() : tensor<f32>\n'
                     '    %tensor = bufferization.to_tensor')
assert 'program_split.transformed' in analyze(local, True)

# Read-only shared source tiles may have a literal descriptor origin; output
# ownership remains tied to its original program-dependent destination.
constant_source = text.replace('%input to offset: [%address]', '%input to offset: [0]')
assert constant_source != text
assert 'program_split.transformed' in analyze(constant_source, True)

# Interior rectangles currently require padding available before delivery. The
# older computed-padding reconstruction consumes a literal zero-origin rectangle.
argument_pad = text.replace('%end: i32, %grid0', '%end: i32, %pad_arg: f32, %grid0')
argument_pad = argument_pad.replace('%pad = arith.constant -3.0 : f32',
                                    '%pad = arith.addf %pad_arg, %pad_arg : f32')
reason = 'l1_prefetch_ps.reject_reason = "program_computed_padding_offset_reconstruction_unsupported"'
for interior in (argument_pad, argument_pad.replace('[%live, 2048]', '[%live, 2040]')
                 .replace('%buffer[%offset, 0]', '%buffer[%offset, 8]')
                 .replace('memref<?x2048xf32', 'memref<?x2040xf32')):
    output = analyze(interior)
    assert reason in output, output
    assert 'program_split.transformed' not in output

# Literal zero origin preserves the existing reconstruction path.
zero_origin = argument_pad.replace('%buffer[%offset, 0]', '%buffer[0, 0]')
zero_origin = zero_origin.replace('%live = arith.subi %bounded_end, %offset : index', '%live = arith.minsi %bounded_end, %rows : index')
zero_origin = zero_origin.replace('memref<16x2048xf32> to memref<?x2048xf32, strided<[2048, 1], offset: ?>>', 'memref<16x2048xf32> to memref<?x2048xf32, strided<[2048, 1]>>')
zero_origin = zero_origin.replace(' to memref<?x2048xf32, strided<[2048, 1], offset: ?>>\n    %tensor', ' to memref<?x2048xf32, strided<[2048, 1]>>\n    %tensor')
assert 'program_split.transformed' in analyze(zero_origin, True)
# A proved-zero SSA offset still requires a reconstruction capability not yet
# transported to materialization; reject explicitly rather than miscompile.
dynamic_zero = argument_pad.replace('%offset = arith.minsi %wide_begin, %bounded_end : index',
    '%offset = arith.minsi %zero, %zero : index')
dynamic_zero = dynamic_zero.replace('%live = arith.subi %bounded_end, %offset : index', '%live = arith.minsi %bounded_end, %rows : index')
assert reason in analyze(dynamic_zero), analyze(dynamic_zero)
# A public entry argument is available without duplicating AIV computation.
entry_pad = argument_pad.replace('%pad = arith.addf %pad_arg, %pad_arg : f32',
                                '%pad = arith.constant -3.0 : f32')
entry_pad = entry_pad.replace('ins(%pad : f32)', 'ins(%pad_arg : f32)')
assert 'program_split.transformed' in analyze(entry_pad, True)
