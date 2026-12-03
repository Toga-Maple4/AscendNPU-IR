"""Unsupported DMA layouts remain proved ordinary side inputs, never ignored."""
from pathlib import Path
import re
import subprocess
import sys

source = Path(sys.argv[1]).read_text()
compiler = sys.argv[2]
blocks = re.findall(r'    // INPUT-\d-BEGIN.*?    // INPUT-\d-END\n', source, re.S)
assert len(blocks) == 3

def check(text, inputs=None, reason=None, loop=False):
    if loop:
        start, end = text.index('    // INPUT-'), text.index('    return')
        text = (text[:start] + '    %zero = arith.constant 0 : i32\n'
                '    %one = arith.constant 1 : i32\n'
                '    %two = arith.constant 2 : i32\n'
                '    scf.for %iv = %zero to %two step %one : i32 {\n' +
                text[start:end] + '    }\n' + text[end:])
    args = [compiler, '--l1-prefetch-analyze=ordinary-auto-blockify=true']
    if reason is None:
        args.append('--l1-prefetch-normalize')
    result = subprocess.run(args, input=text, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    if reason:
        assert 'l1_prefetch_ps.reject_reason = "' + reason + '"' in result.stdout, result.stdout
        assert 'l1_prefetch_ps.accepted' not in result.stdout
    else:
        assert 'reject_reason' not in result.stdout, result.stdout
        assert 'input_args = array<i32: ' + ', '.join(map(str, inputs)) + '>' in result.stdout
        assert 'memref.copy' in result.stdout, 'The ordinary side acquisition was lost'
    return result.stdout

# Fixed and unknown source strides are not supported by the selected DMA.
# Both Program and ProgramLoop keep these reads at the original AIV site.
strided = blocks[2].replace('strides: [512, 1]', 'strides: [512, 2]').replace('strided<[512, 1]>', 'strided<[512, 2]>')
dynamic = blocks[2].replace('    %source2', '    %stride = arith.index_cast %arg8 : i32 to index\n    %source2', 1).replace('strides: [512, 1]', 'strides: [512, %stride]').replace('strided<[512, 1]>', 'strided<[512, ?]>')
# A one-element interior shift is safe as original AIV work but cannot be used
# as a 32-byte-aligned origin for the existing rounded L1 delivery.
interior = blocks[2].replace('    memref.copy %source2, %buffer2 : memref<1x512xbf16, strided<[512, 1]>> to memref<1x512xbf16>', '''    %pad = arith.constant 0.0 : bf16
    linalg.fill ins(%pad : bf16) outs(%buffer2 : memref<1x512xbf16>)
    %live_source = memref.subview %source2[0, 0] [1, 511] [1, 1] : memref<1x512xbf16, strided<[512, 1]>> to memref<1x511xbf16, strided<[512, 1]>>
    %live_target = memref.subview %buffer2[0, 1] [1, 511] [1, 1] : memref<1x512xbf16> to memref<1x511xbf16, strided<[512, 1], offset: 1>>
    memref.copy %live_source, %live_target : memref<1x511xbf16, strided<[512, 1]>> to memref<1x511xbf16, strided<[512, 1], offset: 1>>''')
for replacement in [strided, dynamic, interior]:
    for loop in [False, True]:
        check(source.replace(blocks[2], replacement), [2, 3], loop=loop)

# Layout ineligibility does not waive retained storage or aliasing proofs.
check(source.replace(blocks[2], strided.replace('%arg4 to offset', '%arg7 to offset')),
      reason='program_unmodelled_side_input')
check(source.replace(blocks[2], strided.replace('    // INPUT-2-END',
      '    memref.dealloc %buffer2 : memref<1x512xbf16>\n    // INPUT-2-END')),
      reason='program_unmodelled_side_input')

# If no copy can be staged, preserve the specific DMA limitation.
all_strided = source
for block in blocks:
    modified = re.sub(r'(strides: \[\d+, )1(\])', r'\g<1>2\2', block)
    modified = re.sub(r'(strided<\[\d+, )1(\]>)', r'\g<1>2\2', modified)
    all_strided = all_strided.replace(block, modified)
check(all_strided, reason='program_unsupported_transfer_layout')
print('Nine selection/side-input cases passed without relaxing retained-effects proofs')
