"""Device-free selection/normalization checks, including independent copy order."""
import itertools
from pathlib import Path
import re
import subprocess
import sys

source = Path(sys.argv[1]).read_text()
blocks = re.findall(r'    // INPUT-\d-BEGIN.*?    // INPUT-\d-END\n', source, re.S)
assert len(blocks) == 3
prefix, suffix = source.split(blocks[0], 1)[0], source.split(blocks[-1], 1)[1]
expected = ('input_args = array<i32: 2, 3, 4>',
            'input_tile_rows = array<i64: 14, 4, 1>',
            'input_tile_cols = array<i64: 2048, 1024, 512>',
            'input_element_bits = array<i32: 32, 16, 16>')
for permutation in itertools.permutations(blocks):
    text = prefix + ''.join(permutation) + suffix
    for loop in (False, True):
        candidate = text
        if loop:
            start = candidate.index('    // INPUT-')
            end = candidate.index('    return', start)
            candidate = (candidate[:start] +
                         '    %zero = arith.constant 0 : i32\n'
                         '    %one = arith.constant 1 : i32\n'
                         '    %two = arith.constant 2 : i32\n'
                         '    scf.for %iv = %zero to %two step %one : i32 {\n' +
                         candidate[start:end] + '    }\n' + candidate[end:])
        result = subprocess.run([sys.argv[2], '--l1-prefetch-analyze=ordinary-auto-blockify=true',
                                 '--l1-prefetch-normalize'], input=candidate,
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        result = result.stdout
        assert 'reject_reason' not in result, result
        for field in expected:
            assert field in result, (loop, field, result)
        assert ('program_loop = 1' if loop else 'program_tile = 1') in result
print('12 copy-order / Program-domain variants retain ABI-ordered input geometry')
# All candidate allocations violate the existing DMA alignment requirement.
# Do not confuse that with a missing read-only source, and do not rewrite.
unaligned = source.replace('2048', '2047').replace('1024', '1023').replace('512', '511')
result = subprocess.run([sys.argv[2], '--l1-prefetch-analyze'], input=unaligned,
                        text=True, capture_output=True)
assert result.returncode == 0, result.stderr
assert 'l1_prefetch_ps.reject_reason = "program_unsupported_selected_tile"' in result.stdout
assert 'program_split.transformed' not in result.stdout
