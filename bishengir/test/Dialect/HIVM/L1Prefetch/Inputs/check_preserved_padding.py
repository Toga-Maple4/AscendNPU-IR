"""Check emitted physical IR, including exact aligned and unaligned widths."""
import pathlib
import subprocess
import sys

opt, fixture = sys.argv[1:]
source = pathlib.Path(fixture).read_text()

def run(text, accepted=True):
    p = subprocess.run([opt, '--l1-prefetch-materialize', '--canonicalize'],
                       input=text, text=True, capture_output=True)
    assert (p.returncode == 0) == accepted, p.stderr
    return p.stdout if accepted else p.stderr

for width, fills, delivered in [(0, 1, 0), (1, 2, 8), (8, 1, 8),
                                (9, 2, 16), (63, 2, 64), (64, 1, 64)]:
    text = source.replace('%columns: index', '%unusedColumns: index')
    text = text.replace('%c0 = arith.constant 0 : index',
                        f'%columns = arith.constant {width} : index\n'
                        '%c0 = arith.constant 0 : index', 1)
    result = run(text)
    assert result.count('hivm.hir.vbrc') == fills, (width, result)
    assert result.count('hivm.hir.l12ub') == 4, width
    assert 'arith.ceildivui' not in result, width
    # Source and destination widths must agree. Unaligned tails round once;
    # otherwise the template would advance each row by an extra 32 bytes.
    if delivered != 64:
        assert result.count(f'x{delivered}xf32, strided<[64, 1]>') >= 8, result
    assert 'tensor.insert_slice' not in result

assert 'lost selected padding initialization' in run(
    source.replace('{program_split.preserve_padding}', ''), False)
assert 'invalid selected initialization' in run(source.replace(
    'hivm.hir.vbrc ins(%pad : f32) outs(%selected : memref<16x64xf32>)',
    'hivm.hir.vbrc ins(%pad : f32) outs(%selected : memref<16x64xf32>)\n'
    'hivm.hir.vbrc ins(%pad : f32) outs(%selected : memref<16x64xf32>)'), False)
print('Preserved initialization, aligned widths, unaligned tails and invalid handoffs checked')
