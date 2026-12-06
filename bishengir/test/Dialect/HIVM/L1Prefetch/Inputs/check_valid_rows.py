"""Selected-load row bounds must preserve padding and consumer identity."""
from pathlib import Path
import re
import subprocess
import sys

opt, fixture = sys.argv[1:]
source = Path(fixture).read_text()


def run(text, expected_copies=4):
    result = subprocess.run([opt, '--l1-prefetch-materialize', '--canonicalize',
                             '--mlir-print-unique-ssa-ids'],
                            input=text, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    copies = [line for line in result.stdout.splitlines() if 'hivm.hir.l12ub' in line]
    assert len(copies) == expected_copies
    assert sum('sub_blockid = true' in line for line in copies) == expected_copies // 2
    return result.stdout, copies


# An explicit value/first-element pad initializes rows beyond the source. Those
# rows must still be delivered, independently of the current consumer's uses.
for mode in ('PadValue', 'PadFirstElem'):
    padded = source.replace('%c0 = arith.constant 0 : index',
                            '%padding = arith.constant -1.0 : f32\n      %c0 = arith.constant 0 : index')
    replacement = f'pad_mode = <{mode}>'
    if mode == 'PadValue':
        replacement += ' pad_value = %padding : f32'
    padded = padded.replace('pad_mode = <PadNull>', replacement)
    text, copies = run(padded)
    assert all('memref<16x64xf32,' in line and 'memref<?x64xf32' not in line
               for line in copies), text
    assert f'pad_mode = <{mode}>' in text

# Statically bounded sources follow the same rule; full rows keep direct copies.
for rows in (1, 7, 16):
    static = source.replace('%validRows = arith.minsi %remaining, %c16 : index',
                            f'%validRows = arith.constant {rows} : index')
    text, copies = run(static)
    if rows == 16:
        assert all('memref<16x64xf32,' in line for line in copies), text
    else:
        bounded = [line for line in text.splitlines()
                   if 'memref.subview' in line and f'[{rows}, 64]' in line
                   and '#hivm.address_space<' in line]
        assert len(bounded) == 8, text

# A non-jagged partial source uses each consumer's logical id. In this fixture,
# consumer 1 starts one tile later; it must not reuse consumer 0's row bound.
text, copies = run(source)
views = re.findall(r'memref.subview[^\n]*\[0, 0\] \[(%[a-zA-Z0-9_]+), 64\] \[1, 1\][^\n]*cbuf', text)
assert len(views) == 4 and views[0] != views[1] and views[2] != views[3], views
# Empty input: the original inactive predicate removes every zero-row payload.
empty = source.replace('%active = arith.cmpi slt, %start, %rows : i32',
                       '%active = arith.constant false')
empty = empty.replace('%validRows = arith.minsi %remaining, %c16 : index',
                      '%validRows = arith.constant 0 : index')
text, _ = run(empty, expected_copies=0)
assert 'hivm.hir.load' not in text and 'hivm.hir.store' not in text

# Exercise independent selected inputs through the same materializer. This is
# physical-stage coverage, not an extension of the current full-tile two-input
# semantic analysis. Both row bounds are positive under the original predicate;
# only their intersection is observed by the output slice.
two = source.replace('input_args = array<i32: 0>',
                     'input_args = array<i32: 0, 5>')
two = two.replace('%rounds: i32)', '%rounds: i32, %input2: memref<?xf32>)')
two = two.replace('%tensor = bufferization.to_tensor', """%seven = arith.constant 7 : index
          %secondRows = arith.minsi %validRows, %seven : index
          %in2 = memref.reinterpret_cast %input2 to offset: [%offset], sizes: [16, 64], strides: [%columns, 1] : memref<?xf32> to memref<16x64xf32, strided<[?, 1], offset: ?>>
          %src2 = memref.subview %in2[0, 0] [%secondRows, %columns] [1, 1] : memref<16x64xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[?, 1], offset: ?>>
          %selected2 = memref.alloc() : memref<16x64xf32>
          annotation.mark %selected2 {program_split.selected_input = 1 : i32} : memref<16x64xf32>
          hivm.hir.load ins(%src2 : memref<?x?xf32, strided<[?, 1], offset: ?>>) outs(%selected2 : memref<16x64xf32>) pad_mode = <PadNull> core_type = <VECTOR>
          %tensor2 = bufferization.to_tensor %selected2 restrict writable : memref<16x64xf32>
          %tensor = bufferization.to_tensor""")
two = two.replace('arith.mulf %tensor, %tensor', 'arith.mulf %tensor, %tensor2')
two = two.replace('%squared[0, 0] [%validRows, %columns]',
                  '%squared[0, 0] [%secondRows, %columns]')
two = two.replace('sizes: [%validRows, %columns]', 'sizes: [%secondRows, %columns]')
text, copies = run(two, expected_copies=8)
views = re.findall(r'memref.subview[^\n]*\[0, 0\] \[(%[a-zA-Z0-9_]+), 64\] \[1, 1\][^\n]*cbuf', text)
assert len(views) == 8
assert all(views[i] != views[i + 1] for i in range(0, 8, 2)), views
print('PASS: independent inputs/consumers, zero/static/dynamic rows, full rows, required padding')

# Fold representative worker/shape constants with the real compiler, then trace
# the actual GM source -> bound L1 bank -> consumer delivery and AIV output view.
# This checks producer/consumer agreement, not just the spelling of their IDs.
def assignment(text, group, consumer, tiles=56):
    if tiles % 2:
        # Odd-grid supported schedules use independent resident consumers.
        # Preserve that existing materializer precondition in the odd fixture.
        text = text.replace('tile_rows = 16 : i32',
                            'pair_stride = 28 : i32, tile_rows = 16 : i32')
    for name, ty, value in (('rows', 'i32', tiles * 16), ('columns', 'index', 64),
                            ('rounds', 'i32', 1)):
        text = text.replace(f'%{name}: {ty}', f'%unused_{name}: {ty}', 1)
        text = text.replace('    %physical64 =',
                            f'    %{name} = arith.constant {value} : {ty}\n    %physical64 =', 1)
    text = text.replace('hivm.hir.get_block_idx -> i64', f'arith.constant {group} : i64')
    text = text.replace('hivm.hir.get_sub_block_idx -> i64', f'arith.constant {consumer} : i64')
    p = subprocess.run([opt, '--l1-prefetch-materialize', '--canonicalize', '--cse'],
                       input=text, text=True, capture_output=True)
    assert p.returncode == 0, p.stderr
    constants, aliases, views, values, banks, deliveries, stores = {}, {}, {}, {}, {}, {}, []
    def root(value):
        while value in aliases:
            value = aliases[value]
        return value
    for line in p.stdout.splitlines():
        match = re.search(r'(%\w+) = arith.constant (-?\d+) : (?:index|i\d+)', line)
        if match:
            constants[match[1]] = int(match[2])
        match = re.search(r'(%\w+) = memref.(?:cast|subview|memory_space_cast) (%\w+)', line)
        if match:
            aliases[match[1]] = root(match[2])
        match = re.search(r'(%\w+) = memref.reinterpret_cast (%\w+) to offset: \[([^]]+)\]', line)
        if match:
            offset = constants[match[3]] if match[3].startswith('%') else int(match[3])
            views[match[1]] = (match[2], offset)
        match = re.search(r'hivm.hir.load ins\((%\w+) .* outs\((%\w+) ', line)
        if match:
            assert views[root(match[1])][0] == '%arg0', line
            values[match[2]] = views[root(match[1])][1]
        match = re.search(r'(%\w+) = bufferization.to_tensor (%\w+)', line)
        if match and root(match[2]) in values:
            values[match[1]] = values[root(match[2])]
        match = re.search(r'annotation.mark (%\w+) keys = \["bind_buffer"\] values = \[(%\w+)', line)
        if match:
            banks[match[2]] = values[match[1]]
        match = re.search(r'hivm.hir.l12ub ins\((%\w+) ', line)
        if match:
            peer = int('sub_blockid = true' in line)
            assert peer not in deliveries, line
            deliveries[peer] = banks[root(match[1])]
        match = re.search(r'hivm.hir.store .* outs\((%\w+) ', line)
        if match:
            assert views[root(match[1])][0] == '%arg1', line
            stores.append(views[root(match[1])][1])
    expected = {v: (2 * group + v) * 16 * 64 for v in (0, 1)
                if 2 * group + v < tiles}
    assert deliveries == expected, (group, consumer, deliveries, expected)
    delivered = [deliveries[consumer]] if consumer in deliveries else []
    assert stores == delivered, ('producer/AIV address mismatch', group, consumer,
                                 deliveries, stores)

for tiles, groups in ((56, (0, 1, 27)), (5, (0, 1, 2))):
    for group in groups:
        for consumer in (0, 1):
            assignment(source, group, consumer, tiles)
# Restore the old half-grid AIV while keeping today's materializer. Both broken
# fixtures compile, but their output addresses disagree with the delivered tile.
old = source.replace('%two = arith.constant 2 : i32', '%two = arith.constant 28 : i32')
old = old.replace('arith.muli %physical, %two', 'arith.muli %sub, %two')
old = old.replace('arith.addi %first, %sub {program_split.logical_id}',
                  'arith.addi %physical, %first {program_split.logical_id}')
for group, consumer in ((1, 0), (0, 1)):
    try:
        assignment(old, group, consumer)
    except AssertionError as error:
        assert error.args[0][0] == 'producer/AIV address mismatch', error
        print('Expected rejection:', error.args[0])
    else:
        raise AssertionError('old half-grid AIV unexpectedly agrees with producer')
print('PASS: 12 adjacent producer/AIV address cases, inactive final peer, 2 half-grid mismatch twins')
