"""Native regressions for scalar dependencies and their actual execution domain.

The placement audit understands only the scalar arithmetic in this controlled
fixture. It matches each 1/pid denominator to a surrounding *same-peer* trip
predicate; counting an arbitrary scf.if or the common pair bound is insufficient.
This is static compiler evidence, never a simulator/hardware execution test.
"""
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys


def placement_audit(text):
    frames = [{'indent': -1, 'values': {}, 'guard': None, 'bank': False}]
    sites = []
    casts = {'extsi', 'extui', 'trunci', 'index_cast', 'index_castui'}

    def lookup(name):
        for frame in reversed(frames):
            if name in frame['values']:
                return frame['values'][name]
        return ('argument', name)

    def simplify(op, values):
        if op in casts:
            return values[0]
        a, b = (values + [None, None])[:2]
        if op in ('addi', 'subi') and b == 0:
            return a
        if op == 'addi' and a == 0:
            return b
        if op == 'muli':
            if a == 0 or b == 0:
                return 0
            if a == 1:
                return b
            if b == 1:
                return a
        if op == 'ceildivsi' and b == 1:
            return a
        return (op, *values)

    def nonnegative(value):
        if isinstance(value, int):
            return value >= 0
        if value[0] == 'iv':
            return nonnegative(value[2])
        if value[0] in ('addi', 'muli'):
            return all(nonnegative(v) for v in value[1:])
        if value[0] == 'maxsi':
            return any(nonnegative(v) for v in value[1:])
        return False

    def domain_ordinal(predicate, divisor):
        if not isinstance(predicate, tuple) or predicate[:2] != ('cmpi', 'slt'):
            return None
        lhs, rhs = predicate[2:]
        if nonnegative(lhs) and rhs in (divisor, ('maxsi', divisor, 0),
                                       ('maxsi', 0, divisor)):
            return lhs
        return None

    def is_bank(predicate):
        if not isinstance(predicate, tuple) or predicate[:2] != ('cmpi', 'eq'):
            return False
        lhs, rhs = predicate[2:]
        return rhs == 0 and isinstance(lhs, tuple) and lhs[0] == 'remsi' and lhs[-1] == 2

    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('//'):
            continue
        indent = len(line) - len(line.lstrip())
        closed = None
        while len(frames) > 1 and frames[-1]['indent'] >= indent:
            closed = frames.pop()
        match = re.match(r'\s*(%[\w]+) = arith\.(\w+)\s+(.*)', line)
        if match:
            name, op, rest = match.groups()
            values = [lookup(v) for v in re.findall(r'%[\w]+', rest)]
            if op == 'constant':
                c = re.match(r'(-?\d+|true|false)\b', rest)
                value = int(c[1]) if c and c[1] not in ('true', 'false') else ('constant', rest)
            elif op == 'cmpi':
                value = ('cmpi', rest.split(',')[0], *values)
            else:
                value = simplify(op, values)
            if op == 'divsi' and values[0] == 1:
                guards = [f['guard'] for f in frames if f['guard'] is not None]
                ordinals = [v for g in guards if (v := domain_ordinal(g, values[1])) is not None]
                assert ordinals, f'line{lineno}: 1/pid escapes its own positive-trip domain'
                ordinal = ordinals[-1]
                if ordinal == 0:
                    phase = 'prologue'
                elif isinstance(ordinal, tuple) and ordinal[0] == 'addi' and 1 in ordinal[1:]:
                    phase = 'lookahead'
                elif any(f['bank'] for f in frames):
                    phase = 'delivery'
                else:
                    phase = 'initialization_or_original_payload'
                sites.append((lineno, phase))
            frames[-1]['values'][name] = value
        if line.rstrip().endswith('{'):
            guard_match = re.search(r'\bscf\.if (%[\w]+)', line)
            frame = {'indent': indent, 'values': {},
                     'guard': lookup(guard_match[1]) if guard_match else None,
                     'bank': is_bank(lookup(guard_match[1])) if guard_match else
                             bool(closed and '} else {' in line and closed['bank'])}
            loop = re.search(r'\bscf\.for (%[\w]+) = (%[\w]+) to ', line)
            if loop:
                frame['values'][loop[1]] = ('iv', lineno, lookup(loop[2]))
            frames.append(frame)
    phases = {phase for _, phase in sites}
    assert phases == {'prologue', 'lookahead', 'delivery', 'initialization_or_original_payload'}, phases
    assert Counter(phase for _, phase in sites) == {
        'prologue': 2, 'lookahead': 4, 'delivery': 4,
        'initialization_or_original_payload': 3}, sites
    return sites


def main():
    paired, ancestor, opt, compiler, temporary = sys.argv[1:]
    root = Path(temporary + '.dir')
    root.mkdir(parents=True, exist_ok=True)
    source = Path(paired).read_text().replace('to %peerUpper step %c1_i32', 'to %arg12 step %c1_i32')
    increment = '''      %runtimeFlag = arith.cmpi ne, %arg7, %c0_i32 : i32
      %runtimeDelta = scf.if %runtimeFlag -> (i64) {
        %one64 = arith.constant 1 : i64
        %quotient = arith.divsi %one64, %2 : i64
        scf.yield %quotient : i64
      } else {
        scf.yield %c16386_i64 : i64
      }
'''
    source = source.replace('      %26 = arith.index_cast', increment + '      %26 = arith.index_cast', 1)
    source = source.replace('arith.addi %arg16, %c16386_i64', 'arith.addi %arg16, %runtimeDelta')
    source = source.replace('arith.addi %arg17, %c16386_i64', 'arith.addi %arg17, %runtimeDelta')

    def native(name, text):
        path, output = root / (name + '.mlir'), root / name
        path.write_text(text)
        cmd = [compiler, str(path), '--target=Ascend950PR_9579',
               '--enable-hfusion-compile=true', '--enable-triton-kernel-compile=true',
               '--enable-auto-blockify-loop=true', '--enable-auto-multi-buffer=true',
               '--enable-program-split-mix=true', '--enable-auto-bind-sub-block=true',
               '--disable-ffts', '--limit-auto-multi-buffer-of-local-buffer=no-limit',
               '--enable-vf-merge-level=1', '--mlir-print-ir-after=l1-prefetch-materialize',
               '--save-temps=' + str(output) + '.temps', '-o', str(output)]
        result = subprocess.run(cmd, text=True, capture_output=True)
        (root / (name + '.stderr')).write_text(result.stderr)
        (root / (name + '.command.json')).write_text(json.dumps(
            {'argv': cmd, 'exit_code': result.returncode}, indent=2) + '\n')
        assert result.returncode == 0, result.stderr
        contract = json.loads(Path(str(output) + '.program_split.json').read_text())
        assert contract['kind'] == 'split_mix_half_grid', contract
        assert '"program_loop_tiles"' in json.dumps(contract), contract
        ir = Path(str(output) + '.temps/module.hivm.opt.mlir').read_text()
        assert 'call @load_gm_to_cbuf_' in ir and 'call @l12ub_' in ir
        assert 'IR Dump After L1PrefetchMaterialize' in result.stderr
        return result.stderr

    sites = placement_audit(native('conditional-increment', source))
    direct = source.replace(increment, '''      %one64 = arith.constant 1 : i64
      %runtimeDelta = arith.divsi %one64, %2 : i64
''')
    placement_audit(native('direct-increment', direct))

    # An actual iteration-varying increment is not a reproducible induction.
    varying = source.replace('arith.cmpi ne, %arg7, %c0_i32', 'arith.cmpi ne, %arg15, %c0_i32')
    def reject(name, text):
        path = root / (name + '.mlir')
        path.write_text(text)
        cmd = [opt, str(path), '--l1-prefetch-analyze=ordinary-auto-blockify=true']
        result = subprocess.run(cmd, text=True, capture_output=True)
        (root / (name + '.analyzed.mlir')).write_text(result.stdout)
        (root / (name + '.stderr')).write_text(result.stderr)
        (root / (name + '.command.json')).write_text(json.dumps(
            {'argv': cmd, 'exit_code': result.returncode}, indent=2) + '\n')
        assert result.returncode == 0, result.stderr
        assert 'l1_prefetch_ps.reject_reason = "program_unmodelled_access_dependency"' in result.stdout
        assert 'program_split.transformed' not in result.stdout
    reject('iteration-varying-increment', varying)

    # Both branch regions capture an ancestor-prefix scalar, not an op operand.
    address = Path(ancestor).read_text().replace(
        '        %32 = arith.index_cast %16 : i32 to index', '''        %nonzeroStride = arith.cmpi ne, %arg12, %c0_i32 : i32
        %conditionalOffset = scf.if %nonzeroStride -> (i32) {
          %conditionalQuotient = arith.divsi %16, %arg12 : i32
          scf.yield %conditionalQuotient : i32
        } else {
          scf.yield %16 : i32
        }
        %32 = arith.index_cast %conditionalOffset : i32 to index''')
    native('captured-prefix-address', address)
    # A scalar payload read is not an early, stable address root.
    reject('unstable-prefix-address', address.replace('%16 = arith.muli %arg21, %arg12 : i32',
                           '%unsafeOffset = arith.fptosi %12 : f32 to i32\n      %16 = arith.muli %unsafeOffset, %arg12 : i32'))
    print('PASS native recurrence domains at all mapping sites, captured aliases, and pre-transform negatives', sites)


if __name__ == '__main__':
    main()
