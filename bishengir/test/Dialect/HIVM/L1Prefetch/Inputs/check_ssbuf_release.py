#!/usr/bin/env python3
"""Compile-only protocol boundary checks; never launches a kernel."""
import pathlib
import subprocess
import sys
import tempfile

opt, fixture = sys.argv[1:]
source = pathlib.Path(fixture).read_text()
flags = ['--l1-prefetch-trial-ssbuf-release', '--l1-prefetch-prepare-ssbuf']

def run(text, options=flags):
    return subprocess.run([opt, *options], input=text, text=True, capture_output=True)

def reject(name, text, reason):
    result = run(text)
    assert result.returncode != 0, name
    assert reason in result.stderr, (name, result.stderr)

plain = run(source, [])
off = run(source, ['--l1-prefetch-prepare-ssbuf'])
assert plain.returncode == off.returncode == 0
assert plain.stdout == off.stdout, 'disabled preparation changes IR'
prepared = run(source)
assert prepared.returncode == 0, prepared.stderr
assert 'sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>]' not in prepared.stdout
assert 'sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>]' not in prepared.stdout
assert 'sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>]' not in prepared.stdout
assert 'sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>]' not in prepared.stdout
assert prepared.stdout.count('sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>]') == 1
assert prepared.stdout.count('sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>]') == 1
assert 'sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_V>]' in prepared.stdout
assert 'sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>]' in prepared.stdout
assert prepared.stdout.count('llvm.load volatile') == 8
assert 'sync_event_slots' in prepared.stdout
reject('unallocated fence', prepared.stdout, 'l1_ssbuf_stale_protocol')
raw = run(prepared.stdout, ['--l1-prefetch-consumer-handoff'])
assert raw.returncode != 0 and 'l1_ssbuf_' in raw.stderr

reject('stale protocol', source.replace('program_split.transformed,',
       'program_split.transformed, program_split.ssbuf_release = 0 : i64,', 1),
       'l1_ssbuf_stale_protocol')
reject('missing initialization', source.replace(
       '  hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>] flag = 3\n', '', 1),
       'l1_ssbuf_release_endpoint_count')
reject('missing drain', source.replace(
       '  hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 3\n  return',
       '  return', 1), 'l1_ssbuf_release_drain_mismatch')
reject('duplicate release', source.replace(
       '    hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 3',
       '    hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 3\n'
       '    hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 3', 1),
       'l1_ssbuf_unmodelled_release')
reject('counter domain', source.replace('arith.constant 1 : i32',
       'arith.constant 2 : i32'), 'l1_ssbuf_unsupported_stream_counter')

# Reserve actual visible owners instead of assuming address 0 belongs to L1.
point = '  %zero = arith.constant 0 : i32'
def with_owner(extent, address='0'):
    return source.replace(point,
       f'  %ssbuf_address = arith.constant {address} : i64\n'
       f'  %owner = hivm.hir.pointer_cast(%ssbuf_address) : '
       f'memref<{extent}xi32, #hivm.address_space<ssbuf>>\n' + point, 1)
occupied = run(with_owner(16))
assert occupied.returncode == 0, occupied.stderr
assert 'program_split.ssbuf_release = 64 : i64' in occupied.stdout
reject('capacity', with_owner(768), 'l1_ssbuf_storage_exhausted')
reject('out of bounds', with_owner(769), 'l1_ssbuf_storage_out_of_range')
reject('negative address', with_owner(1, '-1'), 'l1_ssbuf_unproved_storage_extent')

# An external callee may own unrepresented SSBUF storage.
opaque = source.replace('  %zero = arith.constant 0 : i32',
                        '  func.call @opaque() : () -> ()\n' + point, 1)
opaque = opaque.rstrip()[:-1] + 'func.func private @opaque()\n}\n'
reject('opaque call', opaque, 'l1_ssbuf_opaque_call_ownership')

lowered = run(source, flags + ['--hivm-graph-sync-solver=solver-version=v2',
                               '--l1-prefetch-consumer-handoff'])
assert lowered.returncode == 0, lowered.stderr
assert 'user.l1_ssbuf_release' not in lowered.stdout
assert 'hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_S>' in lowered.stdout
assert 'hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_S>' in lowered.stdout
assert 'hivm.hir.set_flag[<PIPE_V>, <PIPE_S>' in lowered.stdout
assert 'hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>' in lowered.stdout
print('SSBUF preparation, completion fences, ownership and malformed-state checks passed')

# Each consumer's payload can contain several selected input deliveries. The
# handoff remains one publication per consumer, not one per selected input.
multi = source.replace('%ub: memref<16x2048xf32, #hivm.address_space<ub>>',
                       '%ub2: memref<16x2048xf32, #hivm.address_space<ub>>, %ub: memref<16x2048xf32, #hivm.address_space<ub>>', 1)
lines=[]
for line in multi.splitlines():
    lines.append(line)
    if 'hivm.hir.l12ub ins' in line:
        lines.append(line.replace('outs(%ub :', 'outs(%ub2 :'))
multi='\n'.join(lines)+'\n'
multi_result=run(multi, flags+['--hivm-graph-sync-solver=solver-version=v2','--l1-prefetch-consumer-handoff'])
assert multi_result.returncode == 0, multi_result.stderr
assert multi_result.stdout.count('hivm.hir.l12ub ins') == 8
zero=run(source.replace('arith.constant 4 : i32','arith.constant 0 : i32'))
assert zero.returncode == 0, zero.stderr
assert 'arith.maxsi' in zero.stdout
reject('missing acknowledgement', source.replace(
       '    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_V>] flag = 1\n','',1),
       'l1_ssbuf_missing_balanced_acknowledgement')
print('Multi-input, zero-trip and acknowledgement checks passed')

# An odd grid can leave consumer 1 inactive. Its unsafe payload stays inside its
# original guard, while notifications remain outside that payload guard.
odd = source.replace('%active: i1, %even: i1)',
                     '%active: i1, %even: i1, %grid: i32, %base: i32)', 1)
odd = odd.replace('  %zero = arith.constant 0 : i32',
    '  %two_grid = arith.constant 2 : i32\n'
    '  %one_grid = arith.constant 1 : i32\n'
    '  %rounded = arith.addi %grid, %one_grid : i32\n'
    '  %half = arith.divsi %rounded, %two_grid : i32\n'
    '  %peer = arith.addi %base, %half : i32\n'
    '  %peer_active = arith.cmpi slt, %peer, %grid : i32\n'
    '  %denom = arith.subi %grid, %peer : i32\n'
    '  %zero = arith.constant 0 : i32', 1)
lines=[]
for line in odd.splitlines():
    if 'hivm.hir.l12ub ins' in line and 'sub_blockid = true' in line:
        lines += ['        scf.if %peer_active {',
                  '          %unsafe = arith.divsi %peer, %denom : i32',
                  '          annotation.mark %unsafe {test_odd_peer_payload} : i32',
                  line, '        }']
    else:
        lines.append(line)
odd_result = run('\n'.join(lines), flags + [
    '--hivm-graph-sync-solver=solver-version=v2', '--l1-prefetch-consumer-handoff'])
assert odd_result.returncode == 0, odd_result.stderr
assert odd_result.stdout.count('test_odd_peer_payload') == 2
# Both banks still notify the peer, independent of whether its payload ran.
assert odd_result.stdout.count('sync_id = 16 : i64') >= 2
print('Odd-grid guarded payload and unconditional peer notifications passed')

# The terminal poll has no SSA users. Annotation lowering followed by greedy
# rewriting used to delete it even though the service polls survived. Inspect
# the generated AIC after that exact boundary, not just the polling-load total.
optimized = run(source, flags + ['--hivm-graph-sync-solver=solver-version=v2',
    '--l1-prefetch-consumer-handoff', '--annotation-lowering',
    '--combine-ave-ops', '--canonicalize'])
assert optimized.returncode == 0, optimized.stderr
cube = optimized.stdout.split('func.func @consumer_handoff', 1)[1].split('func.func @consumer_vector', 1)[0]
# Only the final drain is a top-level while; service polls are inside the stream.
top_level = [line for line in cube.splitlines() if line.startswith('    ') and not line.startswith('     ') and 'scf.while' in line]
assert len(top_level) == 1, 'missing terminal drain after annotation lowering/canonicalization'
drain = cube[cube.rfind('scf.while'):]
assert drain.count('llvm.load volatile') == 2, drain
assert 'arith.andi' in drain and 'scf.condition' in drain, drain
print('Terminal drain survives annotation lowering and greedy rewriting')
