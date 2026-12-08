"""Interpret only saved entry scalar control flow; never execute device code.

Unsupported predicates fail rather than becoming assumed true. Memory/vector ops
are observed, not executed. This checks branch participation, not device timing
or the semantics of memory/vector helpers.
"""
import re
from pathlib import Path


def trace(text, core, rows, cols, grid, physical, sub=0):
    names = re.findall(r'func.func @([^ (]+_mix_' + core + r')\(', text)
    assert len(names) == 1, names
    name = names[0]
    text=text.split('  func.func @'+name+'(',1)[1].split('\n  func.func ',1)[0]
    lines=text.splitlines()[1:]
    definitions={}
    blocks={'entry':[]}; params={'entry':[]}; block='entry'
    for line in lines:
        line=line.strip()
        m=re.match(r'\^(bb\d+)(?:\(([^)]*)\))?:',line)
        if m:
            block=m[1];blocks[block]=[];params[block]=re.findall(r'%[\w-]+',m[2] or '')
        else: blocks[block].append(line)
        m=re.match(r'(%[\w-]+) = (.*)',line)
        if m:definitions[m[1]]=m[2]
    env={f'%arg{i}':0 for i in range(19)}
    env.update({'%arg8':rows,'%arg9':cols,'%arg11':cols,'%arg12':cols,
                '%arg13':grid,'%arg14':1,'%arg15':1})
    def value(v):
        if v in env:return env[v]
        rhs=definitions[v];args=re.findall(r'%[\w-]+',rhs);op=re.split(r'[\s(]',rhs)[0]
        if op in ('llvm.mlir.constant','arith.constant'):
            m=re.search(r'(?:\(|constant\s+)(true|false|-?[\d.]+)',rhs)
            return {'true':1,'false':0}.get(m[1],float(m[1]) if m[1] not in ('true','false') else 0)
        if op=='hivm.hir.get_block_idx':return physical
        if op=='hivm.hir.get_sub_block_idx':return sub
        if op in ('llvm.sext','llvm.zext','arith.index_cast','arith.index_castui','builtin.unrealized_conversion_cast'):return value(args[0])
        if op=='llvm.trunc':
            x=int(value(args[0])) & 0xffffffff
            return x-2**32 if x>=2**31 else x
        if op in ('arith.select','llvm.select'):return value(args[1] if value(args[0]) else args[2])
        if op in ('arith.cmpi','llvm.icmp'):
            pred=re.search(r'(?:cmpi |icmp ")(\w+)',rhs)[1];a,b=map(value,args[:2])
            return {'slt':a<b,'ult':a<b,'sle':a<=b,'ule':a<=b,'sgt':a>b,'ugt':a>b,'sge':a>=b,'uge':a>=b,'eq':a==b,'ne':a!=b}[pred]
        a,b=map(value,args[:2])
        if op in ('llvm.add','arith.addi'):return a+b
        if op in ('llvm.sub','arith.subi'):return a-b
        if op in ('llvm.mul','arith.muli'):return a*b
        if op in ('llvm.sdiv','arith.divsi','arith.divui'):return int(a/b)
        if op in ('llvm.srem','arith.remsi'):return a-int(a/b)*b
        if op in ('llvm.or','arith.ori'):return int(a)|int(b)
        if op in ('llvm.and','arith.andi'):return int(a)&int(b)
        if op in ('llvm.intr.smin','arith.minsi'):return min(a,b)
        if op in ('llvm.intr.smax','arith.maxsi'):return max(a,b)
        raise AssertionError(('unsupported predicate operation',op,v,rhs))
    loop_iv = re.search(r'arith.cmpi slt, (%[\w-]+),', text)[1]
    events=[];block='entry'
    for _ in range(10000):
        for line in blocks[block]:
            if 'sync_block_' in line:events.append((env.get(loop_iv, -1), line))
            if 'WAIT.INTRA.BLOCKI' in line or 'SET.INTRA.BLOCKI' in line:
                events.append((env.get(loop_iv, -1), line))
            if 'call @' in line:events.append((env.get(loop_iv, -1), line.split(' : ')[0]))
            if line.startswith('cf.cond_br'):
                cond=re.search(r'cf.cond_br (%[\w-]+)',line)[1]
                choices=re.findall(r'\^(bb\d+)(?:\(([^)]*)\))?',line)
                nxt, operands=choices[0 if value(cond) else 1]
                break
            if line.startswith('cf.br'):
                nxt,operands=re.search(r'\^(bb\d+)(?:\(([^)]*)\))?',line).groups();break
            if line=='return':return events
        else:raise AssertionError(('unterminated',block))
        vals=[value(x) for x in re.findall(r'%[\w-]+',operands or '')]
        env.update(zip(params[nxt],vals));block=nxt
    raise AssertionError('control-flow iteration budget exceeded')


def check_protocol(traces, fills, vectors, inputs, seed=0):
    """Check emitted entry order and actual cross-core binary event endpoints.

    Check the obligations at the accesses, not an assigned flag's name: every
    previous vector reader and every current initialization must precede reuse;
    every current delivery must precede computation. This allows one solver
    event to discharge both initialization and reuse. DMA/math are not executed.
    """
    import collections
    import random

    # Resolve lowered AIC endpoint spelling from the matching AIV endpoint.
    # The intrinsic names only its local pipe, not the remote final-reader pipe.
    endpoints = {}
    for actor, events in enumerate(traces[1:], 1):
        for _, text in events:
            match = re.search(r'sync_block_(set|wait)\[<VECTOR>, <PIPE_(\w+)>, <PIPE_(\w+)>\] flag = (\d+)', text)
            if match:
                kind, source, destination, flag = match.groups()
                endpoints[actor-1, int(flag), 'wait' if kind == 'set' else 'set'] = (source, destination)
    queues = []
    for actor, events in enumerate(traces):
        queue = []
        for ordinal, text in events:
            cross = re.search(r'sync_block_(set|wait)\[<(CUBE|VECTOR)>, <PIPE_(\w+)>, <PIPE_(\w+)>\] flag = (\d+)', text)
            if cross:
                kind, core, source, destination, flag = cross.groups()
                assert 'MTE1' in (source, destination)
                streams = (0, 1) if core == 'CUBE' else (actor - 1,)
                queue.extend((kind, (s, int(flag), source, destination), ordinal)
                             for s in streams)
            elif 'INTRA.BLOCKI' in text:
                flag = int(re.search(r'sync_id = (\d+)', text)[1])
                kind = 'wait' if 'WAIT.' in text else 'set'
                source, destination = endpoints[flag // 16, flag % 16, kind]
                queue.append((kind, (flag // 16, flag % 16, source, destination), ordinal))
            elif 'call @l12ub_' in text:
                queue.append(('delivery', int('_sub1(' in text), ordinal))
            elif actor and 'call @' in text:
                name = re.search(r'call @([\w]+)', text)[1]
                if name in vectors or name.startswith(('copy_ubuf_to_ubuf', 'store_ubuf_to_gm')):
                    queue.append(('fill' if text in fills else 'read', actor - 1, ordinal))
        queues.append(queue)
    # Observe each entry in its emitted order, including MTE3 readers when
    # storage is reused for outputs. Intra-core pipe ordering remains the
    # solver's responsibility; this is a cross-core protocol regression, not
    # an exhaustive hardware-pipeline emulator.
    required = {}
    for stream in (0, 1):
        operations = [(i, kind, it) for i, (kind, _, it) in enumerate(queues[stream+1])
                      if kind in ('fill', 'read')]
        for kind, key, ordinal in queues[0]:
            if kind == 'delivery' and key == stream:
                required[stream, ordinal] = {i for i, op, it in operations
                                             if it < ordinal or (op == 'fill' and it == ordinal)}
    done = [set(), set()]
    delivered = collections.Counter()
    tokens = set()
    positions = [0, 0, 0]
    rng = random.Random(seed)
    while any(positions[a] < len(queues[a]) for a in range(3)):
        runnable = [a for a in range(3) if positions[a] < len(queues[a]) and
                    (queues[a][positions[a]][0] != 'wait' or
                     queues[a][positions[a]][1] in tokens)]
        assert runnable, ('deadlock', positions, tokens)
        # Include the adversarial producer-first schedule, not just random ones.
        actor = min(runnable) if seed == 0 else rng.choice(runnable)
        index = positions[actor]
        kind, key, ordinal = queues[actor][index]
        positions[actor] += 1
        if kind == 'set':
            assert key not in tokens, ('binary event overwritten', key, ordinal)
            tokens.add(key)
        elif kind == 'wait':
            tokens.remove(key)
        elif kind == 'delivery':
            assert required[key, ordinal] <= done[key], ('delivery before final reader/initialization', key, ordinal)
            delivered[key, ordinal] += 1
        else:
            if kind == 'read':
                assert delivered[key, ordinal] == inputs, ('read before all input deliveries', key, ordinal)
            done[key].add(index)
    assert not tokens, ('undrained events', tokens)
    assert all(count == inputs for count in delivered.values()), delivered


def verify(text):
    definitions = {}
    for chunk in text.split('  func.func @')[1:]:
        if 'hivm.vector_function' in chunk.split('\n', 1)[0]:
            definitions[chunk.split('(', 1)[0]] = chunk
    # Identify initialization by physical storage, not geometry. Ordinary
    # fusion can leave a standalone intermediate fill with the same shape as
    # an input; it has no obligation to precede delivery into another buffer.
    entries = {}
    for core in ('aic', 'aiv'):
        chunks = [chunk for chunk in text.split('  func.func @')[1:]
                  if re.match(r'\w+_mix_' + core + r'\(', chunk)]
        assert len(chunks) == 1
        entries[core] = chunks[0]

    def ub_roots(body):
        constants = dict(re.findall(
            r'(%[\w]+) = llvm.mlir.constant\((-?\d+) : i64\)', body))
        roots = {}
        for value, address in re.findall(
                r'(%[\w]+) = hivm.hir.pointer_cast\((%[\w]+)\) : '
                r'memref<[^>]+#hivm.address_space<ub>>', body):
            assert address in constants, ('nonconstant fixture UB root', address)
            roots[value] = int(constants[address])
        return roots

    # This fixture's AIC UB views are the delivery destinations. Resolve each
    # pure-fill call operand on the AIV, retaining call-site identity even when
    # one outlined function is used for two different allocations.
    aic_roots = ub_roots(entries['aic'])
    aliases = dict(re.findall(
        r'(%[\w]+)[^=\n]*= memref.(?:cast|reinterpret_cast|extract_strided_metadata) '
        r'(%[\w]+)', entries['aic']))
    def delivery_root(value):
        seen = set()
        while value not in aic_roots:
            assert value not in seen and value in aliases, ('unresolved delivery', value)
            seen.add(value)
            value = aliases[value]
        return aic_roots[value]
    destinations = re.findall(r'call @l12ub_\w+\(%[\w]+, (%[\w]+)\)', entries['aic'])
    selected = {delivery_root(value) for value in destinations}
    assert selected == set(aic_roots.values()), 'fixture has non-delivery AIC UB roots'
    assert selected, 'fixture must expose physical delivery destinations'
    roots = ub_roots(entries['aiv'])
    pure_fills = {name for name, body in definitions.items()
                  if '.vdups.' in body and '.vld' not in body and '.plt.' not in body}
    fills = set()
    initialized = set()
    for line in entries['aiv'].splitlines():
        call = re.search(r'call @([\w]+)\(([^)]*)\)', line)
        if not call or call[1] not in pure_fills:
            continue
        operands = re.findall(r'%[\w]+', call[2])
        assert operands and all(value in roots for value in operands), (
            'unresolved fixture initialization storage', line)
        if any(roots[value] in selected for value in operands):
            fills.add(line.strip().split(' : ')[0])
            initialized.update(roots[value] for value in operands if roots[value] in selected)
    assert fills, 'fixture must retain original initialization VFs'
    assert initialized == selected, 'fixture must initialize every delivery root'
    inputs = len(re.search(r'input_args = array<i32: ([\d, ]+)>', text)[1].split(','))
    bm = int(re.search(r'tile_rows = (\d+)', text)[1])
    bn = int(re.search(r'tile_cols = (\d+)', text)[1])
    scenarios = 0
    for rows, cols, grid in [(128*bm, bn, 128), (128*bm+1, bn, 129),
                             (128*bm, bn*5//8, 128), (128*bm+1, bn-1, 129),
                             (128*bm, bn//4, 128), (128*bm, bn//8, 128),
                             (bm, bn, 1), (bm+1, bn, 2), (0, bn, 1)]:
        for physical in sorted({0, min((grid+1)//2, 28)-1}):
            traces = [trace(text, core, rows, cols, grid, physical, sub)
                      for core, sub in [('aic', 0), ('aiv', 0), ('aiv', 1)]]
            for seed in range(24):
                check_protocol(traces, fills, definitions, inputs, seed)
            if rows > 0 and rows % bm == 0 and cols == bn:
                assert not any(line in fills
                               for events in traces[1:] for _, line in events if 'call @' in line)
                # An initialization-only event must disappear on full tiles.
                # A coalesced event still owes one publication for storage reuse.
                for events in traces[1:]:
                    from collections import Counter
                    counts = Counter(it for it, line in events if it >= 0 and
                                     'sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>]' in line)
                    assert all(n <= 1 for n in counts.values()), counts
            scenarios += 1
    # Removing both endpoints is balanced but unsafe: the next delivery can
    # overwrite a live tile. Therefore mere set/wait counts are insufficient.
    for rows, cols in [(128*bm, bn), (128*bm+1, bn-1)]:
        traces = [trace(text, core, rows, cols, 128, 0, sub)
                  for core, sub in [('aic', 0), ('aiv', 0), ('aiv', 1)]]
        broken = [[event for event in events
                   if 'sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>]' not in event[1]
                   and 'WAIT.INTRA.BLOCKI' not in event[1]
                   and 'sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>]' not in event[1]]
                  for events in traces]
        try:
            check_protocol(broken, fills, definitions, inputs)
        except AssertionError:
            pass
        else:
            raise AssertionError('missing-release negative twin escaped')
    # Keep every event and every later reuse obligation, but move one real
    # selected-input fill behind readiness on the first partial tile. The
    # checker must reject the first delivery, not merely a later iteration.
    traces = [trace(text, core, bm, bn-1, 1, 0, sub)
              for core, sub in [('aic', 0), ('aiv', 0), ('aiv', 1)]]
    broken = [list(events) for events in traces]
    first_fill = next(i for i, (ordinal, line) in enumerate(broken[1])
                      if ordinal == 0 and line in fills)
    moved = broken[1].pop(first_fill)
    ready = next(i for i, (ordinal, line) in enumerate(broken[1])
                 if ordinal == 0 and 'sync_block_wait[<VECTOR>, <PIPE_MTE1>' in line)
    broken[1].insert(ready + 1, moved)
    try:
        check_protocol(broken, fills, definitions, inputs)
    except AssertionError as error:
        assert error.args[0] == ('delivery before final reader/initialization', 0, 0)
    else:
        raise AssertionError('late-first-initialization negative twin escaped')
    print(scenarios, 'actual CFG domains, 24 host schedules each; missing-release and late-first-initialization twins rejected')


if __name__ == '__main__':
    import sys
    text = Path(sys.argv[1]).read_text()
    verify(text)
    # Event allocation is not the oracle. A bijective renumbering of both
    # endpoints must preserve the verdict (including per-subblock offsets).
    renamed = []
    for line in text.splitlines():
        if 'sync_block_' in line:
            line = re.sub(r'flag = (\d+)', lambda m: 'flag = ' + str((int(m[1])+5)%16), line)
        elif 'INTRA.BLOCKI' in line:
            line = re.sub(r'sync_id = (\d+)', lambda m: 'sync_id = ' + str(int(m[1])//16*16 + (int(m[1])%16+5)%16), line)
        renamed.append(line)
    verify('\n'.join(renamed))
