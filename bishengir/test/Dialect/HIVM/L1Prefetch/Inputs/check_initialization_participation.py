"""Interpret only saved entry scalar control flow; never execute device code.

Unsupported predicates fail rather than becoming assumed true. Memory/vector ops
are observed, not executed. This checks branch participation, not device timing
or the semantics of memory/vector helpers.
"""
import re
from pathlib import Path


def trace(text, core, rows, cols, grid, physical, sub=0):
    name=f'_weighted_layer_norm_fwd_mix_{core}'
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

if __name__=='__main__':
    import sys
    t=Path(sys.argv[1]).read_text()
    bm=int(re.search(r'tile_rows = (\d+)',t)[1])
    bn=int(re.search(r'tile_cols = (\d+)',t)[1])
    for rows,cols in [(128*bm,bn),(128*bm+1,bn),(128*bm,bn*5//8),
                      (128*bm+1,bn-1),(bm,bn),(bm+1,bn)]:
        grid=(rows+bm-1)//bm
        count=0
        for physical in range(min((grid+1)//2,28)):
            counts=[]
            for core,sub in [('aic',0),('aiv',0),('aiv',1)]:
                events=trace(t,core,rows,cols,grid,physical,sub)
                counts.append([iteration for iteration,e in events if ('sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 0' in e if core=='aic' else 'sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>] flag = 0' in e)])
            assert counts[0]==counts[1]==counts[2],(rows,cols,physical,counts)
            count+=len(counts[0])
        if rows%bm==0 and cols==bn:assert count==0,(rows,cols,count)
        else:assert count>0,(rows,cols,count)
        print(rows,cols,'pair init events',count,'matched all participants')
