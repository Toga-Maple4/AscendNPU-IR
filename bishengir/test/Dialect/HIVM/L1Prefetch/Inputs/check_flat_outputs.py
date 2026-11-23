"""Extend a real flat TTAdapter input; verify every output's ownership and padding."""
from pathlib import Path
import subprocess
import sys

source=Path(sys.argv[1]).read_text()
opt,compile_tool,output=sys.argv[2:]
source=source.replace('%arg5: i32','%extra: memref<?xf16> {tt.tensor_kind = 1 : i32}, %arg5: i32',1)
store=next(line for line in source.splitlines() if 'bufferization.materialize_in_destination' in line)
extra='''    %out2 = memref.reinterpret_cast %extra to offset: [%4], sizes: [32768], strides: [1] : memref<?xf16> to memref<32768xf16, strided<[1], offset: ?>>
    %slice2 = tensor.extract_slice %24[0] [%9] [1] : tensor<32768xf16> to tensor<?xf16>
    %dest2 = memref.subview %out2[0] [%9] [1] : memref<32768xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %slice2 in writable %dest2 : (tensor<?xf16>, memref<?xf16, strided<[1], offset: ?>>) -> ()'''
source=source.replace(store,store+'\n'+extra)
def check(text,reason=None):
    flags=['--l1-prefetch-analyze']+([] if reason else ['--l1-prefetch-normalize'])
    result=subprocess.run([opt,*flags],input=text,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    if reason:
        assert f'l1_prefetch_ps.reject_reason = "{reason}"' in result.stdout,result.stdout
        assert 'program_split.transformed' not in result.stdout
    else:
        assert 'program_split.transformed' in result.stdout,result.stdout
        assert 'output_arg = 5' in result.stdout,result.stdout
        assert result.stdout.count('bufferization.materialize_in_destination')==2,result.stdout
check(source)
# One bounded tensor may feed two distinct output pointers; no duplicate-slice rule.
shared=source.replace('    %slice2 = tensor.extract_slice %24[0] [%9] [1] : tensor<32768xf16> to tensor<?xf16>\n','').replace('materialize_in_destination %slice2','materialize_in_destination %extracted_slice')
check(shared)
check(source.replace('reinterpret_cast %extra to','reinterpret_cast %arg2 to'),'flat_unproved_disjoint_pointers')
check(source.replace('reinterpret_cast %extra to','reinterpret_cast %arg3 to'),'flat_unproved_disjoint_pointers')
check(source.replace('%out2 = memref.reinterpret_cast %extra to offset: [%4]', '%out2 = memref.reinterpret_cast %extra to offset: [%c32768]'),'flat_unproved_store_partition')
check(source.replace('%slice2 = tensor.extract_slice %24[0] [%9]', '%slice2 = tensor.extract_slice %24[0] [%c32768]'),'flat_unproved_store_partition')
# Full compilation, sidecar and physical lifetime facts must survive acceptance.
path=Path(output+'.mlir');path.write_text(source)
command=[compile_tool,str(path),'--target=Ascend950PR_9579','--enable-lib-call-no-inline=false',
         '--enable-hfusion-compile=true','--enable-hivm-compile=true','--enable-triton-kernel-compile=true',
         '--enable-auto-blockify-loop=true','--enable-auto-multi-buffer=true','--enable-program-split-mix=true',
         '--enable-vf-fusion=true','--enable-auto-bind-sub-block=true',
         '--limit-auto-multi-buffer-of-local-buffer=no-limit','--enable-vf-merge-level=1','-o',output]
result=subprocess.run(command,text=True,capture_output=True)
assert result.returncode==0,result.stderr
import json
contract=json.loads(Path(output+'.program_split.json').read_text())
assert contract['kind']=='split_mix_half_grid',contract
assert contract['guard']['kind']=='flat_tiles',contract
print('flat multiple-output proof, normalization and compilation passed')
