from pathlib import Path
import subprocess,sys
path,opt=sys.argv[1:];original=Path(path).read_text()
def check(source,reason=None):
 cmd=[opt,'--l1-prefetch-analyze=ordinary-auto-blockify=true']
 if reason is None:cmd.append('--l1-prefetch-normalize')
 p=subprocess.run(cmd,input=source,text=True,capture_output=True)
 assert p.returncode==0,p.stderr
 if reason:assert 'l1_prefetch_ps.reject_reason = "'+reason+'"' in p.stdout,p.stdout
 else:
  assert 'ancestor_loop = 1 : i32' in p.stdout
  assert p.stdout.count('memref.load ')==3
  assert p.stdout.count('was_bool_to_int8 = true')==4
  assert 'program_split.ancestor_alias_source' in p.stdout
  assert 'program_split.ancestor_alias_target' in p.stdout
check(original)
check(original.replace('to %arg10 step %c16384_i32', 'to %arg18 step %c16384_i32'), 'program_loop_unproved_uniform_inner_domain')
# An address depending on an original scalar payload read cannot move to AIC.
source=original.replace('%16 = arith.muli %arg21, %arg12 : i32','%scalar_address = arith.fptosi %12 : f32 to i32\n      %16 = arith.muli %scalar_address, %arg12 : i32')
check(source,'program_unmodelled_access_dependency')
# A tensor prefix derived from shaped input needs storage-carrying joins; the
# scalar-only skeleton must reject before mutation rather than add UB copies.
source=original.replace('%19 = linalg.fill ins(%12 : f32) outs(%0 : tensor<16384xf32>) -> tensor<16384xf32>', '%19 = arith.addf %4, %4 : tensor<16384xf32>')
check(source,'program_loop_unpreservable_prefix_storage')
print('PASS nested original scalar prefix, bool acquisition attrs, and movement/storage negatives')


# A step defined inside the guarded prefix cannot be replaced by an inactive
# scalar zero. The preflight rejects before balancing changes any operations.
source = original.replace('    %c16384_i32 = arith.constant 16384 : i32\n', '')
source = source.replace('      scf.for %arg22 =', '      %c16384_i32 = arith.constant 16384 : i32\n      scf.for %arg22 =')
check(source, 'program_loop_unpreservable_prefix_storage')


# A tensor remainder is original computation with shaped reads, including
# when its divisor happens to be constant. It must not become inactive work.
for operation in ('remsi', 'remui'):
    for divisor in (0, 3):
        source = original.replace('    %0 = tensor.empty()',
            f'    %numerator = arith.constant dense<7> : tensor<16384xi32>\n'
            f'    %denominator = arith.constant dense<{divisor}> : tensor<16384xi32>\n'
            '    %0 = tensor.empty()', 1)
        source = source.replace('      scf.for %arg22 =',
            f'      %remainder = arith.{operation} %numerator, %denominator : tensor<16384xi32>\n'
            '      scf.for %arg22 =', 1)
        source = source.replace('        %22 = arith.index_cast',
            '        %observe_remainder = tensor.extract %remainder[%c0] : tensor<16384xi32>\n'
            '        %22 = arith.index_cast', 1)
        check(source, 'program_loop_unpreservable_prefix_storage')
