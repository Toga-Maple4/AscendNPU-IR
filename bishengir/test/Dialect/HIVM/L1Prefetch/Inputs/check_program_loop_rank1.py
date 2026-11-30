"""Exact peer domains, scalar induction proofs, and clean rejection twins."""
from pathlib import Path
import subprocess
import sys

fixture, opt = sys.argv[1:]
original = Path(fixture).read_text()

def check(source, reason=None, provenance=True):
    result = subprocess.run([opt, '--l1-prefetch-analyze=ordinary-auto-blockify=' + str(provenance).lower()] + ([] if reason else ['--l1-prefetch-normalize']),
                            input=source, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    if reason is None:
        assert 'program_loop = 1 : i32' in result.stdout, result.stdout
        assert '-> (i64, i64, i64, i64, tensor<64x32xf32>)' in result.stdout
    else:
        assert f'l1_prefetch_ps.reject_reason = "{reason}"' in result.stdout, result.stdout
        assert 'program_split.transformed' not in result.stdout
        assert 'hivm.hir.load' not in result.stdout

check(original)
for upper in ('%c0_i32', '%c1_i32'):
    check(original.replace('to %arg8 step %c1_i32', f'to {upper} step %c1_i32'))
check(original.replace('to %arg8 step %c1_i32', 'to %arg12 step %c1_i32'))
# Actual peer bounds, including wrapped/negative spans, are now evaluated
# separately. No symbolic positive-span equivalence is assumed.
for operation in ('arith.addi', 'arith.subi'):
    source = original.replace('    %c32 =',
        f'    %translated_end = {operation} %arg12, %arg8 : i32\n    %c32 =', 1)
    source = source.replace('= %c0_i32 to %arg8 step %c1_i32',
                            '= %arg12 to %translated_end step %c1_i32')
    check(source)
check(original.replace('arith.addi %arg16, %c128_i64',
                       'arith.muli %arg16, %c128_i64'),
      'program_unmodelled_access_dependency')
check(original.replace('ascend.memory.pointer_args_noalias, ', ''),
      'missing_pointer_noalias_contract')
# In-place copies stay in ordinary AIV order and cannot be selected.
check(original.replace('memref.reinterpret_cast %arg2 ',
                       'memref.reinterpret_cast %arg5 '))
check(original.replace('memref.reinterpret_cast %arg4 ',
                       'memref.reinterpret_cast %arg5 '))
source = original
for arg in (2, 3, 4):
    source = source.replace(f'memref.reinterpret_cast %arg{arg} ',
                            'memref.reinterpret_cast %arg5 ')
check(source, 'program_no_readonly_selected_input')
check(original, 'program_loop_missing_ordinary_blockify_provenance', provenance=False)
check(original.replace('parallel_mode = "simd"', 'parallel_mode = "simd", auto_blockify_size = 2 : i32'),
      'program_loop_unsupported_ordinary_blockify_size')
check(original.replace('module attributes {',
      'module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"VECTOR_CORE_COUNT", 55 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>>>, ', 1),
      'program_loop_unproved_ordinary_core_ratio')
print('stateful-loop address, effects, execution-domain and ordinary-order checks passed')

source = original.replace('    %c32 =', '    %floatBound = arith.fptosi %arg6 : f32 to i32\n    %c32 =', 1)
check(source.replace('to %arg8 step %c1_i32', 'to %floatBound step %c1_i32'),
      'program_loop_unreproducible_execution_domain')

for flag in ('nsw', 'nuw'):
    check(original.replace('arith.addi %arg16, %c128_i64 : i64',
                           f'arith.addi %arg16, %c128_i64 overflow<{flag}> : i64'),
          'program_unmodelled_access_dependency')


# Exact scalar conditional bounds retain both branches, including a division
# that is valid only in the original nonzero branch. No select speculation.
conditional = """    %nonzero = arith.cmpi ne, %arg12, %c0_i32 : i32
    %conditional_bound = scf.if %nonzero -> (i32) {
      %quotient = arith.divsi %arg8, %arg12 : i32
      scf.yield %quotient : i32
    } else {
      scf.yield %c0_i32 : i32
    }
"""
source = original.replace('    %0 = tensor.empty()', conditional + '    %0 = tensor.empty()', 1)
check(source.replace('to %arg8 step %c1_i32', 'to %conditional_bound step %c1_i32'))
# State/payload remains unchanged if SSBUF's virtual-reader release cannot
# certify per-iteration lifetimes: reject before normalization.
r = subprocess.run([opt, '--l1-prefetch-trial-ssbuf-release',
                    '--l1-prefetch-analyze=ordinary-auto-blockify=true'],
                   input=original, text=True, capture_output=True)
assert r.returncode == 0 and 'program_loop_unsupported_ssbuf_release' in r.stdout
assert 'program_split.transformed' not in r.stdout
