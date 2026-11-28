"""Full overwrite discharges initialization only before the original read."""
import pathlib, subprocess, sys
source = pathlib.Path(sys.argv[1]).read_text()
copy = next(line for line in source.splitlines(True) if 'memref.copy ' in line)
tensor = next(line for line in source.splitlines(True) if 'bufferization.to_tensor ' in line)
late = source.replace(copy, '').replace(tensor, tensor + copy)
result = subprocess.run([sys.argv[2], '--l1-prefetch-analyze'], input=late, text=True, capture_output=True)
assert result.returncode == 0, result.stderr
assert 'program_unproved_initialization_order' in result.stdout
assert 'l1_prefetch_ps.proof' not in result.stdout
# Distinct public pointers remain required even when the copy covers all storage.
alias = source.replace('ascend.memory.pointer_args_noalias, ', '')
result = subprocess.run([sys.argv[2], '--l1-prefetch-analyze'], input=alias, text=True, capture_output=True)
assert result.returncode == 0, result.stderr
assert 'l1_prefetch_ps.reject_reason' in result.stdout
assert 'l1_prefetch_ps.proof' not in result.stdout
print('late full copy and absent no-alias premise rejected')
