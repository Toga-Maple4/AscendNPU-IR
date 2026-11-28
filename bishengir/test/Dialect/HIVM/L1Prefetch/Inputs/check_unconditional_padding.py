"""Prove that unconditional initialization keeps the same ordering obligations."""
import pathlib, subprocess, sys
source = pathlib.Path(sys.argv[1]).read_text()
opt = sys.argv[2]
fill = "    linalg.fill ins(%cst_0 : bf16) outs(%alloc : memref<8x4096xbf16>)\n"
assert source.count(fill) == 1
copy = next(line for line in source.splitlines(True) if "memref.copy " in line)
variants = [
    ("missing", source.replace(fill, ""), "program_observable_or_unproved_padding"),
    ("late", source.replace(fill, "").replace(copy, copy + fill), "program_unproved_initialization_order"),
    ("duplicate", source.replace(fill, fill + fill), "program_unproved_padding"),
]
for name, text, reason in variants:
    result = subprocess.run([opt, "--l1-prefetch-analyze"], input=text, text=True, capture_output=True)
    assert result.returncode == 0, (name, result.stderr)
    assert f'l1_prefetch_ps.reject_reason = "{reason}"' in result.stdout, (name, result.stdout)
    assert "l1_prefetch_ps.proof" not in result.stdout, name
print("unconditional padding: missing, late, duplicate initialization rejected")

# A computed scalar keeps the pre-existing tensor reconstruction path. Its
# computation stays in the AIV body, rather than becoming an early address root.
computed = source.replace(fill, '    %computed_pad = arith.truncf %arg5 : f32 to bf16\n' + fill.replace('%cst_0', '%computed_pad'))
result = subprocess.run([opt, '--l1-prefetch-analyze', '--l1-prefetch-normalize'], input=computed, text=True, capture_output=True)
assert result.returncode == 0, result.stderr
assert 'program_split.transformed' in result.stdout
assert 'tensor.insert_slice' in result.stdout
assert 'arith.truncf %arg5 : f32 to bf16' in result.stdout
print('computed scalar keeps unconditional tensor reconstruction')
