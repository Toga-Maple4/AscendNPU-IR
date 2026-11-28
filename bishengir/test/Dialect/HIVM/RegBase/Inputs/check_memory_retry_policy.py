"""Check final allocations, MB preservation and capacity-only diagnostics."""
from pathlib import Path
import re
import subprocess
import sys

compiler, fixture, directory = sys.argv[1:]
work = Path(directory)
work.mkdir(parents=True, exist_ok=True)
source = Path(fixture).read_text()


def run(name, width=32768, multibuffer=False, policy="", mixed=True, extra_fit=False):
    text = source.replace("32768", str(width))
    if not mixed:
        text = re.sub(r"  func.func @cube\(\).*?\n  }\n", "", text, flags=re.S)
    if multibuffer:
        for role in ("input", "output"):
            text = text.replace("// " + role.upper() + "_MARK",
                f"annotation.mark %{role} {{hivm.multi_buffer = 2 : i32}} : "
                f"memref<{width}xf32, #hivm.address_space<ub>>")
    if extra_fit:
        extra = source[source.index("  func.func private @compute"):].rstrip()
        assert extra.endswith("}")
        extra = extra[:-1].replace("32768", "1024")
        extra = extra.replace("@compute", "@compute_small")
        extra = extra.replace("@load_compute_store", "@small_after_recovery")
        text = text.rstrip()[:-1] + extra + "\n}\n"
    if policy:
        text = text.replace("module attributes {", "module attributes {" + policy + ", ")
    path = work / (name + ".mlir")
    path.write_text(text)
    result = subprocess.run([compiler, str(path),
        "--hacc-append-device-spec=target=Ascend950PR_9579",
        "--hivm-plan-memory-regbase", "--mlir-print-ir-after-failure"],
        capture_output=True, text=True)
    (work / (name + ".out")).write_text(result.stdout)
    (work / (name + ".err")).write_text(result.stderr)
    return result


# A current 128-KiB input and output need legal reuse even with MB off.
# The transformed retry budget must not suppress that recovery.
for name, policy in [("ordinary", ""),
                     ("transformed", "hivm.memory_plan_initial_attempts = 20 : i32")]:
    result = run(name, policy=policy)
    assert result.returncode == 0, result.stderr
    pointers = re.findall(r"hivm.hir.pointer_cast\(([^)]*)\)", result.stdout)
    assert len(pointers) == 2 and pointers[0] == pointers[1], result.stdout
    assert "hivm.memory_failure" not in result.stdout

# Both 64-KiB roles are double-buffered. Reuse must be available without
# dropping either two-slot annotation to let ordinary MB preempt L1.
result = run("preserve_mb_reuse", width=16384, multibuffer=True,
             policy="hivm.preserve_multibuffer")
assert result.returncode == 0, result.stderr
assert result.stdout.count("hivm.multi_buffer = 2") == 2, result.stdout

# A 128-KiB input alone cannot have two slots in 248 KiB. An unmarked mixed
# module may remove MB, but an admission attempt must fail with MB retained.
result = run("ordinary_mixed_mb_fallback", multibuffer=True)
assert result.returncode == 0, result.stderr
assert "hivm.multi_buffer" not in result.stdout
result = run("preserve_mb_overflow", multibuffer=True,
             policy="hivm.preserve_multibuffer")
assert result.returncode != 0
assert "ub overflow" in result.stderr and "hivm.memory_failure" in result.stderr
assert "hivm.multi_buffer = 2" in result.stderr

# The unmarked pure-vector planner still retains MB on failure: the change
# must not introduce a new unconditional ordinary MB-off fallback.
result = run("ordinary_pure_mb_overflow", multibuffer=True, mixed=False)
assert result.returncode != 0 and "ub overflow" in result.stderr
assert "hivm.multi_buffer = 2" in result.stderr
result = run("ordinary_pure_mb_reuse", width=16384, multibuffer=True, mixed=False)
assert result.returncode == 0, result.stderr
assert result.stdout.count("hivm.multi_buffer = 2") == 2, result.stdout

# Successful initial plans keep the less aggressive input/output separation.
result = run("initial_fit", width=1024, multibuffer=True,
             policy="hivm.preserve_multibuffer")
assert result.returncode == 0, result.stderr
pointers = re.findall(r"hivm.hir.pointer_cast\(([^)]*)\)", result.stdout)
assert len(pointers) == 2 and pointers[0] != pointers[1], result.stdout
# Recovery for one function must not mutate the pass option for later functions.
result = run("per_function_recovery", extra_fit=True)
assert result.returncode == 0, result.stderr
small = result.stdout.split("func.func @small_after_recovery", 1)[1]
pointers = re.findall(r"hivm.hir.pointer_cast\(([^)]*)\)", small)
assert len(pointers) == 2 and pointers[0] != pointers[1], result.stdout
print("memory retry policy: reuse recovery, MB retention and initial fit passed")
