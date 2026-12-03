"""Prefer separate selected inputs, with unchanged legal capacity recovery."""
from pathlib import Path
import json
import re
import subprocess
import sys

compiler, fixture, directory = sys.argv[1:]
work = Path(directory)
work.mkdir(parents=True, exist_ok=True)
source = Path(fixture).read_text()
records = []


def run(name, *, width=16384, selected=True, transformed=True, chain=False,
        aggressive=False, local_load=False, illegal=False, view=False):
    text = source
    if not selected:
        text = re.sub(r"      annotation.mark %input.*\n", "", text)
    if not transformed:
        text = text.replace("program_split.transformed, ", "")
    if local_load:
        line = "      hivm.hir.load ins(%src : memref<16384xf32, #hivm.address_space<gm>>) outs(%input : memref<16384xf32, #hivm.address_space<ub>>)\n"
        text = text.replace("      func.call @compute", line + "      func.call @compute")
    if view:
        text = text.replace("      annotation.mark %input", "      %view = memref.cast %input : memref<16384xf32, #hivm.address_space<ub>> to memref<?xf32, #hivm.address_space<ub>>\n      annotation.mark %view")
        text = text.replace("hivm.sync_memory_read_id = 0 : i32} : memref<16384xf32", "hivm.sync_memory_read_id = 0 : i32} : memref<?xf32")
    if chain:
        alloc = "      %output = memref.alloc() : memref<16384xf32, #hivm.address_space<ub>>"
        text = text.replace(alloc, alloc + "\n      %intermediate = memref.alloc() : memref<16384xf32, #hivm.address_space<ub>>")
        call = next(line for line in text.splitlines() if "func.call @compute(" in line)
        text = text.replace(call, call.replace("%input, %output", "%input, %intermediate") + "\n" + call.replace("%input, %output", "%intermediate, %output"))
    if illegal:
        write = next(line for line in text.splitlines() if "vector.transfer_write %sum" in line)
        # A second input read after the output write makes sharing semantically
        # invalid even when the performance-only preference is disabled.
        extra = "\n      %again = vector.transfer_read %input[%i], %pad {in_bounds = [true]} : memref<16384xf32, #hivm.address_space<ub>>, vector<64xf32>\n      %twice = arith.addf %again, %sum : vector<64xf32>\n" + write.replace("%sum,", "%twice,")
        text = text.replace(write, write + extra)
    text = text.replace("16384", str(width))
    path = work / (name + ".mlir")
    path.write_text(text)
    option = "--hivm-plan-memory-regbase" + ("=disable-vf-reachable-check=true" if aggressive else "")
    result = subprocess.run([compiler, str(path),
        "--hacc-append-device-spec=target=Ascend950PR_9579", option,
        "--mlir-print-ir-after-failure"], text=True, capture_output=True)
    (work / (name + ".out")).write_text(result.stdout)
    (work / (name + ".err")).write_text(result.stderr)
    pointers = re.findall(r"hivm.hir.pointer_cast\(([^)]*)\)", result.stdout)
    records.append(dict(case=name, returncode=result.returncode, pointers=pointers))
    return result, pointers


for name, options in [("selected_fit", {}), ("selected_view_fit", dict(view=True))]:
    result, pointers = run(name, **options)
    assert result.returncode == 0, result.stderr
    assert len(pointers) == 2 and pointers[0] != pointers[1], result.stdout

for name, options in [
    ("unselected_input", dict(selected=False)),
    ("ordinary_mix", dict(transformed=False)),
    ("explicit_aggressive", dict(aggressive=True)),
    ("capacity_recovery", dict(width=32768)),
]:
    result, pointers = run(name, **options)
    assert result.returncode == 0, result.stderr
    assert len(pointers) == 2 and pointers[0] == pointers[1], result.stdout
    assert "hivm.memory_failure" not in result.stdout

# The original ordinary MTE2 preference is unchanged.
result, pointers = run("ordinary_mte2", selected=False, transformed=False, local_load=True)
assert result.returncode == 0, result.stderr
assert len(pointers) == 2 and pointers[0] != pointers[1], result.stdout

# The pointer order follows allocation order: input, output, intermediate.
result, pointers = run("intermediate_provenance", chain=True)
assert result.returncode == 0, result.stderr
assert len(pointers) == 3 and pointers[0] == pointers[2] != pointers[1], result.stdout
result, pointers = run("intermediate_recovery", chain=True, width=32768)
assert result.returncode == 0, result.stderr
assert len(pointers) == 3 and len(set(pointers)) == 1, result.stdout

# Aggressive recovery is permission to relax a performance preference, not the
# VF's read-before-write legality proof. This pair cannot share at 256 KiB.
result, _ = run("illegal_alias", width=32768, aggressive=True, illegal=True)
assert result.returncode != 0 and "ub overflow" in result.stderr, result.stderr
(work / "results.json").write_text(json.dumps(records, indent=2) + "\n")
print("L1 reuse preference: separate fit, provenance, recovery and ordinary controls passed")
