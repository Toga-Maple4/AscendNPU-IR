"""Exercise retry ordering and stale-plan rejection with the unchanged GELU input."""
import json
from pathlib import Path
import subprocess
import sys

compiler, fixture, work = sys.argv[1:]
work = Path(work)
work.mkdir(parents=True, exist_ok=True)
source = Path(fixture).read_text()
options = ["--target=Ascend950PR_9579", "--enable-lib-call-no-inline=false",
           "--enable-hfusion-compile=true", "--enable-hivm-compile=true",
           "--enable-triton-kernel-compile=true", "--enable-auto-blockify-loop=true",
           "--enable-auto-multi-buffer=true", "--enable-program-split-mix=true"]

def compile_case(name, text, *, split=True, multibuffer=True):
    path = work / (name + ".mlir")
    output = work / (name + ".o")
    path.write_text(text)
    case_options = [option for option in options if not option.startswith(
        ("--enable-program-split-mix=", "--enable-auto-multi-buffer="))]
    case_options += [f"--enable-program-split-mix={str(split).lower()}",
                     f"--enable-auto-multi-buffer={str(multibuffer).lower()}",
                     f"--save-temps={work / (name + '-ir')}"]
    result = subprocess.run([compiler, str(path), *case_options, "-o", str(output)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (work / (name + ".log")).write_text(result.stdout)
    return result, output, Path(str(output) + ".program_split.json")

# Normal eligibility: exhaust MB-preserving recovery before New-L1.
result, output, sidecar = compile_case("eligible", source)
assert result.returncode == 0, result.stdout
assert output.exists()
accepted = json.loads(sidecar.read_text())
assert accepted["kind"] == "split_mix_half_grid", accepted
first = result.stdout.index("trying ordinary MB with reuse and fusion recovery")
second = result.stdout.index("trying New-L1 after UB failure and confirmed selected-input multibuffering")
fusion = result.stdout.index("retrying ordinary MB with all-op fusion")
analysis = result.stdout.index("analyzing candidate after ordinary MB UB failure")
assert first < fusion < analysis < second
assert result.stdout.count("analyzing candidate") == 1
assert "set enable-auto-multi-buffer to false" not in result.stdout

# Remove only the semantic premise. Work, dtype, tile and grid stay unchanged.
assert source.count("ascend.memory.pointer_args_noalias,") == 1
result, output, sidecar = compile_case(
    "ineligible", source.replace("ascend.memory.pointer_args_noalias,", ""))
assert result.returncode == 0, result.stdout
assert output.exists()
ordinary = json.loads(sidecar.read_text())
assert ordinary["kind"] == "ordinary", ordinary
assert ordinary["reason"] == "missing_pointer_noalias_contract", ordinary
assert ordinary["compile_options"]["enable_auto_multi_buffer"] is False, ordinary
assert "trying New-L1 after UB failure and confirmed selected-input multibuffering" not in result.stdout
assert "set enable-auto-multi-buffer to false" in result.stdout

# MB-off fallback must use the original tuning and pristine source, rather
# than the AllOp tuning or partially rewritten IR from failed ordinary attempts.
fallback_ir = (work / "ineligible-ir/module.hivm.opt.mlir").read_text()
result, output, sidecar = compile_case("direct-mb-off",
    source.replace("ascend.memory.pointer_args_noalias,", ""),
    split=False, multibuffer=False)
assert result.returncode == 0, result.stdout
assert not sidecar.exists()
assert fallback_ir == (work / "direct-mb-off-ir/module.hivm.opt.mlir").read_text()
for marker in ("hivm.preserve_multibuffer", "hivm.memory_plan_initial_attempts"):
    assert marker not in fallback_ir

# Invalid source-supplied plan is an error, never an ordinary fallback.
result, output, sidecar = compile_case(
    "spoofed", source.replace("ascend.memory.pointer_args_noalias,",
        "ascend.memory.pointer_args_noalias, program_split.plan_version = 1 : i32,"))
assert result.returncode != 0
assert "preexisting_program_split_plan" in result.stdout
assert "set enable-auto-multi-buffer to false" not in result.stdout
assert not output.exists()
assert not sidecar.exists()
print("New-L1 retry ordering, ordinary fallback and invalid-plan rejection passed")
