"""Full-driver boundary: computed interior padding rejects before transformation."""
from pathlib import Path
import json
import runpy
import subprocess
import sys

source, opt, compiler, directory = sys.argv[1:]
checker = Path(__file__).with_name("check_interior_rectangle.py")
sys.argv = [str(checker), source, opt]
fixtures = runpy.run_path(str(checker))
output = Path(directory)
output.mkdir(parents=True, exist_ok=True)
flags = """--target=Ascend950PR_9579 --enable-lib-call-no-inline=false
--enable-hfusion-compile=true --enable-hivm-compile=true
--enable-triton-kernel-compile=true --enable-auto-blockify-loop=true
--enable-auto-multi-buffer=true --enable-program-split-mix=true
--enable-vf-fusion=true --enable-auto-bind-sub-block=true
--limit-auto-multi-buffer-of-local-buffer=no-limit --enable-vf-merge-level=1""".split()
for name in ("argument_pad", "entry_pad"):
    source_path = output / (name + ".mlir")
    source_path.write_text(fixtures[name])
    binary = output / name
    result = subprocess.run([compiler, str(source_path), *flags, "-o", str(binary)],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert Path(str(binary) + ".o").is_file()
    contract = json.loads(Path(str(binary) + ".program_split.json").read_text())
    if name == "argument_pad":
        assert contract["kind"] == "ordinary", contract
        assert contract["reason"] == "program_computed_padding_offset_reconstruction_unsupported", contract
        assert "trying New-L1 after" not in result.stderr, result.stderr
    else:
        assert contract["kind"] == "split_mix_half_grid", contract
        assert contract["guard"]["kind"] == "program_tiles", contract
