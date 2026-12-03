"""Host-only regression of initialization event identity, not a DMA simulator."""
import pathlib
import subprocess
import sys

opt, source = sys.argv[1:]
text = pathlib.Path(source).read_text()

def run(ir):
    return subprocess.run([opt, "--l1-prefetch-balance-sync"], input=ir,
                          text=True, capture_output=True)

for flag in [2, 5, 11]:
    ir = text.replace("flag = 5", f"flag = {flag}")
    result = run(ir)
    assert result.returncode == 0, result.stderr
    cube, vector = result.stdout.split("func.func @vector")
    assert cube.count("hivm.hir.sync_block_wait") == 1, cube
    assert vector.count("hivm.hir.sync_block_set") == 1, vector
    assert vector.count("hivm.hir.vbrc") == 2, vector
    assert vector.rindex("hivm.hir.vbrc") < vector.index("hivm.hir.sync_block_set")
    assert f"flag = {flag}" in cube and f"flag = {flag}" in vector
    # Another dependency on the same event is not redundant initialization.
    point = "      annotation.mark %buf"
    unrelated = f"      hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = {flag}\n"
    for annotation in ["", " {test.other_dependency}"]:
        event = unrelated.replace("sync_block_wait[", "sync_block_wait" + annotation + "[")
        bad = run(ir.replace(point, event + point, 1))
        assert bad.returncode != 0
        assert "L1 initialization event also names another dependency" in bad.stderr, bad.stderr
print("initialization event coalescing: all fills retained; three event identities; unrelated-use negative")
