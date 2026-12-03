"""The heterogeneous reservation rejection must fall back to an ordinary
executable with the named reason, without fabricated split metadata."""
import json
from pathlib import Path
import sys

binary = Path(sys.argv[1])
sidecar = Path(str(binary) + ".program_split.json")
assert sidecar.exists(), "missing program-split sidecar"
contract = json.loads(sidecar.read_text())
assert contract["kind"] == "ordinary", contract
assert contract["reason"] == sys.argv[2], contract
assert "guard" not in contract, contract
