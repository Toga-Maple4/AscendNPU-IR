#!/usr/bin/env python3
"""Check the terminal two-consumer drain in compiler-emitted AIC LLVM IR."""
import pathlib
import re
import sys


def check(text):
    functions = re.findall(r"^define .*?@[^\n]*mix_aic[^\n]*\{\n(.*?)^}", text,
                           re.M | re.S)
    assert len(functions) == 1, "expected one AIC entry"
    blocks = {"entry": []}
    current = "entry"
    for line in functions[0].splitlines():
        label = re.match(r"^([\w.]+):", line)
        if label:
            current = label[1]
            blocks[current] = []
        blocks[current].append(line)
    blocks = {name: "\n".join(lines) for name, lines in blocks.items()}
    edges = {name: re.findall(r"label %([\w.]+)", body)
             for name, body in blocks.items()}
    candidates = []
    for name, body in blocks.items():
        loads = re.findall(r"(%[\w.]+) = load volatile i32, ptr addrspace\(11\) (.*?), align", body)
        if name not in edges[name] or len(loads) != 2:
            continue
        assert loads[0][1] != loads[1][1], "drain must read distinct consumers"
        comparisons = []
        expected = []
        for value, _ in loads:
            match = re.search(r"(%[\w.]+) = icmp eq i32 " + re.escape(value) + r", ([^\n]+)", body)
            assert match, "each release word must match the final generation"
            comparisons.append(match[1])
            expected.append(match[2])
        assert expected[0] == expected[1], "consumer drain generations differ"
        both = re.search(r"(%[\w.]+) = and i1 " + re.escape(comparisons[0]) + r", " + re.escape(comparisons[1]), body)
        assert both, "drain must require both releases"
        pending = re.search(r"(%[\w.]+) = icmp eq i1 " + re.escape(both[1]) + r", false", body)
        assert pending, "drain must loop while either release is pending"
        assert re.search(r"br i1 " + re.escape(pending[1]) + r", label %" + re.escape(name) + r", label %", body)
        candidates.append(name)
    assert len(candidates) == 1, "missing or ambiguous terminal drain"
    drain = candidates[0]
    # Removing the drain must make every return unreachable from the entry.
    seen, work = set(), ["entry"]
    while work:
        name = work.pop()
        if name == drain or name in seen:
            continue
        seen.add(name)
        assert "ret void" not in blocks[name], "AIC exit bypasses terminal drain"
        work.extend(edges[name])
    assert any("ret void" in body for body in blocks.values()), "missing AIC return"
    return drain


if __name__ == "__main__":
    for path in sys.argv[1:]:
        check(pathlib.Path(path).read_text())
    print("Final AIC drain retained: both consumers, volatile polling, no bypass")
