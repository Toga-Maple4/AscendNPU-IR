"""Exercise recipient refinement and the dependencies it must preserve."""
import pathlib
import re
import subprocess
import sys

opt = sys.argv[1]
fixture = pathlib.Path(sys.argv[2])
result = subprocess.run([opt, str(fixture), '--hivm-graph-sync-solver'],
                        text=True, capture_output=True, check=True).stdout
functions = dict(re.findall(r'func.func @(\w+).*?\{\n(.*?)\n  }', result, re.S))
for name, barriers in {
    'different_peer': 0, 'same_peer': 1, 'partial_overlap': 1,
    'disjoint': 0, 'ordinary_unchanged': 1, 'three_inputs': 0,
    'inactive_peer': 0, 'intervening_peer': 1,
}.items():
    body = functions[name]
    assert body.count('pipe_barrier[<PIPE_MTE1>]') == barriers, (name, body)
# A non-L12UB operation has no proven recipient. Its UB access and the L1
# producer/consumer dependencies must continue through ordinary local GSS.
for name, edges in {
    'unknown_recipient': [('PIPE_MTE1', 'PIPE_MTE3'), ('PIPE_MTE3', 'PIPE_MTE1')],
    'bank_refill': [('PIPE_MTE2', 'PIPE_MTE1'), ('PIPE_MTE1', 'PIPE_MTE2')],
    'loop_bank_reuse': [('PIPE_MTE2', 'PIPE_MTE1'), ('PIPE_MTE1', 'PIPE_MTE2')],
}.items():
    body = functions[name]
    for src, dst in edges:
        for operation in ['set_flag', 'wait_flag']:
            assert f'{operation}[<{src}>, <{dst}>' in body, (name, operation, src, dst, body)
assert 'pipe_barrier[<PIPE_MTE1>]' in functions['loop_private_reuse']
print(f'{len(functions)} recipient/alias/ordinary/bank/domain controls passed')
