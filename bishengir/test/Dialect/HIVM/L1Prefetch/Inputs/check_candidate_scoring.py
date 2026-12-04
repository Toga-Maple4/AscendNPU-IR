"""Dynamic candidate costs use actual IR and preserve this fixture's admission."""
import json
from pathlib import Path
import subprocess
import sys

opt, directory = sys.argv[1], Path(sys.argv[2])
source = (directory / 'Inputs/score-row-reduction.mlir').read_text()


def analyze(text):
    p = subprocess.run([opt, '--l1-prefetch-analyze=ordinary-auto-blockify=true'],
                       input=text, text=True, capture_output=True)
    assert p.returncode == 0, p.stderr
    prefix = '[program-split-profitability] '
    records = [json.loads(line[len(prefix):]) for line in p.stderr.splitlines()
               if line.startswith(prefix)]
    assert len(records) == 1, p.stderr
    record = records[0]
    assert record['decision'] == 'unknown' and record['compute_score'] is None
    assert 'l1_prefetch_ps.accepted' in p.stdout
    assert 'candidate' not in p.stdout
    return record['candidate']


score = analyze(source)
# 1024*16/64 multiply issue units plus 1024 horizontal sums; two FP32 inputs.
assert score['work'] == 1280 and score['reduction_score'] == 10, score
assert score['mode'] == 'advisory' and score['threshold'] == 40
assert score['version'] == 2
assert len(score['geometry']['inputs']) == 2
assert isinstance(score['geometry']['nodes'], list)
assert all(isinstance(inp[key], int) for inp in score['geometry']['inputs']
           for key in ('rows', 'cols'))
renamed = analyze(source.replace('@row_reduction', '@unrelated_name'))
assert renamed == score
maximum = analyze(source.replace('arith.addf %in, %init', 'arith.maximumf %in, %init'))
assert maximum['work'] == 1280
unknown = analyze(source.replace('arith.addf %in, %init', 'arith.mulf %in, %init'))
assert 'work' not in unknown
assert unknown['work_reason'] == 'unsupported_reduction_cost_or_geometry'
# Sub-register BF16 reductions can lower differently; they remain unknown.
bf16 = analyze(source.replace('f32', 'bf16'))
assert 'work' not in bf16 and 'reduction_score' not in bf16
assert 'conditional_bf16_work' not in bf16

# A5 promotes the same-shape multiply and trailing sum to FP32. Check complete
# vector geometries, including one absent from the benchmark presets.
import re
for rows, cols in [(256, 128), (128, 256), (256, 64), (192, 192), (96, 128)]:
    text = source
    text = re.sub(r'(?<!\d)1024(?!\d)', str(rows), text)
    text = re.sub(r'(?<!\d)16(?!\d)', str(cols), text).replace('f32', 'bf16')
    candidate = analyze(text)
    expected = rows * cols / 64 * 4 + (rows + 63) // 64
    assert candidate['work'] == expected, candidate
    assert candidate['reduction_score'] == expected / (rows * cols * 4 / 1024)
    assert analyze(text.replace('@row_reduction', '@different_name')) == candidate
    repeated = analyze(text.replace('arith.mulf %18, %19', 'arith.mulf %18, %18'))
    assert repeated['work'] == expected - rows * cols / 64, repeated
    assert repeated['reduction_score'] == repeated['work'] / (rows * cols * 4 / 1024), repeated
    assert abs(candidate['reduction_score'] - repeated['reduction_score'] - 4) < 1e-12
    for negative in [
        text.replace('bf16', 'f16'),
        text.replace('arith.addf %in, %init', 'arith.maximumf %in, %init'),
        text.replace('%22 = linalg.fill ins(%cst', '%one = arith.constant 1.000000e+00 : bf16\n    %22 = linalg.fill ins(%one'),
        text.replace('arith.mulf %18, %19', 'arith.addf %18, %19'),
        text.replace('    %21 = tensor.empty()',
                     '    %%extra = arith.addf %%20, %%20 : tensor<%dx%dxbf16>\n    %%21 = tensor.empty()' % (rows, cols)),
    ]:
        rejected = analyze(negative)
        assert 'work' not in rejected, rejected
print('candidate reduction and evidence-boundary checks passed')

# Exercise the passes owning the promotion contract, not a duplicate lowering.
p = subprocess.run([opt, '--convert-arith-to-hfusion',
                    '--hfusion-legalize-bf16', '--hfusion-simplify-ops',
                    '--canonicalize'], input=text, text=True, capture_output=True)
assert p.returncode == 0, p.stderr
assert 'linalg.reduce ins(' in p.stdout
assert 'tensor<96x128xf32>' in p.stdout
# The multiplication-to-reduction edge has no narrowing/widening round trip.
reduce_line = next(x for x in p.stdout.splitlines() if 'linalg.reduce ins(' in x)
operand = re.search(r'ins\((%[^ ]+)', reduce_line).group(1)
producer = next(x for x in p.stdout.splitlines() if x.strip().startswith(operand + ' ='))
assert 'linalg.elemwise_binary' in producer and 'binary_fn<mul>' in producer
assert 'tensor<96x128xf32>' in producer
# Paired owner-lowering check: CSE shares the repeated input's FP32 cast.
# Inspect the operands of the actual multiply, not unrelated fill/output casts.
for identical in [False, True]:
    payload = text.replace('arith.mulf %18, %19', 'arith.mulf %18, %18') if identical else text
    lowered = subprocess.run([opt, '--convert-arith-to-hfusion',
                              '--hfusion-legalize-bf16', '--hfusion-simplify-ops',
                              '--canonicalize', '--cse'],
                             input=payload, text=True, capture_output=True)
    assert lowered.returncode == 0, lowered.stderr
    multiply = next(line for line in lowered.stdout.splitlines()
                    if 'linalg.elemwise_binary' in line and 'binary_fn<mul>' in line)
    operands = re.search(r'ins\((%[^,]+), (%[^ ]+) :', multiply).groups()
    assert (operands[0] == operands[1]) == identical, multiply
    for operand in set(operands):
        conversion = next(line for line in lowered.stdout.splitlines()
                          if line.strip().startswith(operand + ' ='))
        assert 'hfusion.cast' in conversion and 'tensor<96x128xbf16>' in conversion
        assert '-> tensor<96x128xf32>' in conversion
print('distinct/repeated operands: score discount and owner CSE checks passed')

# A target outside A5 never receives this issue-work estimate.
p = subprocess.run([opt, '--l1-prefetch-analyze=ordinary-auto-blockify=true'],
                   input=text.replace('Ascend950PR_9579', 'Ascend910B1'),
                   text=True, capture_output=True)
assert p.returncode == 0, p.stderr
assert 'unsupported_target' in p.stdout and '[program-split-profitability]' not in p.stderr
print('promotion-owner and unsupported-target checks passed')
