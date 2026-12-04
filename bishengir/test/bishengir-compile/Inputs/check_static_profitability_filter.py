"""A static score rejects an L1 retry, not a launch or the ordinary executable."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

compiler, directory = sys.argv[1], Path(sys.argv[2])
options = ['--target=Ascend950PR_9579', '--enable-lib-call-no-inline=false',
           '--enable-hfusion-compile=true', '--enable-hivm-compile=true',
           '--enable-triton-kernel-compile=true', '--enable-auto-blockify-loop=true',
           '--enable-auto-multi-buffer=true', '--enable-program-split-mix=true']

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for label, expected in [('low', 'ordinary'), ('high', 'split_mix_half_grid')]:
        source = directory / f'static-score-{label}.mlir'
        output = root / label
        result = subprocess.run([compiler, str(source), *options, '-o', str(output)],
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        record = json.loads(output.with_suffix('.program_split.json').read_text())
        facts = record['profitability']
        assert record['kind'] == expected, record
        assert facts['version'] == 3 and facts['model'] == 'programmed_gm_l1_v1', facts
        assert facts['compute_score'] == facts['candidate']['static_transfer_score'], facts
        if label == 'high':
            assert facts['compute_score'] >= 40 and facts['decision'] == 'passed'
            continue
        assert facts['compute_score'] < 40 and facts['decision'] == 'filtered'
        assert 'trying ordinary MB with reuse and fusion recovery' in result.stderr
        assert 'retrying ordinary MB with all-op fusion' in result.stderr
        assert '[program-split] filtered: compute_score_below_40' in result.stderr
        assert '[program-split] trying New-L1' not in result.stderr
        assert 'launch' not in record and 'guard' not in record
        ordinary = root / 'ordinary'
        control_options = [arg.replace('--enable-auto-multi-buffer=true', '--enable-auto-multi-buffer=false')
                           .replace('--enable-program-split-mix=true', '--enable-program-split-mix=false')
                           for arg in options]
        control = subprocess.run([compiler, str(source), *control_options, '-o', str(ordinary)],
                                 text=True, capture_output=True)
        assert control.returncode == 0, control.stderr
        assert output.with_suffix('.o').read_bytes() == ordinary.with_suffix('.o').read_bytes()
print('static filtered ordinary binary and retained L1 binary verified')
