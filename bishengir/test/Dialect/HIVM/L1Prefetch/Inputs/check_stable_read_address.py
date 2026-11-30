"""Address-read stability and execution-domain negative twins."""
from pathlib import Path
import subprocess
import sys
opt, path = sys.argv[1:]
source = Path(path).read_text()
def reject(name, text, reason):
    parsed = subprocess.check_output([opt], input=text, text=True)
    checked = subprocess.check_output([opt, '--l1-prefetch-analyze'], input=text, text=True)
    marker = f'l1_prefetch_ps.reject_reason = "{reason}", '
    assert marker in checked, (name, checked)
    assert 'l1_prefetch_ps.accepted' not in checked
    assert subprocess.check_output([opt], input=checked.replace(marker, ''), text=True) == parsed
    print('PASS', name, reason)
reject('unknown write to metadata', source.replace('    return',
    '    memref.store %head, %metadata[%scalar_index] : memref<?xi32>\n    return'),
    'program_unmodelled_memory_dependency')
reject('metadata is also a completion output', source.replace('    return',
    '    %meta_view = memref.reinterpret_cast %metadata to offset: [%scalar_index], '
    'sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>\n'
    '    %meta_value = tensor.from_elements %head : tensor<1xi32>\n'
    '    bufferization.materialize_in_destination %meta_value in writable %meta_view '
    ': (tensor<1xi32>, memref<1xi32, strided<[1], offset: ?>>) -> ()\n    return'),
    'program_unproved_scalar_read_storage')
reject('missing noalias', source.replace('ascend.memory.pointer_args_noalias, ', ''),
    'missing_pointer_noalias_contract')
reject('guarded address read', source.replace(
    '%head = memref.load %metadata[%scalar_index] : memref<?xi32>',
    '%read_guard = arith.cmpi slt, %arg13, %arg10 : i32\n'
    '    %head = scf.if %read_guard -> (i32) {\n'
    '      %loaded_head = memref.load %metadata[%scalar_index] : memref<?xi32>\n'
    '      scf.yield %loaded_head : i32\n'
    '    } else { scf.yield %c256_i32 : i32 }'),
    'program_unmodelled_access_dependency')
