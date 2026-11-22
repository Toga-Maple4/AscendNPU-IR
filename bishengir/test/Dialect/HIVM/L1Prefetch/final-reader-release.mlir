// RUN: python3 %S/Inputs/check_final_reader_release.py bishengir-opt %s
// The late solver must use physical storage, including an output allocated at
// the input address through a different SSA value. The early conservative ID
// is deliberately present in every variant.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @reader_backup(%gm: memref<16xf32, #hivm.address_space<gm>>) attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<MIX>, hivm.backup_function} {
    hivm.hir.anchor {id = 0 : i64}
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %input_address = arith.constant 0 : i64
    %output_address = arith.constant 64 : i64
    %input = hivm.hir.pointer_cast(%input_address) : memref<16xf32, #hivm.address_space<ub>>
    %output = hivm.hir.pointer_cast(%output_address) : memref<16xf32, #hivm.address_space<ub>>
    %l1 = hivm.hir.pointer_cast(%input_address) : memref<16xf32, #hivm.address_space<cbuf>>
    annotation.mark %input {hivm.sync_memory_read_id = 0 : i32} : memref<16xf32, #hivm.address_space<ub>>
    hivm.hir.anchor {id = 1 : i64}
    scf.for %i = %zero to %four step %one {
      hivm.hir.anchor {id = 2 : i64}
      hivm.hir.l12ub ins(%l1 : memref<16xf32, #hivm.address_space<cbuf>>) outs(%input : memref<16xf32, #hivm.address_space<ub>>)
      hivm.hir.anchor {id = 3 : i64}
      hivm.hir.vadd ins(%input, %input : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%output : memref<16xf32, #hivm.address_space<ub>>)
      hivm.hir.anchor {id = 4 : i64}
      hivm.hir.store ins(%output : memref<16xf32, #hivm.address_space<ub>>) outs(%gm : memref<16xf32, #hivm.address_space<gm>>) {hivm.sync_memory_read_ids = array<i32: 0>}
      hivm.hir.anchor {id = 5 : i64}
    }
    hivm.hir.anchor {id = 6 : i64}
    return
  }
  func.func @reader_mix_aic(%gm: memref<16xf32, #hivm.address_space<gm>>) attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    hivm.hir.anchor {id = 0 : i64}
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %input_address = arith.constant 0 : i64
    %output_address = arith.constant 64 : i64
    %input = hivm.hir.pointer_cast(%input_address) : memref<16xf32, #hivm.address_space<ub>>
    %output = hivm.hir.pointer_cast(%output_address) : memref<16xf32, #hivm.address_space<ub>>
    %l1 = hivm.hir.pointer_cast(%input_address) : memref<16xf32, #hivm.address_space<cbuf>>
    annotation.mark %input {hivm.sync_memory_read_id = 0 : i32} : memref<16xf32, #hivm.address_space<ub>>
    hivm.hir.anchor {id = 1 : i64}
    scf.for %i = %zero to %four step %one {
      hivm.hir.anchor {id = 2 : i64}
      hivm.hir.l12ub ins(%l1 : memref<16xf32, #hivm.address_space<cbuf>>) outs(%input : memref<16xf32, #hivm.address_space<ub>>)
      hivm.hir.anchor {id = 3 : i64}
      hivm.hir.anchor {id = 4 : i64}
      hivm.hir.anchor {id = 5 : i64}
    }
    hivm.hir.anchor {id = 6 : i64}
    return
  }
  func.func @reader_mix_aiv(%gm: memref<16xf32, #hivm.address_space<gm>>) attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    hivm.hir.anchor {id = 0 : i64}
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %input_address = arith.constant 0 : i64
    %output_address = arith.constant 64 : i64
    %input = hivm.hir.pointer_cast(%input_address) : memref<16xf32, #hivm.address_space<ub>>
    %output = hivm.hir.pointer_cast(%output_address) : memref<16xf32, #hivm.address_space<ub>>
    %l1 = hivm.hir.pointer_cast(%input_address) : memref<16xf32, #hivm.address_space<cbuf>>
    annotation.mark %input {hivm.sync_memory_read_id = 0 : i32} : memref<16xf32, #hivm.address_space<ub>>
    hivm.hir.anchor {id = 1 : i64}
    scf.for %i = %zero to %four step %one {
      hivm.hir.anchor {id = 2 : i64}
      hivm.hir.anchor {id = 3 : i64}
      hivm.hir.vadd ins(%input, %input : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%output : memref<16xf32, #hivm.address_space<ub>>)
      hivm.hir.anchor {id = 4 : i64}
      hivm.hir.store ins(%output : memref<16xf32, #hivm.address_space<ub>>) outs(%gm : memref<16xf32, #hivm.address_space<gm>>) {hivm.sync_memory_read_ids = array<i32: 0>}
      hivm.hir.anchor {id = 5 : i64}
    }
    hivm.hir.anchor {id = 6 : i64}
    return
  }
}
