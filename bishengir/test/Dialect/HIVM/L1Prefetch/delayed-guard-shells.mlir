// RUN: python3 %S/Inputs/check_delayed_guard_shells.py bishengir-opt %s
// Independent worker predicates can leave either consumer inactive. Only the
// original selected-work guards own the unconditional handshake boundary.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @guarded_reader(%gm: memref<16xf32, #hivm.address_space<gm>>, %cube_active: i1, %vector_active: i1, %unrelated: i1) attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %input_address = arith.constant 0 : i64
    %output_address = arith.constant 64 : i64
    %input = hivm.hir.pointer_cast(%input_address) : memref<16xf32, #hivm.address_space<ub>>
    %output = hivm.hir.pointer_cast(%output_address) : memref<16xf32, #hivm.address_space<ub>>
    %l1 = hivm.hir.pointer_cast(%input_address) : memref<16xf32, #hivm.address_space<cbuf>>
    %spare = hivm.hir.pointer_cast(%output_address) : memref<16xf32, #hivm.address_space<cbuf>>
    annotation.mark %input {hivm.sync_memory_read_id = 0 : i32} : memref<16xf32, #hivm.address_space<ub>>
    scf.for %i = %zero to %four step %one {
      scf.if %cube_active {
        hivm.hir.l12ub ins(%l1 : memref<16xf32, #hivm.address_space<cbuf>>) outs(%input : memref<16xf32, #hivm.address_space<ub>>)
      }
      scf.if %vector_active {
        hivm.hir.vadd ins(%input, %input : memref<16xf32, #hivm.address_space<ub>>, memref<16xf32, #hivm.address_space<ub>>) outs(%output : memref<16xf32, #hivm.address_space<ub>>)
        hivm.hir.store ins(%output : memref<16xf32, #hivm.address_space<ub>>) outs(%gm : memref<16xf32, #hivm.address_space<gm>>) {hivm.sync_memory_read_ids = array<i32: 0>}
      }
      scf.if %unrelated {
        hivm.hir.load ins(%gm : memref<16xf32, #hivm.address_space<gm>>) outs(%spare : memref<16xf32, #hivm.address_space<cbuf>>)
      }
    }
    return
  }
}
