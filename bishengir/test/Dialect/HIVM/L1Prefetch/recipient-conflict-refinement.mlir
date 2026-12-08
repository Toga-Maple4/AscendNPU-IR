// RUN: python3 %S/Inputs/check_recipient_conflicts.py bishengir-opt %s
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @different_peer() attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst1 : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    return
  }
  func.func @same_peer() attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst1 : memref<1x16xf32, #hivm.address_space<ub>>)
    return
  }
  func.func @partial_overlap() attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 32 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst1 : memref<1x16xf32, #hivm.address_space<ub>>)
    return
  }
  func.func @disjoint() attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 64 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst1 : memref<1x16xf32, #hivm.address_space<ub>>)
    return
  }
  func.func @ordinary_unchanged() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst1 : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    return
  }
  func.func @three_inputs() attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    %a64 = arith.constant 64 : i64
    %a128 = arith.constant 128 : i64
    %w = hivm.hir.pointer_cast(%a64) : memref<1x16xf32, #hivm.address_space<ub>>
    %b = hivm.hir.pointer_cast(%a128) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%w : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%b : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%w : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%b : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    return
  }
  func.func @inactive_peer(%active: i1) attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    scf.if %active {
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst1 : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    }
    return
  }
  func.func @unknown_recipient(%gm: memref<1x16xf32, #hivm.address_space<gm>>) attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>) outs(%gm : memref<1x16xf32, #hivm.address_space<gm>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst1 : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    return
  }
  func.func @bank_refill(%gm: memref<1x16xf32, #hivm.address_space<gm>>) attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%gm : memref<1x16xf32, #hivm.address_space<gm>>) outs(%src : memref<1x16xf32, #hivm.address_space<cbuf>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst1 : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    hivm.hir.load ins(%gm : memref<1x16xf32, #hivm.address_space<gm>>) outs(%src : memref<1x16xf32, #hivm.address_space<cbuf>>)
    return
  }
  func.func @loop_bank_reuse(%gm: memref<1x16xf32, #hivm.address_space<gm>>, %rounds: index) attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %d = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst0 = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %dst1 = hivm.hir.pointer_cast(%d) : memref<1x16xf32, #hivm.address_space<ub>>
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    scf.for %i = %zero to %rounds step %one {
    hivm.hir.load ins(%gm : memref<1x16xf32, #hivm.address_space<gm>>) outs(%src : memref<1x16xf32, #hivm.address_space<cbuf>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst0 : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst1 : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    }
    return
  }
  func.func @loop_private_reuse(%rounds: index) attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    scf.for %i = %zero to %rounds step %one {
      hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst : memref<1x16xf32, #hivm.address_space<ub>>)
      hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    }
    return
  }
  func.func @intervening_peer() attributes {program_split.transformed, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %z = arith.constant 0 : i64
    %src = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<cbuf>>
    %dst = hivm.hir.pointer_cast(%z) : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst : memref<1x16xf32, #hivm.address_space<ub>>)
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst : memref<1x16xf32, #hivm.address_space<ub>>) sub_blockid = true
    hivm.hir.l12ub ins(%src : memref<1x16xf32, #hivm.address_space<cbuf>>) outs(%dst : memref<1x16xf32, #hivm.address_space<ub>>)
    return
  }
}
