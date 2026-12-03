// RUN: python3 %S/Inputs/check_initialization_coalescing.py bishengir-opt %s
// Distinct input initialization predicates can reuse the same allocated event.
// Once BalanceSync widens them to the common pair domain, keep one publication
// after every fill and one wait before delivery. An unrelated reuse of that event
// must fail closed, not be silently deleted. The checker also renumbers events.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @cube(%active: i1, %partial: i1, %other: i1, %pair: i1, %count: index,
      %buf: memref<4x64xf32, #hivm.address_space<ub>>) attributes {
      hivm.func_core_type = #hivm.func_core_type<AIC>, program_split.transformed} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.for %i = %c0 to %count step %c1 {
      annotation.mark %buf keys = ["program_split.init_pair"] values = [%pair : i1] : memref<4x64xf32, #hivm.address_space<ub>>
      scf.if %active {
        scf.if %partial {
          hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 5
        }
      } {program_split.init_guard}
      scf.if %active {
        scf.if %other {
          hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 5
        }
      } {program_split.init_guard}
    }
    return
  }
  func.func @vector(%active: i1, %partial: i1, %other: i1, %pair: i1, %count: index,
      %buf: memref<4x64xf32, #hivm.address_space<ub>>) attributes {
      hivm.func_core_type = #hivm.func_core_type<AIV>, program_split.transformed} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %pad = arith.constant 0.0 : f32
    scf.for %i = %c0 to %count step %c1 {
      annotation.mark %buf keys = ["program_split.init_pair"] values = [%pair : i1] : memref<4x64xf32, #hivm.address_space<ub>>
      scf.if %active {
        scf.if %partial {
          hivm.hir.vbrc ins(%pad : f32) outs(%buf : memref<4x64xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>] flag = 5
        }
      } {program_split.init_guard}
      scf.if %active {
        scf.if %other {
          hivm.hir.vbrc ins(%pad : f32) outs(%buf : memref<4x64xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>] flag = 5
        }
      } {program_split.init_guard}
    }
    return
  }
}
