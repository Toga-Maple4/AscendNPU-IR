// RUN: bishengir-opt %s --l1-prefetch-balance-sync | FileCheck %s
// RUN: bishengir-opt %s --l1-prefetch-balance-sync --l1-prefetch-consumer-handoff | FileCheck %s --check-prefix=RETIRED
// GSS's current-iteration initialization dependency is distinct from the
// loop-carried release. An inactive or full-tile consumer still signals; its
// payload fill remains conditional. The AIC never tests one peer's predicate
// on behalf of both peers. No event is invented or removed by balancing.
// CHECK-LABEL: func.func @cube
// CHECK: scf.for
// CHECK-NEXT: hivm.hir.sync_block_wait
// CHECK-SAME: program_split.init_dependency
// CHECK-SAME: flag = 5
// CHECK-NEXT: scf.if
// CHECK-NOT: sync_block
// CHECK-LABEL: func.func @vector
// CHECK: scf.for
// CHECK-NEXT: scf.if
// CHECK-NEXT: scf.if
// CHECK-NEXT: hivm.hir.vbrc
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: hivm.hir.sync_block_set
// CHECK-SAME: program_split.init_dependency
// CHECK-SAME: flag = 5
// RETIRED-NOT: program_split.init_guard
// RETIRED-NOT: program_split.init_dependency
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @cube(%active: i1, %partial: i1, %count: index) attributes {
      hivm.func_core_type = #hivm.func_core_type<AIC>, program_split.transformed} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.for %i = %c0 to %count step %c1 {
      scf.if %active {
        scf.if %partial {
          hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 5
        }
      } {program_split.init_guard}
    }
    return
  }
  func.func @vector(%active: i1, %partial: i1, %count: index,
      %buf: memref<4x64xf32, #hivm.address_space<ub>>) attributes {
      hivm.func_core_type = #hivm.func_core_type<AIV>, program_split.transformed} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %pad = arith.constant 0.0 : f32
    scf.for %i = %c0 to %count step %c1 {
      scf.if %active {
        scf.if %partial {
          hivm.hir.vbrc ins(%pad : f32) outs(%buf : memref<4x64xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>] flag = 5
        }
      } {program_split.init_guard}
    }
    return
  }
}
