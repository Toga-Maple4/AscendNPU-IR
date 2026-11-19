// RUN: python3 %S/Inputs/check_ssbuf_release.py bishengir-opt %s
// RUN: bishengir-opt %s --l1-prefetch-prepare-ssbuf | FileCheck %s --check-prefix=OFF
// RUN: bishengir-opt %s --l1-prefetch-trial-ssbuf-release --l1-prefetch-prepare-ssbuf --hivm-graph-sync-solver=solver-version=v2 --l1-prefetch-consumer-handoff | FileCheck %s
// The new protocol is opt-in. Existing release waits survive with the option off.
// OFF: sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>]
// CHECK-LABEL: func.func @consumer_handoff
// CHECK: #hivm.address_space<ssbuf>
// CHECK: sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 2
// CHECK: scf.while
// CHECK: memref.load
// CHECK: memref_ext.volatile
// CHECK: sub_blockid = true
// CHECK-LABEL: func.func @consumer_vector
// CHECK: sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 2
// CHECK: sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_V>]
// CHECK: sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>]
// CHECK: hivm.hir.store
// CHECK: hivm.hir.set_flag[<PIPE_V>, <PIPE_S>
// CHECK: hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>
// CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_S>
// CHECK: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_S>
// CHECK: memref.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @consumer_handoff(%gm: memref<16x2048xf32, #hivm.address_space<gm>>, %ping0: memref<16x2048xf32, #hivm.address_space<cbuf>>, %pong0: memref<16x2048xf32, #hivm.address_space<cbuf>>, %ping1: memref<16x2048xf32, #hivm.address_space<cbuf>>, %pong1: memref<16x2048xf32, #hivm.address_space<cbuf>>, %ub: memref<16x2048xf32, #hivm.address_space<ub>>, %active: i1, %even: i1) attributes {program_split.transformed, program_split.launch = {}, hivm.func_core_type = #hivm.func_core_type<AIC>} {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %end = arith.constant 4 : i32
  scf.for %i = %zero to %end step %one : i32 {
    hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 3
    hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 2
    scf.if %active {
      scf.if %even {
        hivm.hir.l12ub ins(%ping0 : memref<16x2048xf32, #hivm.address_space<cbuf>>) outs(%ub : memref<16x2048xf32, #hivm.address_space<ub>>)
        hivm.hir.l12ub ins(%ping1 : memref<16x2048xf32, #hivm.address_space<cbuf>>) outs(%ub : memref<16x2048xf32, #hivm.address_space<ub>>) sub_blockid = true
        hivm.hir.load ins(%gm : memref<16x2048xf32, #hivm.address_space<gm>>) outs(%pong0 : memref<16x2048xf32, #hivm.address_space<cbuf>>)
      } else {
        hivm.hir.l12ub ins(%pong0 : memref<16x2048xf32, #hivm.address_space<cbuf>>) outs(%ub : memref<16x2048xf32, #hivm.address_space<ub>>)
        hivm.hir.l12ub ins(%pong1 : memref<16x2048xf32, #hivm.address_space<cbuf>>) outs(%ub : memref<16x2048xf32, #hivm.address_space<ub>>) sub_blockid = true
        hivm.hir.load ins(%gm : memref<16x2048xf32, #hivm.address_space<gm>>) outs(%ping0 : memref<16x2048xf32, #hivm.address_space<cbuf>>)
      }
    }
    hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_V>] flag = 1
    hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
  }
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 2
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 3
  return
}
func.func @consumer_vector(%gm: memref<16x2048xf32, #hivm.address_space<gm>>, %ub: memref<16x2048xf32, #hivm.address_space<ub>>, %active: i1) attributes {program_split.transformed, program_split.launch = {}, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %end = arith.constant 4 : i32
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>] flag = 3
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 2
  scf.for %i = %zero to %end step %one : i32 {
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_V>] flag = 1
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
    scf.if %active {
      hivm.hir.store ins(%ub : memref<16x2048xf32, #hivm.address_space<ub>>) outs(%gm : memref<16x2048xf32, #hivm.address_space<gm>>)
    }
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 2
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_MTE1>] flag = 3
  }
  return
}
}
