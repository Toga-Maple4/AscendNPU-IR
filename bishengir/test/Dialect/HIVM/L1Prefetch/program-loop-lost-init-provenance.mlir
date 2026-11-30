// RUN: not bishengir-opt %s --l1-prefetch-balance-sync 2>&1 | FileCheck %s
// CHECK: program-split L1 sync lost its guarded work
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @lost(%partial: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, program_split.transformed} {
    scf.if %partial {
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_MTE1>] flag = 2
    }
    return
  }
}
