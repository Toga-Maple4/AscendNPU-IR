// RUN: bishengir-opt %s --l1-prefetch-analyze='ordinary-auto-blockify=true' | FileCheck %s
// CHECK: l1_prefetch_ps.reject_reason = "program_loop_stride_outside_launch_i32"
// CHECK-NOT: l1_prefetch_ps.accepted
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @stride_width(%a0: memref<?xi8>, %a1: memref<?xi8>, %q: memref<?xf32>, %out: memref<?xf32>, %gx: i32, %gy: i32, %gz: i32, %px: i32, %py: i32, %pz: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    scf.for %iv = %zero to %one step %one : i32 {
      %src = memref.reinterpret_cast %q to offset: [0], sizes: [1, 64], strides: [4294967297, 1] : memref<?xf32> to memref<1x64xf32, strided<[4294967297, 1]>>
      %dst = memref.reinterpret_cast %out to offset: [0], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32>
      %a = memref.alloc() : memref<1x64xf32>
      memref.copy %src, %a : memref<1x64xf32, strided<[4294967297, 1]>> to memref<1x64xf32>
      %v = bufferization.to_tensor %a restrict writable : memref<1x64xf32>
      bufferization.materialize_in_destination %v in writable %dst : (tensor<1x64xf32>, memref<1x64xf32>) -> ()
    }
    return
  }
}
