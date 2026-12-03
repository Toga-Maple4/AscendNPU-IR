// Heterogeneous selected inputs still share one exact L1 reservation: the
// per-input aligned bytes are summed before the four-bank multiplier. This
// synthetic selection needs 576 KiB of L1 (144 KiB inputs x 4 banks) but fits
// ordinary UB without MB; the requested target installs 512 KiB. Semantic
// analysis accepts; the shared reservation query rejects; the ordinary MB-off
// fallback must still produce an executable.
// RUN: bishengir-opt %s --l1-prefetch-analyze | FileCheck %s --check-prefix=ANALYSIS
// RUN: bishengir-compile %s --target=Ascend950PR_9589 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --disable-ffts -o %t.external.o 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: python3 %S/Inputs/check_l1_capacity_ordinary.py %t.external.o l1_reservation_exceeds_capacity
// ANALYSIS: l1_prefetch_ps.accepted
// REJECT: [program-split] reject: l1_reservation_exceeds_capacity
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"L1_SIZE", 8388608 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>>>} {
  func.func @heterogeneous_over_capacity(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c4096 = arith.constant 4096 : index
    %view_x = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 2048], strides: [2048, 1] : memref<?xf32> to memref<16x2048xf32, strided<[2048, 1]>>
    %alloc_x = memref.alloc() : memref<16x2048xf32>
    memref.copy %view_x, %alloc_x : memref<16x2048xf32, strided<[2048, 1]>> to memref<16x2048xf32>
    %x = bufferization.to_tensor %alloc_x restrict writable : memref<16x2048xf32>
    %view_w = memref.reinterpret_cast %arg3 to offset: [0], sizes: [2048], strides: [1] : memref<?xf32> to memref<2048xf32, strided<[1]>>
    %alloc_w = memref.alloc() : memref<2048xf32>
    memref.copy %view_w, %alloc_w : memref<2048xf32, strided<[1]>> to memref<2048xf32>
    %w = bufferization.to_tensor %alloc_w restrict writable : memref<2048xf32>
    %view_b = memref.reinterpret_cast %arg4 to offset: [0], sizes: [2048], strides: [1] : memref<?xf32> to memref<2048xf32, strided<[1]>>
    %alloc_b = memref.alloc() : memref<2048xf32>
    memref.copy %view_b, %alloc_b : memref<2048xf32, strided<[1]>> to memref<2048xf32>
    %b = bufferization.to_tensor %alloc_b restrict writable : memref<2048xf32>
    %w_empty = tensor.empty() : tensor<16x2048xf32>
    %w_broadcast = linalg.broadcast ins(%w : tensor<2048xf32>) outs(%w_empty : tensor<16x2048xf32>) dimensions = [0]
    %b_empty = tensor.empty() : tensor<16x2048xf32>
    %b_broadcast = linalg.broadcast ins(%b : tensor<2048xf32>) outs(%b_empty : tensor<16x2048xf32>) dimensions = [0]
    %scaled = arith.mulf %x, %w_broadcast : tensor<16x2048xf32>
    %biased = arith.addf %scaled, %b_broadcast : tensor<16x2048xf32>
    %view_y = memref.reinterpret_cast %arg5 to offset: [0], sizes: [16, 2048], strides: [2048, 1] : memref<?xf32> to memref<16x2048xf32, strided<[2048, 1]>>
    bufferization.materialize_in_destination %biased in writable %view_y : (tensor<16x2048xf32>, memref<16x2048xf32, strided<[2048, 1]>>) -> ()
    return
  }
}
