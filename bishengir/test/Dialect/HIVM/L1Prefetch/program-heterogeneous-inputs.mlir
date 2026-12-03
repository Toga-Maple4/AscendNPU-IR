// A synthetic whole-program kernel with one 2D tile and two 1D vector inputs.
// No LayerNorm naming: the capability is proven on generic read-only copies.
// RUN: bishengir-opt %s --l1-prefetch-analyze --l1-prefetch-normalize | FileCheck %s
// CHECK: program_split.launch = {
// CHECK-SAME: input_args = array<i32: 2, 3, 4>
// CHECK-SAME: input_element_bits = array<i32: 32, 32, 32>
// CHECK-SAME: input_tile_cols = array<i64: 2048, 2048, 2048>
// CHECK-SAME: input_tile_rows = array<i64: 8, 1, 1>
// CHECK-SAME: output_arg = 5 : i32
// CHECK-SAME: program_tile = 1 : i32
// CHECK-SAME: tile_cols = 2048 : i32
// CHECK-SAME: tile_rows = 8 : i32
// CHECK: hivm.hir.load
// CHECK: hivm.hir.load
// CHECK: hivm.hir.load
// CHECK: linalg.broadcast
// CHECK: arith.mulf {{.*}} : tensor<8x2048xf32>
// CHECK: arith.addf {{.*}} : tensor<8x2048xf32>
// CHECK: bufferization.materialize_in_destination
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @generic_tile_vector_vector(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c2048 = arith.constant 2048 : index
    %c8 = arith.constant 8 : index
    %c2048_i32 = arith.constant 2048 : i32
    %row = arith.muli %arg6, %c2048_i32 : i32
    %row_index = arith.index_cast %row : i32 to index
    %view_x = memref.reinterpret_cast %arg2 to offset: [%row_index], sizes: [8, 2048], strides: [2048, 1] : memref<?xf32> to memref<8x2048xf32, strided<[2048, 1], offset: ?>>
    %view_w = memref.reinterpret_cast %arg3 to offset: [0], sizes: [2048], strides: [1] : memref<?xf32> to memref<2048xf32, strided<[1], offset: ?>>
    %view_b = memref.reinterpret_cast %arg4 to offset: [0], sizes: [2048], strides: [1] : memref<?xf32> to memref<2048xf32, strided<[1], offset: ?>>
    %alloc_x = memref.alloc() : memref<8x2048xf32>
    memref.copy %view_x, %alloc_x : memref<8x2048xf32, strided<[2048, 1], offset: ?>> to memref<8x2048xf32>
    %x = bufferization.to_tensor %alloc_x restrict writable : memref<8x2048xf32>
    %alloc_w = memref.alloc() : memref<2048xf32>
    memref.copy %view_w, %alloc_w : memref<2048xf32, strided<[1], offset: ?>> to memref<2048xf32>
    %w = bufferization.to_tensor %alloc_w restrict writable : memref<2048xf32>
    %alloc_b = memref.alloc() : memref<2048xf32>
    memref.copy %view_b, %alloc_b : memref<2048xf32, strided<[1], offset: ?>> to memref<2048xf32>
    %b = bufferization.to_tensor %alloc_b restrict writable : memref<2048xf32>
    %w_empty = tensor.empty() : tensor<8x2048xf32>
    %w_broadcast = linalg.broadcast ins(%w : tensor<2048xf32>) outs(%w_empty : tensor<8x2048xf32>) dimensions = [0]
    %b_empty = tensor.empty() : tensor<8x2048xf32>
    %b_broadcast = linalg.broadcast ins(%b : tensor<2048xf32>) outs(%b_empty : tensor<8x2048xf32>) dimensions = [0]
    %scaled = arith.mulf %x, %w_broadcast : tensor<8x2048xf32>
    %biased = arith.addf %scaled, %b_broadcast : tensor<8x2048xf32>
    %view_y = memref.reinterpret_cast %arg5 to offset: [0], sizes: [8, 2048], strides: [2048, 1] : memref<?xf32> to memref<8x2048xf32, strided<[2048, 1], offset: ?>>
    bufferization.materialize_in_destination %biased in writable %view_y : (tensor<8x2048xf32>, memref<8x2048xf32, strided<[2048, 1], offset: ?>>) -> ()
    return
  }
}
