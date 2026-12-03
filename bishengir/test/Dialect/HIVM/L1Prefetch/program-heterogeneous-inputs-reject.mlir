// Negative twins for heterogeneous selected inputs. Named rejections must
// identify the violated requirement before any rewrite.
// RUN: bishengir-opt %s --split-input-file --l1-prefetch-analyze | FileCheck %s
// CHECK-LABEL: func.func @vector_bounds_violation
// CHECK: l1_prefetch_ps.reject_reason = "program_unproved_live_rectangle"
// CHECK-NOT: l1_prefetch_ps.accepted
// CHECK-LABEL: func.func @vector_layout_violation
// CHECK: l1_prefetch_ps.reject_reason = "program_unsupported_transfer_layout"
// CHECK-NOT: l1_prefetch_ps.accepted
// CHECK-LABEL: func.func @vector_alias_violation
// CHECK: l1_prefetch_ps.reject_reason = "unproved_pointer_overlap"
// CHECK-NOT: l1_prefetch_ps.accepted
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @vector_bounds_violation(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c2048 = arith.constant 2048 : index
    %view_x = memref.reinterpret_cast %arg2 to offset: [0], sizes: [8, 2048], strides: [2048, 1] : memref<?xf32> to memref<8x2048xf32, strided<[2048, 1]>>
    %alloc_x = memref.alloc() : memref<8x2048xf32>
    memref.copy %view_x, %alloc_x : memref<8x2048xf32, strided<[2048, 1]>> to memref<8x2048xf32>
    %x = bufferization.to_tensor %alloc_x restrict writable : memref<8x2048xf32>
    %view_w = memref.reinterpret_cast %arg3 to offset: [0], sizes: [2048], strides: [1] : memref<?xf32> to memref<2048xf32, strided<[1]>>
    %alloc_w = memref.alloc() : memref<2048xf32>
    %bad_width = arith.index_cast %arg5 : i32 to index
    %subview_w = memref.subview %alloc_w[0] [%bad_width] [1] : memref<2048xf32> to memref<?xf32, strided<[1]>>
    memref.copy %view_w, %subview_w : memref<2048xf32, strided<[1]>> to memref<?xf32, strided<[1]>>
    %w = bufferization.to_tensor %alloc_w restrict writable : memref<2048xf32>
    %w_empty = tensor.empty() : tensor<8x2048xf32>
    %w_broadcast = linalg.broadcast ins(%w : tensor<2048xf32>) outs(%w_empty : tensor<8x2048xf32>) dimensions = [0]
    %scaled = arith.mulf %x, %w_broadcast : tensor<8x2048xf32>
    %view_y = memref.reinterpret_cast %arg4 to offset: [0], sizes: [8, 2048], strides: [2048, 1] : memref<?xf32> to memref<8x2048xf32, strided<[2048, 1]>>
    bufferization.materialize_in_destination %scaled in writable %view_y : (tensor<8x2048xf32>, memref<8x2048xf32, strided<[2048, 1]>>) -> ()
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @vector_layout_violation(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c2048 = arith.constant 2048 : index
    %view_x = memref.reinterpret_cast %arg2 to offset: [0], sizes: [8, 2048], strides: [2048, 2] : memref<?xf32> to memref<8x2048xf32, strided<[2048, 2]>>
    %alloc_x = memref.alloc() : memref<8x2048xf32>
    memref.copy %view_x, %alloc_x : memref<8x2048xf32, strided<[2048, 2]>> to memref<8x2048xf32>
    %x = bufferization.to_tensor %alloc_x restrict writable : memref<8x2048xf32>
    %view_w = memref.reinterpret_cast %arg3 to offset: [0], sizes: [2048], strides: [2] : memref<?xf32> to memref<2048xf32, strided<[2]>>
    %alloc_w = memref.alloc() : memref<2048xf32>
    memref.copy %view_w, %alloc_w : memref<2048xf32, strided<[2]>> to memref<2048xf32>
    %w = bufferization.to_tensor %alloc_w restrict writable : memref<2048xf32>
    %w_empty = tensor.empty() : tensor<8x2048xf32>
    %w_broadcast = linalg.broadcast ins(%w : tensor<2048xf32>) outs(%w_empty : tensor<8x2048xf32>) dimensions = [0]
    %scaled = arith.mulf %x, %w_broadcast : tensor<8x2048xf32>
    %view_y = memref.reinterpret_cast %arg5 to offset: [0], sizes: [8, 2048], strides: [2048, 1] : memref<?xf32> to memref<8x2048xf32, strided<[2048, 1]>>
    bufferization.materialize_in_destination %scaled in writable %view_y : (tensor<8x2048xf32>, memref<8x2048xf32, strided<[2048, 1]>>) -> ()
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @vector_alias_violation(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c2048 = arith.constant 2048 : index
    %view_x = memref.reinterpret_cast %arg2 to offset: [0], sizes: [8, 2048], strides: [2048, 1] : memref<?xf32> to memref<8x2048xf32, strided<[2048, 1]>>
    %alloc_x = memref.alloc() : memref<8x2048xf32>
    memref.copy %view_x, %alloc_x : memref<8x2048xf32, strided<[2048, 1]>> to memref<8x2048xf32>
    %x = bufferization.to_tensor %alloc_x restrict writable : memref<8x2048xf32>
    %view_w = memref.reinterpret_cast %arg3 to offset: [0], sizes: [2048], strides: [1] : memref<?xf32> to memref<2048xf32, strided<[1]>>
    %alloc_w = memref.alloc() : memref<2048xf32>
    memref.copy %view_w, %alloc_w : memref<2048xf32, strided<[1]>> to memref<2048xf32>
    %w = bufferization.to_tensor %alloc_w restrict writable : memref<2048xf32>
    %view_b = memref.reinterpret_cast %arg4 to offset: [0], sizes: [2048], strides: [1] : memref<?xf32> to memref<2048xf32, strided<[1]>>
    %alloc_b = memref.alloc() : memref<2048xf32>
    memref.copy %view_b, %alloc_b : memref<2048xf32, strided<[1]>> to memref<2048xf32>
    %b = bufferization.to_tensor %alloc_b restrict writable : memref<2048xf32>
    %w_empty = tensor.empty() : tensor<8x2048xf32>
    %w_broadcast = linalg.broadcast ins(%w : tensor<2048xf32>) outs(%w_empty : tensor<8x2048xf32>) dimensions = [0]
    %b_empty = tensor.empty() : tensor<8x2048xf32>
    %b_broadcast = linalg.broadcast ins(%b : tensor<2048xf32>) outs(%b_empty : tensor<8x2048xf32>) dimensions = [0]
    %scaled = arith.mulf %x, %w_broadcast : tensor<8x2048xf32>
    %biased = arith.addf %scaled, %b_broadcast : tensor<8x2048xf32>
    // B shares the output pointer: prefetch must not cross that write root.
    %view_y = memref.reinterpret_cast %arg4 to offset: [0], sizes: [8, 2048], strides: [2048, 1] : memref<?xf32> to memref<8x2048xf32, strided<[2048, 1]>>
    bufferization.materialize_in_destination %biased in writable %view_y : (tensor<8x2048xf32>, memref<8x2048xf32, strided<[2048, 1]>>) -> ()
    return
  }
}
