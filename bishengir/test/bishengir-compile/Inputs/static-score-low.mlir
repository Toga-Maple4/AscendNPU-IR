// Original compiled row-normalization input, renamed only for this unit fixture.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @row_normalization(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg5: f32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %c4096 = arith.constant 4096 : index
    %c8_i32 = arith.constant 8 : i32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %0 = tensor.empty() : tensor<8xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<8xf32>) -> tensor<8xf32>
    %2 = arith.muli %arg9, %c8_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %3, %c4096 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%4], sizes: [8, 4096], strides: [4096, 1] : memref<?xf32> to memref<8x4096xf32, strided<[4096, 1], offset: ?>>
    %alloc = memref.alloc() : memref<8x4096xf32>
    memref.copy %reinterpret_cast, %alloc : memref<8x4096xf32, strided<[4096, 1], offset: ?>> to memref<8x4096xf32>
    %5 = bufferization.to_tensor %alloc restrict writable : memref<8x4096xf32>
    %6 = arith.mulf %5, %5 : tensor<8x4096xf32>
    %7 = linalg.fill ins(%cst : f32) outs(%0 : tensor<8xf32>) -> tensor<8xf32>
    %reduced = linalg.reduce ins(%6 : tensor<8x4096xf32>) outs(%7 : tensor<8xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %14 = arith.addf %in, %init : f32
        linalg.yield %14 : f32
      }
    %8 = linalg.fill ins(%arg5 : f32) outs(%0 : tensor<8xf32>) -> tensor<8xf32>
    %9 = arith.addf %reduced, %8 : tensor<8xf32>
    %10 = math.sqrt %9 : tensor<8xf32>
    %11 = arith.divf %1, %10 : tensor<8xf32>
    %12 = tensor.empty() : tensor<8x4096xf32>
    %broadcasted = linalg.broadcast ins(%11 : tensor<8xf32>) outs(%12 : tensor<8x4096xf32>) dimensions = [1]
    %13 = arith.mulf %5, %broadcasted : tensor<8x4096xf32>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%4], sizes: [8, 4096], strides: [4096, 1] : memref<?xf32> to memref<8x4096xf32, strided<[4096, 1], offset: ?>>
    bufferization.materialize_in_destination %13 in writable %reinterpret_cast_1 : (tensor<8x4096xf32>, memref<8x4096xf32, strided<[4096, 1], offset: ?>>) -> ()
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [%3], sizes: [8], strides: [1] : memref<?xf32> to memref<8xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %11 in writable %reinterpret_cast_2 : (tensor<8xf32>, memref<8xf32, strided<[1], offset: ?>>) -> ()
    return
  }
}
