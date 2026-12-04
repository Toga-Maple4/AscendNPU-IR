// Unit fixture derived from the unmodified row-reduction payload; no family dispatch.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @row_reduction(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %c1024 = arith.constant 1024 : index
    %c1024_i32 = arith.constant 1024 : i32
    %0 = arith.muli %arg13, %c1024_i32 : i32
    %1 = arith.muli %arg14, %arg6 : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = arith.index_cast %0 : i32 to index
    %4 = arith.index_cast %arg7 : i32 to index
    %5 = arith.muli %3, %4 : index
    %6 = arith.addi %2, %5 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%6], sizes: [1024, 16], strides: [%4, 1] : memref<?xf32> to memref<1024x16xf32, strided<[?, 1], offset: ?>>
    %7 = arith.muli %arg14, %arg8 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = arith.index_cast %arg9 : i32 to index
    %10 = arith.muli %3, %9 : index
    %11 = arith.addi %8, %10 : index
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%11], sizes: [1024, 16], strides: [%9, 1] : memref<?xf32> to memref<1024x16xf32, strided<[?, 1], offset: ?>>
    %alloc = memref.alloc() : memref<1024x16xf32>
    %12 = arith.addi %3, %c1024 : index
    %13 = arith.index_cast %arg5 : i32 to index
    %14 = arith.maxsi %3, %13 : index
    %15 = arith.minsi %12, %14 : index
    %16 = arith.subi %15, %3 : index
    %17 = arith.cmpi slt, %16, %c1024 : index
    scf.if %17 {
      linalg.fill ins(%cst : f32) outs(%alloc : memref<1024x16xf32>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast[0, 0] [%16, 16] [1, 1] : memref<1024x16xf32, strided<[?, 1], offset: ?>> to memref<?x16xf32, strided<[?, 1], offset: ?>>
    %subview_1 = memref.subview %alloc[0, 0] [%16, 16] [1, 1] : memref<1024x16xf32> to memref<?x16xf32, strided<[16, 1]>>
    memref.copy %subview, %subview_1 : memref<?x16xf32, strided<[?, 1], offset: ?>> to memref<?x16xf32, strided<[16, 1]>>
    %18 = bufferization.to_tensor %alloc restrict writable : memref<1024x16xf32>
    %alloc_2 = memref.alloc() : memref<1024x16xf32>
    scf.if %17 {
      linalg.fill ins(%cst : f32) outs(%alloc_2 : memref<1024x16xf32>)
    } {hivm.unlikely_condition}
    %subview_3 = memref.subview %reinterpret_cast_0[0, 0] [%16, 16] [1, 1] : memref<1024x16xf32, strided<[?, 1], offset: ?>> to memref<?x16xf32, strided<[?, 1], offset: ?>>
    %subview_4 = memref.subview %alloc_2[0, 0] [%16, 16] [1, 1] : memref<1024x16xf32> to memref<?x16xf32, strided<[16, 1]>>
    memref.copy %subview_3, %subview_4 : memref<?x16xf32, strided<[?, 1], offset: ?>> to memref<?x16xf32, strided<[16, 1]>>
    %19 = bufferization.to_tensor %alloc_2 restrict writable : memref<1024x16xf32>
    %20 = arith.mulf %18, %19 : tensor<1024x16xf32>
    %21 = tensor.empty() : tensor<1024xf32>
    %22 = linalg.fill ins(%cst : f32) outs(%21 : tensor<1024xf32>) -> tensor<1024xf32>
    %reduced = linalg.reduce ins(%20 : tensor<1024x16xf32>) outs(%22 : tensor<1024xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %26 = arith.addf %in, %init : f32
        linalg.yield %26 : f32
      }
    %23 = arith.muli %arg14, %arg5 : i32
    %24 = arith.index_cast %23 : i32 to index
    %25 = arith.addi %24, %3 : index
    %reinterpret_cast_5 = memref.reinterpret_cast %arg4 to offset: [%25], sizes: [1024], strides: [1] : memref<?xf32> to memref<1024xf32, strided<[1], offset: ?>>
    %extracted_slice = tensor.extract_slice %reduced[0] [%16] [1] : tensor<1024xf32> to tensor<?xf32>
    %subview_6 = memref.subview %reinterpret_cast_5[0] [%16] [1] : memref<1024xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_6 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    return
  }
}
