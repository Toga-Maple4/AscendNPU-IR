// Each input retains its own rows, width and element type. Independent copy
// order must not affect selection, IDs or the representative launch geometry.
// RUN: python3 %S/Inputs/check_independent_geometry.py %s bishengir-opt
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @independent_geometry(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xf16> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    // INPUT-0-BEGIN
    %source0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [14, 2048], strides: [2048, 1] : memref<?xf32> to memref<14x2048xf32, strided<[2048, 1]>>
    %buffer0 = memref.alloc() : memref<14x2048xf32>
    memref.copy %source0, %buffer0 : memref<14x2048xf32, strided<[2048, 1]>> to memref<14x2048xf32>
    %tensor0 = bufferization.to_tensor %buffer0 restrict writable : memref<14x2048xf32>
    // INPUT-0-END
    // INPUT-1-BEGIN
    %source1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [4, 1024], strides: [1024, 1] : memref<?xf16> to memref<4x1024xf16, strided<[1024, 1]>>
    %buffer1 = memref.alloc() : memref<4x1024xf16>
    memref.copy %source1, %buffer1 : memref<4x1024xf16, strided<[1024, 1]>> to memref<4x1024xf16>
    %tensor1 = bufferization.to_tensor %buffer1 restrict writable : memref<4x1024xf16>
    // INPUT-1-END
    // INPUT-2-BEGIN
    %source2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1, 512], strides: [512, 1] : memref<?xbf16> to memref<1x512xbf16, strided<[512, 1]>>
    %buffer2 = memref.alloc() : memref<1x512xbf16>
    memref.copy %source2, %buffer2 : memref<1x512xbf16, strided<[512, 1]>> to memref<1x512xbf16>
    %tensor2 = bufferization.to_tensor %buffer2 restrict writable : memref<1x512xbf16>
    // INPUT-2-END
    %result0 = arith.mulf %tensor0, %tensor0 : tensor<14x2048xf32>
    %output0 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [14, 2048], strides: [2048, 1] : memref<?xf32> to memref<14x2048xf32, strided<[2048, 1]>>
    bufferization.materialize_in_destination %result0 in writable %output0 : (tensor<14x2048xf32>, memref<14x2048xf32, strided<[2048, 1]>>) -> ()
    %result1 = arith.mulf %tensor1, %tensor1 : tensor<4x1024xf16>
    %output1 = memref.reinterpret_cast %arg6 to offset: [0], sizes: [4, 1024], strides: [1024, 1] : memref<?xf16> to memref<4x1024xf16, strided<[1024, 1]>>
    bufferization.materialize_in_destination %result1 in writable %output1 : (tensor<4x1024xf16>, memref<4x1024xf16, strided<[1024, 1]>>) -> ()
    %result2 = arith.mulf %tensor2, %tensor2 : tensor<1x512xbf16>
    %output2 = memref.reinterpret_cast %arg7 to offset: [0], sizes: [1, 512], strides: [512, 1] : memref<?xbf16> to memref<1x512xbf16, strided<[512, 1]>>
    bufferization.materialize_in_destination %result2 in writable %output2 : (tensor<1x512xbf16>, memref<1x512xbf16, strided<[512, 1]>>) -> ()
    return
  }
}
