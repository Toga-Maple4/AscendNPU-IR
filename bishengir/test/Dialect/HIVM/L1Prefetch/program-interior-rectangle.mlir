// An input can occupy a bounded suffix of its original UB allocation. Keep
// initialization and destination coordinates; do not assume program-ID ranges.
// RUN: bishengir-opt %s --l1-prefetch-analyze --l1-prefetch-normalize | FileCheck %s
// RUN: python3 %S/Inputs/check_interior_rectangle.py %s bishengir-opt
// RUN: python3 %S/Inputs/check_interior_rectangle_driver.py %s bishengir-opt bishengir-compile %t.driver
// CHECK: program_split.transformed
// CHECK: linalg.fill
// CHECK: memref.subview {{.*}}[{{.*}}, 0]
// CHECK: hivm.hir.load
// CHECK-SAME: program_split.preserve_padding
// CHECK: arith.mulf
// CHECK: bufferization.materialize_in_destination
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @interior_rectangle(%lock: memref<?xi8>, %workspace: memref<?xi8>, %input: memref<?xf32>, %output: memref<?xf32>, %begin: i32, %end: i32, %grid0: i32, %grid1: i32, %grid2: i32, %pid0: i32, %pid1: i32, %pid2: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %zero = arith.constant 0 : index
    %zero32 = arith.constant 0 : i32
    %rows = arith.constant 16 : index
    %columns = arith.constant 2048 : index
    %tile = arith.constant 32768 : index
    %pad = arith.constant -3.0 : f32
    %pid = arith.index_cast %pid0 : i32 to index
    %address = arith.muli %pid, %tile : index
    %wide_end = arith.index_cast %end : i32 to index
    %nonnegative_end = arith.maxsi %wide_end, %zero : index
    %bounded_end = arith.minsi %nonnegative_end, %rows : index
    %nonnegative_begin = arith.maxsi %begin, %zero32 : i32
    %wide_begin = arith.index_cast %nonnegative_begin : i32 to index
    %offset = arith.minsi %wide_begin, %bounded_end : index
    %live = arith.subi %bounded_end, %offset : index
    %source = memref.reinterpret_cast %input to offset: [%address], sizes: [16, 2048], strides: [2048, 1] : memref<?xf32> to memref<16x2048xf32, strided<[2048, 1], offset: ?>>
    %buffer = memref.alloc() : memref<16x2048xf32>
    linalg.fill ins(%pad : f32) outs(%buffer : memref<16x2048xf32>)
    %src = memref.subview %source[0, 0] [%live, 2048] [1, 1] : memref<16x2048xf32, strided<[2048, 1], offset: ?>> to memref<?x2048xf32, strided<[2048, 1], offset: ?>>
    %dst = memref.subview %buffer[%offset, 0] [%live, 2048] [1, 1] : memref<16x2048xf32> to memref<?x2048xf32, strided<[2048, 1], offset: ?>>
    memref.copy %src, %dst : memref<?x2048xf32, strided<[2048, 1], offset: ?>> to memref<?x2048xf32, strided<[2048, 1], offset: ?>>
    %tensor = bufferization.to_tensor %buffer restrict writable : memref<16x2048xf32>
    %product0 = arith.mulf %tensor, %tensor : tensor<16x2048xf32>
    %product1 = arith.mulf %product0, %tensor : tensor<16x2048xf32>
    %product2 = arith.mulf %product1, %tensor : tensor<16x2048xf32>
    %product3 = arith.mulf %product2, %tensor : tensor<16x2048xf32>
    %product4 = arith.mulf %product3, %tensor : tensor<16x2048xf32>
    %product5 = arith.mulf %product4, %tensor : tensor<16x2048xf32>
    %product6 = arith.mulf %product5, %tensor : tensor<16x2048xf32>
    %product7 = arith.mulf %product6, %tensor : tensor<16x2048xf32>
    %product8 = arith.mulf %product7, %tensor : tensor<16x2048xf32>
    %squared = arith.mulf %product8, %tensor : tensor<16x2048xf32>
    %destination = memref.reinterpret_cast %output to offset: [%address], sizes: [16, 2048], strides: [2048, 1] : memref<?xf32> to memref<16x2048xf32, strided<[2048, 1], offset: ?>>
    bufferization.materialize_in_destination %squared in writable %destination : (tensor<16x2048xf32>, memref<16x2048xf32, strided<[2048, 1], offset: ?>>) -> ()
    return
  }
}
