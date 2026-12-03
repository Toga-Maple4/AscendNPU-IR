// Original recurrent-forward TTAdapter arithmetic and state, with the explicit
// noalias premise supplied by normal New-L1 frontend compilation.
// RUN: bishengir-opt %s --l1-prefetch-analyze='ordinary-auto-blockify=true' --l1-prefetch-normalize | FileCheck %s
// RUN: python3 %S/Inputs/check_program_loop_rank1.py %s bishengir-opt
// CHECK: program_split.launch = {
// CHECK-SAME: input_args = array<i32: 2, 3, 4>
// CHECK-SAME: input_element_bits = array<i32: 32, 32, 32>
// CHECK-SAME: input_tile_cols = array<i64: 64, 64, 32>
// CHECK-SAME: input_tile_rows = array<i64: 1, 1, 1>
// CHECK-SAME: program_loop = 1 : i32
// CHECK-SAME: tile_cols = 64 : i32, tile_rows = 1 : i32
// CHECK: scf.for {{.*}} iter_args({{.*}}) -> (i64, i64, i64, i64, tensor<64x32xf32>)
// CHECK: hivm.hir.load
// CHECK: hivm.hir.load
// CHECK: hivm.hir.load
// CHECK: arith.addf
// CHECK: linalg.reduce
// CHECK: bufferization.materialize_in_destination
// CHECK: scf.yield {{.*}} : i64, i64, i64, i64, tensor<64x32xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @fused_recurrent_fwd_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: f32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %cst = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c2_i64 = arith.constant 2 : i64
    %c64_i64 = arith.constant 64 : i64
    %c32_i64 = arith.constant 32 : i64
    %c128_i64 = arith.constant 128 : i64
    %0 = tensor.empty() : tensor<64x32xf32>
    %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<64x32xf32>) -> tensor<64x32xf32>
    %2 = arith.extsi %arg12 : i32 to i64
    %3 = arith.extsi %arg13 : i32 to i64
    %4 = arith.extsi %arg14 : i32 to i64
    %5 = arith.divsi %4, %c2_i64 : i64
    %6 = arith.remsi %4, %c2_i64 : i64
    %7 = arith.extsi %arg8 : i32 to i64
    %8 = arith.muli %arg7, %arg8 : i32
    %9 = arith.muli %5, %7 : i64
    %10 = arith.muli %3, %c64_i64 : i64
    %11 = arith.muli %2, %c32_i64 : i64
    %12 = arith.muli %9, %c128_i64 : i64
    %13 = arith.muli %6, %c64_i64 : i64
    %14 = arith.addi %12, %13 : i64
    %15 = arith.muli %9, %c64_i64 : i64
    %16 = arith.muli %6, %c32_i64 : i64
    %17 = arith.addi %15, %16 : i64
    %18 = arith.extsi %8 : i32 to i64
    %19 = arith.muli %3, %18 : i64
    %20 = arith.addi %19, %9 : i64
    %21 = arith.muli %20, %c64_i64 : i64
    %22 = arith.addi %21, %16 : i64
    %23 = tensor.empty() : tensor<64xf32>
    %24 = linalg.fill ins(%arg6 : f32) outs(%23 : tensor<64xf32>) -> tensor<64xf32>
    %25:5 = scf.for %arg15 = %c0_i32 to %arg8 step %c1_i32 iter_args(%arg16 = %10, %arg17 = %10, %arg18 = %11, %arg19 = %11, %arg20 = %1) -> (i64, i64, i64, i64, tensor<64x32xf32>)  : i32 {
      %26 = arith.index_cast %14 : i64 to index
      %27 = arith.index_cast %arg16 : i64 to index
      %28 = arith.addi %26, %27 : index
      %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%28], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1], offset: ?>>
      %29 = arith.index_cast %arg17 : i64 to index
      %30 = arith.addi %26, %29 : index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%30], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1], offset: ?>>
      %31 = arith.index_cast %17 : i64 to index
      %32 = arith.index_cast %arg18 : i64 to index
      %33 = arith.addi %31, %32 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg4 to offset: [%33], sizes: [32], strides: [1] : memref<?xf32> to memref<32xf32, strided<[1], offset: ?>>
      %34 = arith.index_cast %22 : i64 to index
      %35 = arith.index_cast %arg19 : i64 to index
      %36 = arith.addi %34, %35 : index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%36], sizes: [32], strides: [1] : memref<?xf32> to memref<32xf32, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<64xf32>
      %37 = arith.index_cast %10 : i64 to index
      %38 = arith.addi %37, %c64 : index
      %39 = arith.maxsi %37, %c64 : index
      %40 = arith.minsi %38, %39 : index
      %41 = arith.subi %40, %37 : index
      %42 = arith.cmpi slt, %41, %c64 : index
      scf.if %42 {
        linalg.fill ins(%cst : f32) outs(%alloc : memref<64xf32>)
      } {hivm.unlikely_condition}
      %subview = memref.subview %reinterpret_cast[0] [%41] [1] : memref<64xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_3 = memref.subview %alloc[0] [%41] [1] : memref<64xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview, %subview_3 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %43 = bufferization.to_tensor %alloc restrict writable : memref<64xf32>
      %44 = arith.mulf %43, %24 : tensor<64xf32>
      %alloc_4 = memref.alloc() : memref<64xf32>
      scf.if %42 {
        linalg.fill ins(%cst : f32) outs(%alloc_4 : memref<64xf32>)
      } {hivm.unlikely_condition}
      %subview_5 = memref.subview %reinterpret_cast_0[0] [%41] [1] : memref<64xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_6 = memref.subview %alloc_4[0] [%41] [1] : memref<64xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview_5, %subview_6 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %45 = bufferization.to_tensor %alloc_4 restrict writable : memref<64xf32>
      %alloc_7 = memref.alloc() : memref<32xf32>
      %46 = arith.index_cast %11 : i64 to index
      %47 = arith.addi %46, %c32 : index
      %48 = arith.maxsi %46, %c32 : index
      %49 = arith.minsi %47, %48 : index
      %50 = arith.subi %49, %46 : index
      %51 = arith.cmpi slt, %50, %c32 : index
      scf.if %51 {
        linalg.fill ins(%cst : f32) outs(%alloc_7 : memref<32xf32>)
      } {hivm.unlikely_condition}
      %subview_8 = memref.subview %reinterpret_cast_1[0] [%50] [1] : memref<32xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_9 = memref.subview %alloc_7[0] [%50] [1] : memref<32xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview_8, %subview_9 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %52 = bufferization.to_tensor %alloc_7 restrict writable : memref<32xf32>
      %broadcasted = linalg.broadcast ins(%45 : tensor<64xf32>) outs(%0 : tensor<64x32xf32>) dimensions = [1]
      %broadcasted_10 = linalg.broadcast ins(%52 : tensor<32xf32>) outs(%0 : tensor<64x32xf32>) dimensions = [0]
      %53 = arith.mulf %broadcasted, %broadcasted_10 : tensor<64x32xf32>
      %54 = arith.addf %arg20, %53 : tensor<64x32xf32>
      %broadcasted_11 = linalg.broadcast ins(%44 : tensor<64xf32>) outs(%0 : tensor<64x32xf32>) dimensions = [1]
      %55 = arith.mulf %54, %broadcasted_11 : tensor<64x32xf32>
      %56 = tensor.empty() : tensor<32xf32>
      %57 = linalg.fill ins(%cst : f32) outs(%56 : tensor<32xf32>) -> tensor<32xf32>
      %reduced = linalg.reduce ins(%55 : tensor<64x32xf32>) outs(%57 : tensor<32xf32>) dimensions = [0]
        (%in: f32, %init: f32) {
          %62 = arith.addf %in, %init : f32
          linalg.yield %62 : f32
        }
      %extracted_slice = tensor.extract_slice %reduced[0] [%50] [1] : tensor<32xf32> to tensor<?xf32>
      %subview_12 = memref.subview %reinterpret_cast_2[0] [%50] [1] : memref<32xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %extracted_slice in writable %subview_12 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
      %58 = arith.addi %arg16, %c128_i64 : i64
      %59 = arith.addi %arg17, %c128_i64 : i64
      %60 = arith.addi %arg18, %c64_i64 : i64
      %61 = arith.addi %arg19, %c64_i64 : i64
      scf.yield %58, %59, %60, %61, %54 : i64, i64, i64, i64, tensor<64x32xf32>
    }
    return
  }
}
