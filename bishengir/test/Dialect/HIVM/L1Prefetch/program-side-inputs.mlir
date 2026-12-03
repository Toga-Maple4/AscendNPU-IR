// Original weighted LayerNorm forward row294, BN8/BD2048; no workload edits.
// RUN: bishengir-opt %s --l1-prefetch-analyze --l1-prefetch-normalize | FileCheck %s
// RUN: sed 's/ascend.memory.pointer_args_noalias, //' %s | bishengir-opt --l1-prefetch-analyze | FileCheck %s --check-prefix=NOALIAS
// RUN: sed 's/reinterpret_cast %arg4 /reinterpret_cast %arg3 /' %s | bishengir-opt --l1-prefetch-analyze | FileCheck %s --check-prefix=SIDEALIAS
// RUN: sed 's/arith.ori %20, %21/arith.andi %20, %21/' %s | bishengir-opt --l1-prefetch-analyze | FileCheck %s --check-prefix=PADDING
// Equivalent predicate spelling must reach normalization, not just acceptance.
// RUN: sed 's/^    %20 = arith.cmpi slt, %17,/%equiv = arith.addi %17, %c0 : index\n    %20 = arith.cmpi slt, %equiv,/' %s | bishengir-opt --l1-prefetch-analyze --l1-prefetch-normalize | FileCheck %s
// RUN: sed 's/^    %20 = arith.cmpi slt, %17,/%wrong = arith.addi %17, %c8 : index\n    %20 = arith.cmpi slt, %wrong,/' %s | bishengir-opt --l1-prefetch-analyze | FileCheck %s --check-prefix=PADDING
// NOALIAS: l1_prefetch_ps.reject_reason = "missing_pointer_noalias_contract"
// SIDEALIAS: l1_prefetch_ps.reject_reason = "unproved_pointer_overlap"
// PADDING: l1_prefetch_ps.reject_reason = "program_unproved_padding"
// X, W and B are all staged with their own geometry (8x2048 plus two 1x2048
// vectors). Preserve the original conditional initialization before the staged
// loads. Do not rebuild input tensors with extract/insert_slice.
// CHECK: program_split.launch = {
// CHECK-SAME: input_args = array<i32: 2, 4, 5>
// CHECK-SAME: input_element_bits = array<i32: 32, 32, 32>
// CHECK-SAME: input_tile_cols = array<i64: 2048, 2048, 2048>
// CHECK-SAME: input_tile_rows = array<i64: 8, 1, 1>
// CHECK-SAME: output_arg = 3 : i32
// CHECK-SAME: program_tile = 1 : i32
// CHECK: scf.if
// CHECK: linalg.fill {{.*}}outs({{.*}} : memref<8x2048xf32>)
// CHECK: hivm.hir.load
// CHECK-SAME: program_split.preserve_padding
// CHECK-NOT: tensor.insert_slice
// CHECK: linalg.reduce
// CHECK: bufferization.materialize_in_destination
// CHECK: bufferization.materialize_in_destination
// CHECK: hivm.hir.load
// CHECK-SAME: program_split.preserve_padding
// CHECK: hivm.hir.load
// CHECK-SAME: program_split.preserve_padding
// CHECK-NOT: memref.copy
// CHECK: bufferization.materialize_in_destination
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @_weighted_layer_norm_fwd(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg8: i32, %arg9: i32, %arg10: f32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c2048 = arith.constant 2048 : index
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c8_i32 = arith.constant 8 : i32
    %0 = tensor.empty() : tensor<8x2048xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<8x2048xf32>) -> tensor<8x2048xf32>
    %2 = tensor.empty() : tensor<8xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
    %4 = arith.muli %arg16, %c8_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %arg11 : i32 to index
    %7 = arith.muli %5, %6 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%7], sizes: [8, 2048], strides: [%6, 1] : memref<?xf32> to memref<8x2048xf32, strided<[?, 1], offset: ?>>
    %alloc = memref.alloc() : memref<8x2048xf32>
    %8 = arith.addi %5, %c8 : index
    %9 = arith.index_cast %arg8 : i32 to index
    %10 = arith.maxsi %5, %9 : index
    %11 = arith.minsi %8, %10 : index
    %12 = arith.subi %11, %5 : index
    %13 = arith.index_cast %arg9 : i32 to index
    %14 = arith.maxsi %13, %c0 : index
    %15 = arith.minsi %14, %c2048 : index
    %16 = arith.minsi %12, %c8 : index
    %17 = arith.maxsi %16, %c0 : index
    %18 = arith.minsi %15, %c2048 : index
    %19 = arith.maxsi %18, %c0 : index
    %20 = arith.cmpi slt, %17, %c8 : index
    %21 = arith.cmpi slt, %19, %c2048 : index
    %22 = arith.ori %20, %21 : i1
    scf.if %22 {
      linalg.fill ins(%cst_0 : f32) outs(%alloc : memref<8x2048xf32>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast[0, 0] [%17, %19] [1, 1] : memref<8x2048xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[?, 1], offset: ?>>
    %subview_1 = memref.subview %alloc[0, 0] [%17, %19] [1, 1] : memref<8x2048xf32> to memref<?x?xf32, strided<[2048, 1]>>
    memref.copy %subview, %subview_1 : memref<?x?xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1]>>
    %23 = bufferization.to_tensor %alloc restrict writable : memref<8x2048xf32>
    %24 = linalg.fill ins(%cst_0 : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
    %reduced = linalg.reduce ins(%23 : tensor<8x2048xf32>) outs(%24 : tensor<8xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %44 = arith.addf %in, %init : f32
        linalg.yield %44 : f32
      }
    %25 = arith.sitofp %arg9 : i32 to f32
    %26 = linalg.fill ins(%25 : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
    %27 = arith.divf %reduced, %26 : tensor<8xf32>
    %broadcasted = linalg.broadcast ins(%27 : tensor<8xf32>) outs(%0 : tensor<8x2048xf32>) dimensions = [1]
    %28 = arith.subf %23, %broadcasted : tensor<8x2048xf32>
    %extracted_slice = tensor.extract_slice %28[0, 0] [%17, %19] [1, 1] : tensor<8x2048xf32> to tensor<?x?xf32>
    %inserted_slice = tensor.insert_slice %extracted_slice into %1[0, 0] [%17, %19] [1, 1] : tensor<?x?xf32> into tensor<8x2048xf32>
    %29 = arith.mulf %inserted_slice, %inserted_slice : tensor<8x2048xf32>
    %30 = arith.addf %29, %1 : tensor<8x2048xf32>
    %reduced_2 = linalg.reduce ins(%30 : tensor<8x2048xf32>) outs(%24 : tensor<8xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %44 = arith.addf %in, %init : f32
        linalg.yield %44 : f32
      }
    %31 = arith.divf %reduced_2, %26 : tensor<8xf32>
    %32 = linalg.fill ins(%arg10 : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
    %33 = arith.addf %31, %32 : tensor<8xf32>
    %34 = math.sqrt %33 : tensor<8xf32>
    %35 = arith.divf %3, %34 : tensor<8xf32>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg6 to offset: [%5], sizes: [8], strides: [1] : memref<?xf32> to memref<8xf32, strided<[1], offset: ?>>
    %extracted_slice_4 = tensor.extract_slice %27[0] [%12] [1] : tensor<8xf32> to tensor<?xf32>
    %subview_5 = memref.subview %reinterpret_cast_3[0] [%12] [1] : memref<8xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_4 in writable %subview_5 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    %reinterpret_cast_6 = memref.reinterpret_cast %arg7 to offset: [%5], sizes: [8], strides: [1] : memref<?xf32> to memref<8xf32, strided<[1], offset: ?>>
    %extracted_slice_7 = tensor.extract_slice %35[0] [%12] [1] : tensor<8xf32> to tensor<?xf32>
    %subview_8 = memref.subview %reinterpret_cast_6[0] [%12] [1] : memref<8xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_7 in writable %subview_8 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    %broadcasted_9 = linalg.broadcast ins(%35 : tensor<8xf32>) outs(%0 : tensor<8x2048xf32>) dimensions = [1]
    %36 = arith.mulf %inserted_slice, %broadcasted_9 : tensor<8x2048xf32>
    %reinterpret_cast_10 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1, 2048], strides: [2048, 1] : memref<?xf32> to memref<1x2048xf32, strided<[2048, 1]>>
    %alloc_11 = memref.alloc() : memref<1x2048xf32>
    %37 = arith.cmpi slt, %15, %c2048 : index
    scf.if %37 {
      linalg.fill ins(%cst_0 : f32) outs(%alloc_11 : memref<1x2048xf32>)
    } {hivm.unlikely_condition}
    %subview_12 = memref.subview %reinterpret_cast_10[0, 0] [1, %15] [1, 1] : memref<1x2048xf32, strided<[2048, 1]>> to memref<1x?xf32, strided<[2048, 1]>>
    %subview_13 = memref.subview %alloc_11[0, 0] [1, %15] [1, 1] : memref<1x2048xf32> to memref<1x?xf32, strided<[2048, 1]>>
    memref.copy %subview_12, %subview_13 : memref<1x?xf32, strided<[2048, 1]>> to memref<1x?xf32, strided<[2048, 1]>>
    %38 = bufferization.to_tensor %alloc_11 restrict writable : memref<1x2048xf32>
    %reinterpret_cast_14 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1, 2048], strides: [2048, 1] : memref<?xf32> to memref<1x2048xf32, strided<[2048, 1]>>
    %alloc_15 = memref.alloc() : memref<1x2048xf32>
    scf.if %37 {
      linalg.fill ins(%cst_0 : f32) outs(%alloc_15 : memref<1x2048xf32>)
    } {hivm.unlikely_condition}
    %subview_16 = memref.subview %reinterpret_cast_14[0, 0] [1, %15] [1, 1] : memref<1x2048xf32, strided<[2048, 1]>> to memref<1x?xf32, strided<[2048, 1]>>
    %subview_17 = memref.subview %alloc_15[0, 0] [1, %15] [1, 1] : memref<1x2048xf32> to memref<1x?xf32, strided<[2048, 1]>>
    memref.copy %subview_16, %subview_17 : memref<1x?xf32, strided<[2048, 1]>> to memref<1x?xf32, strided<[2048, 1]>>
    %39 = bufferization.to_tensor %alloc_15 restrict writable : memref<1x2048xf32>
    %collapsed = tensor.collapse_shape %38 [[0, 1]] : tensor<1x2048xf32> into tensor<2048xf32>
    %broadcasted_18 = linalg.broadcast ins(%collapsed : tensor<2048xf32>) outs(%0 : tensor<8x2048xf32>) dimensions = [0]
    %40 = arith.mulf %36, %broadcasted_18 : tensor<8x2048xf32>
    %collapsed_19 = tensor.collapse_shape %39 [[0, 1]] : tensor<1x2048xf32> into tensor<2048xf32>
    %broadcasted_20 = linalg.broadcast ins(%collapsed_19 : tensor<2048xf32>) outs(%0 : tensor<8x2048xf32>) dimensions = [0]
    %41 = arith.addf %40, %broadcasted_20 : tensor<8x2048xf32>
    %42 = arith.index_cast %arg12 : i32 to index
    %43 = arith.muli %5, %42 : index
    %reinterpret_cast_21 = memref.reinterpret_cast %arg3 to offset: [%43], sizes: [8, 2048], strides: [%42, 1] : memref<?xf32> to memref<8x2048xf32, strided<[?, 1], offset: ?>>
    %extracted_slice_22 = tensor.extract_slice %41[0, 0] [%17, %19] [1, 1] : tensor<8x2048xf32> to tensor<?x?xf32>
    %subview_23 = memref.subview %reinterpret_cast_21[0, 0] [%17, %19] [1, 1] : memref<8x2048xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[?, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_22 in writable %subview_23 : (tensor<?x?xf32>, memref<?x?xf32, strided<[?, 1], offset: ?>>) -> ()
    return
  }
}

// RUN: python3 %S/Inputs/check_padding_value_scope.py %s bishengir-opt bishengir-compile %t.padding
