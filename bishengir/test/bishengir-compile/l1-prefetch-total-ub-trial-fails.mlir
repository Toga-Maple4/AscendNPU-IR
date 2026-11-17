// Original row296 BF16 BN8/BD4096. Selected X is only 64 KiB (two slots
// fit UB), and L1 staging fits; computation still cannot fit final UB.
// The trial must occur, then preserve the permitted ordinary fallback. Neither
// attempt succeeds for this original candidate, so no success artifact survives.
// RUN: not bishengir-compile %s --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true -o %t.o > %t.log 2>&1
// RUN: FileCheck %s < %t.log
// RUN: not test -e %t.o
// RUN: not test -e %t.o.program_split.json
// Without actual multibuffering, total UB failure alone must not trigger L1.
// RUN: not bishengir-compile %s --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=false --enable-program-split-mix=true -o %t.single.o > %t.single.log 2>&1
// RUN: not grep "trying New-L1" %t.single.log
// RUN: not test -e %t.single.o
// RUN: not test -e %t.single.o.program_split.json
// CHECK: trying New-L1 after UB failure and confirmed selected-input multibuffering
// CHECK: ub overflow
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @_weighted_layer_norm_fwd(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg8: i32, %arg9: i32, %arg10: f32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : bf16
    %cst_0 = arith.constant 1.000000e+00 : f32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c4096 = arith.constant 4096 : index
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c8_i32 = arith.constant 8 : i32
    %0 = tensor.empty() : tensor<8x4096xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<8x4096xf32>) -> tensor<8x4096xf32>
    %2 = tensor.empty() : tensor<8xf32>
    %3 = linalg.fill ins(%cst_0 : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
    %4 = arith.muli %arg16, %c8_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %arg11 : i32 to index
    %7 = arith.muli %5, %6 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%7], sizes: [8, 4096], strides: [%6, 1] : memref<?xbf16> to memref<8x4096xbf16, strided<[?, 1], offset: ?>>
    %alloc = memref.alloc() : memref<8x4096xbf16>
    %8 = arith.addi %5, %c8 : index
    %9 = arith.index_cast %arg8 : i32 to index
    %10 = arith.maxsi %5, %9 : index
    %11 = arith.minsi %8, %10 : index
    %12 = arith.subi %11, %5 : index
    %13 = arith.index_cast %arg9 : i32 to index
    %14 = arith.maxsi %13, %c0 : index
    %15 = arith.minsi %14, %c4096 : index
    %16 = arith.minsi %12, %c8 : index
    %17 = arith.maxsi %16, %c0 : index
    %18 = arith.minsi %15, %c4096 : index
    %19 = arith.maxsi %18, %c0 : index
    %20 = arith.cmpi slt, %17, %c8 : index
    %21 = arith.cmpi slt, %19, %c4096 : index
    %22 = arith.ori %20, %21 : i1
    scf.if %22 {
      linalg.fill ins(%cst : bf16) outs(%alloc : memref<8x4096xbf16>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast[0, 0] [%17, %19] [1, 1] : memref<8x4096xbf16, strided<[?, 1], offset: ?>> to memref<?x?xbf16, strided<[?, 1], offset: ?>>
    %subview_2 = memref.subview %alloc[0, 0] [%17, %19] [1, 1] : memref<8x4096xbf16> to memref<?x?xbf16, strided<[4096, 1]>>
    memref.copy %subview, %subview_2 : memref<?x?xbf16, strided<[?, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1]>>
    %23 = bufferization.to_tensor %alloc restrict writable : memref<8x4096xbf16>
    %24 = arith.extf %23 : tensor<8x4096xbf16> to tensor<8x4096xf32>
    %25 = linalg.fill ins(%cst_1 : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
    %reduced = linalg.reduce ins(%24 : tensor<8x4096xf32>) outs(%25 : tensor<8xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %48 = arith.addf %in, %init : f32
        linalg.yield %48 : f32
      }
    %26 = arith.sitofp %arg9 : i32 to f32
    %27 = linalg.fill ins(%26 : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
    %28 = arith.divf %reduced, %27 : tensor<8xf32>
    %broadcasted = linalg.broadcast ins(%28 : tensor<8xf32>) outs(%0 : tensor<8x4096xf32>) dimensions = [1]
    %29 = arith.subf %24, %broadcasted : tensor<8x4096xf32>
    %extracted_slice = tensor.extract_slice %29[0, 0] [%17, %19] [1, 1] : tensor<8x4096xf32> to tensor<?x?xf32>
    %inserted_slice = tensor.insert_slice %extracted_slice into %1[0, 0] [%17, %19] [1, 1] : tensor<?x?xf32> into tensor<8x4096xf32>
    %30 = arith.mulf %inserted_slice, %inserted_slice : tensor<8x4096xf32>
    %31 = arith.addf %30, %1 : tensor<8x4096xf32>
    %reduced_3 = linalg.reduce ins(%31 : tensor<8x4096xf32>) outs(%25 : tensor<8xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %48 = arith.addf %in, %init : f32
        linalg.yield %48 : f32
      }
    %32 = arith.divf %reduced_3, %27 : tensor<8xf32>
    %33 = linalg.fill ins(%arg10 : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
    %34 = arith.addf %32, %33 : tensor<8xf32>
    %35 = math.sqrt %34 : tensor<8xf32>
    %36 = arith.divf %3, %35 : tensor<8xf32>
    %reinterpret_cast_4 = memref.reinterpret_cast %arg6 to offset: [%5], sizes: [8], strides: [1] : memref<?xf32> to memref<8xf32, strided<[1], offset: ?>>
    %extracted_slice_5 = tensor.extract_slice %28[0] [%12] [1] : tensor<8xf32> to tensor<?xf32>
    %subview_6 = memref.subview %reinterpret_cast_4[0] [%12] [1] : memref<8xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_5 in writable %subview_6 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    %reinterpret_cast_7 = memref.reinterpret_cast %arg7 to offset: [%5], sizes: [8], strides: [1] : memref<?xf32> to memref<8xf32, strided<[1], offset: ?>>
    %extracted_slice_8 = tensor.extract_slice %36[0] [%12] [1] : tensor<8xf32> to tensor<?xf32>
    %subview_9 = memref.subview %reinterpret_cast_7[0] [%12] [1] : memref<8xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_8 in writable %subview_9 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    %broadcasted_10 = linalg.broadcast ins(%36 : tensor<8xf32>) outs(%0 : tensor<8x4096xf32>) dimensions = [1]
    %37 = arith.mulf %inserted_slice, %broadcasted_10 : tensor<8x4096xf32>
    %reinterpret_cast_11 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1, 4096], strides: [4096, 1] : memref<?xbf16> to memref<1x4096xbf16, strided<[4096, 1]>>
    %alloc_12 = memref.alloc() : memref<1x4096xbf16>
    %38 = arith.cmpi slt, %15, %c4096 : index
    scf.if %38 {
      linalg.fill ins(%cst : bf16) outs(%alloc_12 : memref<1x4096xbf16>)
    } {hivm.unlikely_condition}
    %subview_13 = memref.subview %reinterpret_cast_11[0, 0] [1, %15] [1, 1] : memref<1x4096xbf16, strided<[4096, 1]>> to memref<1x?xbf16, strided<[4096, 1]>>
    %subview_14 = memref.subview %alloc_12[0, 0] [1, %15] [1, 1] : memref<1x4096xbf16> to memref<1x?xbf16, strided<[4096, 1]>>
    memref.copy %subview_13, %subview_14 : memref<1x?xbf16, strided<[4096, 1]>> to memref<1x?xbf16, strided<[4096, 1]>>
    %39 = bufferization.to_tensor %alloc_12 restrict writable : memref<1x4096xbf16>
    %40 = arith.extf %39 : tensor<1x4096xbf16> to tensor<1x4096xf32>
    %reinterpret_cast_15 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1, 4096], strides: [4096, 1] : memref<?xbf16> to memref<1x4096xbf16, strided<[4096, 1]>>
    %alloc_16 = memref.alloc() : memref<1x4096xbf16>
    scf.if %38 {
      linalg.fill ins(%cst : bf16) outs(%alloc_16 : memref<1x4096xbf16>)
    } {hivm.unlikely_condition}
    %subview_17 = memref.subview %reinterpret_cast_15[0, 0] [1, %15] [1, 1] : memref<1x4096xbf16, strided<[4096, 1]>> to memref<1x?xbf16, strided<[4096, 1]>>
    %subview_18 = memref.subview %alloc_16[0, 0] [1, %15] [1, 1] : memref<1x4096xbf16> to memref<1x?xbf16, strided<[4096, 1]>>
    memref.copy %subview_17, %subview_18 : memref<1x?xbf16, strided<[4096, 1]>> to memref<1x?xbf16, strided<[4096, 1]>>
    %41 = bufferization.to_tensor %alloc_16 restrict writable : memref<1x4096xbf16>
    %42 = arith.extf %41 : tensor<1x4096xbf16> to tensor<1x4096xf32>
    %collapsed = tensor.collapse_shape %40 [[0, 1]] : tensor<1x4096xf32> into tensor<4096xf32>
    %broadcasted_19 = linalg.broadcast ins(%collapsed : tensor<4096xf32>) outs(%0 : tensor<8x4096xf32>) dimensions = [0]
    %43 = arith.mulf %37, %broadcasted_19 : tensor<8x4096xf32>
    %collapsed_20 = tensor.collapse_shape %42 [[0, 1]] : tensor<1x4096xf32> into tensor<4096xf32>
    %broadcasted_21 = linalg.broadcast ins(%collapsed_20 : tensor<4096xf32>) outs(%0 : tensor<8x4096xf32>) dimensions = [0]
    %44 = arith.addf %43, %broadcasted_21 : tensor<8x4096xf32>
    %45 = arith.index_cast %arg12 : i32 to index
    %46 = arith.muli %5, %45 : index
    %reinterpret_cast_22 = memref.reinterpret_cast %arg3 to offset: [%46], sizes: [8, 4096], strides: [%45, 1] : memref<?xbf16> to memref<8x4096xbf16, strided<[?, 1], offset: ?>>
    %47 = arith.truncf %44 : tensor<8x4096xf32> to tensor<8x4096xbf16>
    %extracted_slice_23 = tensor.extract_slice %47[0, 0] [%17, %19] [1, 1] : tensor<8x4096xbf16> to tensor<?x?xbf16>
    %subview_24 = memref.subview %reinterpret_cast_22[0, 0] [%17, %19] [1, 1] : memref<8x4096xbf16, strided<[?, 1], offset: ?>> to memref<?x?xbf16, strided<[?, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_23 in writable %subview_24 : (tensor<?x?xbf16>, memref<?x?xbf16, strided<[?, 1], offset: ?>>) -> ()
    return
  }
}
