// Generic mixed-element selected inputs preserve each original cast and width.
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --disable-ffts --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --enable-vf-fusion=true --enable-auto-bind-sub-block=true --limit-auto-multi-buffer-of-local-buffer=no-limit --enable-vf-merge-level=1 --save-temps=%t.dir -o %t
// RUN: FileCheck %s < %t.program_split.json
// CHECK: "kind":"split_mix_half_grid"
// CHECK-SAME: "input_tiles":[{"cols":2048,"element_bits":32,"rows":8},{"cols":2048,"element_bits":16,"rows":1},{"cols":2048,"element_bits":16,"rows":1}]
// RUN: FileCheck %s --check-prefix=FINAL < %t.dir/module.hivm.opt.mlir
// FINAL-DAG: call @l12ub_2d_to_2d_float(
// FINAL-DAG: call @l12ub_2d_to_2d_half(
// FINAL-DAG: call @l12ub_2d_to_2d_bfloat16_t(
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @generic_mixed_element_inputs(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg8: i32, %arg9: i32, %arg10: f32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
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
    %zero_f16 = arith.constant 0.0 : f16
    %reinterpret_cast_10 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1, 2048], strides: [2048, 1] : memref<?xf16> to memref<1x2048xf16, strided<[2048, 1]>>
    %alloc_11 = memref.alloc() : memref<1x2048xf16>
    %37 = arith.cmpi slt, %15, %c2048 : index
    scf.if %37 {
      linalg.fill ins(%zero_f16 : f16) outs(%alloc_11 : memref<1x2048xf16>)
    } {hivm.unlikely_condition}
    %subview_12 = memref.subview %reinterpret_cast_10[0, 0] [1, %15] [1, 1] : memref<1x2048xf16, strided<[2048, 1]>> to memref<1x?xf16, strided<[2048, 1]>>
    %subview_13 = memref.subview %alloc_11[0, 0] [1, %15] [1, 1] : memref<1x2048xf16> to memref<1x?xf16, strided<[2048, 1]>>
    memref.copy %subview_12, %subview_13 : memref<1x?xf16, strided<[2048, 1]>> to memref<1x?xf16, strided<[2048, 1]>>
    %38 = bufferization.to_tensor %alloc_11 restrict writable : memref<1x2048xf16>
    %wide_w = arith.extf %38 : tensor<1x2048xf16> to tensor<1x2048xf32>
    %zero_bf16 = arith.constant 0.0 : bf16
    %reinterpret_cast_14 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1, 2048], strides: [2048, 1] : memref<?xbf16> to memref<1x2048xbf16, strided<[2048, 1]>>
    %alloc_15 = memref.alloc() : memref<1x2048xbf16>
    scf.if %37 {
      linalg.fill ins(%zero_bf16 : bf16) outs(%alloc_15 : memref<1x2048xbf16>)
    } {hivm.unlikely_condition}
    %subview_16 = memref.subview %reinterpret_cast_14[0, 0] [1, %15] [1, 1] : memref<1x2048xbf16, strided<[2048, 1]>> to memref<1x?xbf16, strided<[2048, 1]>>
    %subview_17 = memref.subview %alloc_15[0, 0] [1, %15] [1, 1] : memref<1x2048xbf16> to memref<1x?xbf16, strided<[2048, 1]>>
    memref.copy %subview_16, %subview_17 : memref<1x?xbf16, strided<[2048, 1]>> to memref<1x?xbf16, strided<[2048, 1]>>
    %39 = bufferization.to_tensor %alloc_15 restrict writable : memref<1x2048xbf16>
    %wide_b = arith.extf %39 : tensor<1x2048xbf16> to tensor<1x2048xf32>
    %collapsed = tensor.collapse_shape %wide_w [[0, 1]] : tensor<1x2048xf32> into tensor<2048xf32>
    %broadcasted_18 = linalg.broadcast ins(%collapsed : tensor<2048xf32>) outs(%0 : tensor<8x2048xf32>) dimensions = [0]
    %40 = arith.mulf %36, %broadcasted_18 : tensor<8x2048xf32>
    %collapsed_19 = tensor.collapse_shape %wide_b [[0, 1]] : tensor<1x2048xf32> into tensor<2048xf32>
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

// RUN: python3 %S/Inputs/check_mixed_input_widths.py %s bishengir-compile %t.widths
// RUN: python3 %S/Inputs/check_initialization_participation.py %t.dir/module.hivm.opt.mlir
// RUN: python3 %S/Inputs/check_initialization_participation.py %t.widths.temps/module.hivm.opt.mlir
// RUN: python3 %S/Inputs/check_mixed_input_widths.py %s bishengir-compile %t.loop --program-loop
