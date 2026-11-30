// REQUIRES: enable-lir-compile
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-hfusion-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --enable-auto-bind-sub-block=true --disable-ffts --limit-auto-multi-buffer-of-local-buffer=no-limit --enable-vf-merge-level=1 --save-temps=%t.temps -o %t
// RUN: FileCheck %s --check-prefix=CONTRACT < %t.program_split.json
// RUN: FileCheck %s --check-prefix=FINAL < %t.temps/module.hivm.opt.mlir
// CONTRACT-DAG: "kind":"split_mix_half_grid"
// CONTRACT-DAG: "distribution":"resident_adjacent"
// CONTRACT-DAG: "kind":"program_loop_tiles"
// FINAL-DAG: program_loop = 1 : i32
// FINAL-DAG: paired_loop_domains = 1 : i32
// FINAL-DAG: call @load_gm_to_cbuf_1d_float
// FINAL-DAG: call @l12ub_2d_to_2d_float(
// FINAL-DAG: call @l12ub_2d_to_2d_float_sub1(
// Unequal-peer semantic fixture derived from recurrent-forward row525*, larger K8193/BK16384/BV1; original
// Odd pid0 executes one fewer original timestep; all input sizes retained. Tests the normal
// ordinary-MB capacity failure -> L1 retry, partial-K delivery, scalar
// induction cloning, loop-carried state and complete resident programs.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @fused_recurrent_fwd_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: f32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c1 = arith.constant 1 : index
    %c8193 = arith.constant 8193 : index
    %c16384 = arith.constant 16384 : index
    %cst = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c2_i64 = arith.constant 2 : i64
    %c16384_i64 = arith.constant 16384 : i64
    %c8193_i64 = arith.constant 8193 : i64
    %c32_i64 = arith.constant 32 : i64
    %c64_i32 = arith.constant 64 : i32
    %c16386_i64 = arith.constant 16386 : i64
    %c64_i64 = arith.constant 64 : i64
    %0 = tensor.empty() : tensor<16384x1xf32>
    %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<16384x1xf32>) -> tensor<16384x1xf32>
    %2 = arith.extsi %arg12 : i32 to i64
    %3 = arith.extsi %arg13 : i32 to i64
    %4 = arith.extsi %arg14 : i32 to i64
    %5 = arith.divsi %4, %c2_i64 : i64
    %6 = arith.remsi %4, %c2_i64 : i64
    %7 = arith.extsi %arg8 : i32 to i64
    %8 = arith.muli %arg7, %arg8 : i32
    %9 = arith.muli %5, %7 : i64
    %10 = arith.muli %3, %c16384_i64 : i64
    %11 = arith.muli %9, %c16386_i64 : i64
    %12 = arith.muli %6, %c8193_i64 : i64
    %13 = arith.addi %11, %12 : i64
    %14 = arith.muli %9, %c64_i64 : i64
    %15 = arith.muli %6, %c32_i64 : i64
    %16 = arith.addi %14, %15 : i64
    %17 = arith.extsi %8 : i32 to i64
    %18 = arith.muli %3, %17 : i64
    %19 = arith.addi %18, %9 : i64
    %20 = arith.muli %19, %c64_i64 : i64
    %21 = arith.addi %20, %15 : i64
    %22 = arith.cmpi slt, %2, %c32_i64 : i64
    %23 = tensor.empty() : tensor<16384xf32>
    %24 = linalg.fill ins(%arg6 : f32) outs(%23 : tensor<16384xf32>) -> tensor<16384xf32>
    %peerParity = arith.andi %arg12, %c1_i32 : i32
    %peerUpper = arith.subi %arg8, %peerParity : i32
    %25:5 = scf.for %arg15 = %c0_i32 to %peerUpper step %c1_i32 iter_args(%arg16 = %10, %arg17 = %10, %arg18 = %c0_i32, %arg19 = %c0_i32, %arg20 = %1) -> (i64, i64, i32, i32, tensor<16384x1xf32>)  : i32 {
      %26 = arith.index_cast %13 : i64 to index
      %27 = arith.index_cast %arg16 : i64 to index
      %28 = arith.addi %26, %27 : index
      %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%28], sizes: [16384], strides: [1] : memref<?xf32> to memref<16384xf32, strided<[1], offset: ?>>
      %29 = arith.index_cast %arg17 : i64 to index
      %30 = arith.addi %26, %29 : index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%30], sizes: [16384], strides: [1] : memref<?xf32> to memref<16384xf32, strided<[1], offset: ?>>
      %31 = arith.index_cast %16 : i64 to index
      %32 = arith.index_cast %arg12 : i32 to index
      %33 = arith.addi %31, %32 : index
      %34 = arith.index_cast %arg18 : i32 to index
      %35 = arith.addi %33, %34 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg4 to offset: [%35], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
      %36 = arith.index_cast %21 : i64 to index
      %37 = arith.addi %36, %32 : index
      %38 = arith.index_cast %arg19 : i32 to index
      %39 = arith.addi %37, %38 : index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%39], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<16384xf32>
      %40 = arith.index_cast %10 : i64 to index
      %41 = arith.addi %40, %c16384 : index
      %42 = arith.maxsi %40, %c8193 : index
      %43 = arith.minsi %41, %42 : index
      %44 = arith.subi %43, %40 : index
      %45 = arith.cmpi slt, %44, %c16384 : index
      scf.if %45 {
        linalg.fill ins(%cst : f32) outs(%alloc : memref<16384xf32>)
      } {hivm.unlikely_condition}
      %subview = memref.subview %reinterpret_cast[0] [%44] [1] : memref<16384xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_3 = memref.subview %alloc[0] [%44] [1] : memref<16384xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview, %subview_3 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %46 = bufferization.to_tensor %alloc restrict writable : memref<16384xf32>
      %47 = arith.mulf %46, %24 : tensor<16384xf32>
      %alloc_4 = memref.alloc() : memref<16384xf32>
      scf.if %45 {
        linalg.fill ins(%cst : f32) outs(%alloc_4 : memref<16384xf32>)
      } {hivm.unlikely_condition}
      %subview_5 = memref.subview %reinterpret_cast_0[0] [%44] [1] : memref<16384xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_6 = memref.subview %alloc_4[0] [%44] [1] : memref<16384xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview_5, %subview_6 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %48 = bufferization.to_tensor %alloc_4 restrict writable : memref<16384xf32>
      %alloc_7 = memref.alloc() : memref<1xf32>
      %49 = arith.index_castui %22 : i1 to index
      %50 = arith.cmpi slt, %49, %c1 : index
      scf.if %50 {
        linalg.fill ins(%cst : f32) outs(%alloc_7 : memref<1xf32>)
      } {hivm.unlikely_condition}
      %subview_8 = memref.subview %reinterpret_cast_1[0] [%49] [1] : memref<1xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_9 = memref.subview %alloc_7[0] [%49] [1] : memref<1xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview_8, %subview_9 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %51 = bufferization.to_tensor %alloc_7 restrict writable : memref<1xf32>
      %expanded = tensor.expand_shape %48 [[0, 1]] output_shape [16384, 1] : tensor<16384xf32> into tensor<16384x1xf32>
      %broadcasted = linalg.broadcast ins(%51 : tensor<1xf32>) outs(%0 : tensor<16384x1xf32>) dimensions = [0] 
      %52 = arith.mulf %expanded, %broadcasted : tensor<16384x1xf32>
      %53 = arith.addf %arg20, %52 : tensor<16384x1xf32>
      %expanded_10 = tensor.expand_shape %47 [[0, 1]] output_shape [16384, 1] : tensor<16384xf32> into tensor<16384x1xf32>
      %54 = arith.mulf %53, %expanded_10 : tensor<16384x1xf32>
      %55 = tensor.empty() : tensor<1xf32>
      %56 = linalg.fill ins(%cst : f32) outs(%55 : tensor<1xf32>) -> tensor<1xf32>
      %reduced = linalg.reduce ins(%54 : tensor<16384x1xf32>) outs(%56 : tensor<1xf32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %61 = arith.addf %in, %init : f32
          linalg.yield %61 : f32
        }
      %extracted_slice = tensor.extract_slice %reduced[0] [%49] [1] : tensor<1xf32> to tensor<?xf32>
      %subview_11 = memref.subview %reinterpret_cast_2[0] [%49] [1] : memref<1xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %extracted_slice in writable %subview_11 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
      %57 = arith.addi %arg16, %c16386_i64 : i64
      %58 = arith.addi %arg17, %c16386_i64 : i64
      %59 = arith.addi %arg18, %c64_i32 : i32
      %60 = arith.addi %arg19, %c64_i32 : i32
      scf.yield %57, %58, %59, %60, %53 : i64, i64, i32, i32, tensor<16384x1xf32>
    }
    %finalState = tensor.extract_slice %25#4[0, 0] [1, 1] [1, 1] : tensor<16384x1xf32> to tensor<1xf32>
    %finalDestination = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %finalState in writable %finalDestination : (tensor<1xf32>, memref<1xf32, strided<[1], offset: ?>>) -> ()
    return
  }
}

