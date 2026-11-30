// REQUIRES: enable-lir-compile
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-hfusion-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --enable-auto-bind-sub-block=true --disable-ffts --limit-auto-multi-buffer-of-local-buffer=no-limit --enable-vf-merge-level=1 --save-temps=%t.temps -o %t
// RUN: FileCheck %s --check-prefix=CONTRACT < %t.program_split.json
// RUN: FileCheck %s --check-prefix=FINAL < %t.temps/module.hivm.opt.mlir
// CONTRACT-DAG: "kind":"split_mix_half_grid"
// CONTRACT-DAG: "distribution":"resident_adjacent"
// FINAL-DAG: program_loop = 1 : i32
// FINAL-DAG: call @load_gm_to_cbuf
// FINAL-DAG: call @l12ub_
// Real row519 original B2/T8192/H8/K128/V128 BF16 with BK8192/BV2.
// Only first-phase input acquisition changes; both original stateful loops,
// inter-phase local fence, and completion writes remain in AIV source order.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @fused_recurrent_bwd_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg8: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg9: f32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c2 = arith.constant 2 : index
    %c128 = arith.constant 128 : index
    %c8192 = arith.constant 8192 : index
    %c-1024_i64 = arith.constant -1024 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0.000000e+00 : bf16
    %c0_i32 = arith.constant 0 : i32
    %c1024_i64 = arith.constant 1024 : i64
    %c8_i64 = arith.constant 8 : i64
    %c8192_i64 = arith.constant 8192 : i64
    %c2_i64 = arith.constant 2 : i64
    %c128_i64 = arith.constant 128 : i64
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<8192x2xf32>
    %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<8192x2xf32>) -> tensor<8192x2xf32>
    %2 = arith.extsi %arg15 : i32 to i64
    %3 = arith.extsi %arg16 : i32 to i64
    %4 = arith.extsi %arg17 : i32 to i64
    %5 = arith.divsi %4, %c8_i64 : i64
    %6 = arith.remsi %4, %c8_i64 : i64
    %7 = arith.extsi %arg11 : i32 to i64
    %8 = arith.muli %arg10, %arg11 : i32
    %9 = arith.muli %5, %7 : i64
    %10 = arith.muli %3, %c8192_i64 : i64
    %11 = arith.muli %2, %c2_i64 : i64
    %12 = arith.muli %9, %c1024_i64 : i64
    %13 = arith.muli %6, %c128_i64 : i64
    %14 = arith.addi %12, %13 : i64
    %15 = arith.extsi %8 : i32 to i64
    %16 = arith.muli %2, %15 : i64
    %17 = arith.addi %16, %9 : i64
    %18 = arith.muli %17, %c1024_i64 : i64
    %19 = arith.addi %18, %13 : i64
    %20 = tensor.empty() : tensor<8192xf32>
    %21 = linalg.fill ins(%arg9 : f32) outs(%20 : tensor<8192xf32>) -> tensor<8192xf32>
    %22:5 = scf.for %arg18 = %c0_i32 to %arg11 step %c1_i32 iter_args(%arg19 = %10, %arg20 = %11, %arg21 = %11, %arg22 = %10, %arg23 = %1) -> (i64, i64, i64, i64, tensor<8192x2xf32>)  : i32 {
      %37 = arith.index_cast %14 : i64 to index
      %38 = arith.index_cast %arg19 : i64 to index
      %39 = arith.addi %37, %38 : index
      %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%39], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      %40 = arith.index_cast %arg20 : i64 to index
      %41 = arith.addi %37, %40 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg4 to offset: [%41], sizes: [2], strides: [1] : memref<?xbf16> to memref<2xbf16, strided<[1], offset: ?>>
      %42 = arith.index_cast %arg21 : i64 to index
      %43 = arith.addi %37, %42 : index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%43], sizes: [2], strides: [1] : memref<?xf32> to memref<2xf32, strided<[1], offset: ?>>
      %44 = arith.index_cast %19 : i64 to index
      %45 = arith.index_cast %arg22 : i64 to index
      %46 = arith.addi %44, %45 : index
      %reinterpret_cast_3 = memref.reinterpret_cast %arg6 to offset: [%46], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<8192xbf16>
      %47 = arith.index_cast %10 : i64 to index
      %48 = arith.addi %47, %c8192 : index
      %49 = arith.maxsi %47, %c128 : index
      %50 = arith.minsi %48, %49 : index
      %51 = arith.subi %50, %47 : index
      %52 = arith.cmpi slt, %51, %c8192 : index
      scf.if %52 {
        linalg.fill ins(%cst_0 : bf16) outs(%alloc : memref<8192xbf16>)
      } {hivm.unlikely_condition}
      %subview = memref.subview %reinterpret_cast[0] [%51] [1] : memref<8192xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
      %subview_4 = memref.subview %alloc[0] [%51] [1] : memref<8192xbf16> to memref<?xbf16, strided<[1]>>
      memref.copy %subview, %subview_4 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
      %53 = bufferization.to_tensor %alloc restrict writable : memref<8192xbf16>
      %54 = arith.extf %53 : tensor<8192xbf16> to tensor<8192xf32>
      %alloc_5 = memref.alloc() : memref<2xbf16>
      %55 = arith.index_cast %11 : i64 to index
      %56 = arith.addi %55, %c2 : index
      %57 = arith.maxsi %55, %c128 : index
      %58 = arith.minsi %56, %57 : index
      %59 = arith.subi %58, %55 : index
      %60 = arith.cmpi slt, %59, %c2 : index
      scf.if %60 {
        linalg.fill ins(%cst_0 : bf16) outs(%alloc_5 : memref<2xbf16>)
      } {hivm.unlikely_condition}
      %subview_6 = memref.subview %reinterpret_cast_1[0] [%59] [1] : memref<2xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
      %subview_7 = memref.subview %alloc_5[0] [%59] [1] : memref<2xbf16> to memref<?xbf16, strided<[1]>>
      memref.copy %subview_6, %subview_7 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
      %61 = bufferization.to_tensor %alloc_5 restrict writable : memref<2xbf16>
      %62 = arith.extf %61 : tensor<2xbf16> to tensor<2xf32>
      %alloc_8 = memref.alloc() : memref<2xf32>
      scf.if %60 {
        linalg.fill ins(%cst : f32) outs(%alloc_8 : memref<2xf32>)
      } {hivm.unlikely_condition}
      %subview_9 = memref.subview %reinterpret_cast_2[0] [%59] [1] : memref<2xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_10 = memref.subview %alloc_8[0] [%59] [1] : memref<2xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview_9, %subview_10 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %63 = bufferization.to_tensor %alloc_8 restrict writable : memref<2xf32>
      %broadcasted = linalg.broadcast ins(%54 : tensor<8192xf32>) outs(%0 : tensor<8192x2xf32>) dimensions = [1] 
      %broadcasted_11 = linalg.broadcast ins(%62 : tensor<2xf32>) outs(%0 : tensor<8192x2xf32>) dimensions = [0] 
      %64 = arith.mulf %broadcasted, %broadcasted_11 : tensor<8192x2xf32>
      %65 = arith.addf %arg23, %64 : tensor<8192x2xf32>
      %broadcasted_12 = linalg.broadcast ins(%63 : tensor<2xf32>) outs(%0 : tensor<8192x2xf32>) dimensions = [0] 
      %66 = arith.mulf %65, %broadcasted_12 : tensor<8192x2xf32>
      %67 = linalg.fill ins(%cst : f32) outs(%20 : tensor<8192xf32>) -> tensor<8192xf32>
      %reduced = linalg.reduce ins(%66 : tensor<8192x2xf32>) outs(%67 : tensor<8192xf32>) dimensions = [1] 
        (%in: f32, %init: f32) {
          %73 = arith.addf %in, %init : f32
          linalg.yield %73 : f32
        }
      %68 = arith.mulf %reduced, %21 : tensor<8192xf32>
      %extracted_slice = tensor.extract_slice %68[0] [%51] [1] : tensor<8192xf32> to tensor<?xf32>
      %subview_13 = memref.subview %reinterpret_cast_3[0] [%51] [1] : memref<8192xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %extracted_slice in writable %subview_13 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
      %69 = arith.addi %arg19, %c1024_i64 : i64
      %70 = arith.addi %arg20, %c1024_i64 : i64
      %71 = arith.addi %arg21, %c1024_i64 : i64
      %72 = arith.addi %arg22, %c1024_i64 : i64
      scf.yield %69, %70, %71, %72, %65 : i64, i64, i64, i64, tensor<8192x2xf32>
    }
    gpu.barrier
    %23 = arith.subi %arg11, %c1_i32 : i32
    %24 = arith.extsi %23 : i32 to i64
    %25 = arith.addi %9, %24 : i64
    %26 = arith.muli %25, %c1024_i64 : i64
    %27 = arith.addi %26, %13 : i64
    %28 = arith.addi %17, %24 : i64
    %29 = arith.muli %28, %c1024_i64 : i64
    %30 = arith.addi %29, %13 : i64
    %31 = arith.muli %3, %15 : i64
    %32 = arith.addi %31, %9 : i64
    %33 = arith.addi %32, %24 : i64
    %34 = arith.muli %33, %c1024_i64 : i64
    %35 = arith.addi %34, %13 : i64
    %36:8 = scf.for %arg18 = %c0_i32 to %arg11 step %c1_i32 iter_args(%arg19 = %10, %arg20 = %11, %arg21 = %11, %arg22 = %10, %arg23 = %10, %arg24 = %10, %arg25 = %11, %arg26 = %1) -> (i64, i64, i64, i64, i64, i64, i64, tensor<8192x2xf32>)  : i32 {
      %37 = arith.index_cast %27 : i64 to index
      %38 = arith.index_cast %arg19 : i64 to index
      %39 = arith.addi %37, %38 : index
      %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%39], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      %40 = arith.index_cast %arg20 : i64 to index
      %41 = arith.addi %37, %40 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg4 to offset: [%41], sizes: [2], strides: [1] : memref<?xbf16> to memref<2xbf16, strided<[1], offset: ?>>
      %42 = arith.index_cast %arg21 : i64 to index
      %43 = arith.addi %37, %42 : index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%43], sizes: [2], strides: [1] : memref<?xf32> to memref<2xf32, strided<[1], offset: ?>>
      %44 = arith.index_cast %arg23 : i64 to index
      %45 = arith.addi %37, %44 : index
      %reinterpret_cast_3 = memref.reinterpret_cast %arg2 to offset: [%45], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      %46 = arith.index_cast %30 : i64 to index
      %47 = arith.index_cast %arg24 : i64 to index
      %48 = arith.addi %46, %47 : index
      %reinterpret_cast_4 = memref.reinterpret_cast %arg7 to offset: [%48], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
      %49 = arith.index_cast %35 : i64 to index
      %50 = arith.index_cast %arg25 : i64 to index
      %51 = arith.addi %49, %50 : index
      %reinterpret_cast_5 = memref.reinterpret_cast %arg8 to offset: [%51], sizes: [2], strides: [1] : memref<?xf32> to memref<2xf32, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<8192xbf16>
      %52 = arith.index_cast %10 : i64 to index
      %53 = arith.addi %52, %c8192 : index
      %54 = arith.maxsi %52, %c128 : index
      %55 = arith.minsi %53, %54 : index
      %56 = arith.subi %55, %52 : index
      %57 = arith.cmpi slt, %56, %c8192 : index
      scf.if %57 {
        linalg.fill ins(%cst_0 : bf16) outs(%alloc : memref<8192xbf16>)
      } {hivm.unlikely_condition}
      %subview = memref.subview %reinterpret_cast_3[0] [%56] [1] : memref<8192xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
      %subview_6 = memref.subview %alloc[0] [%56] [1] : memref<8192xbf16> to memref<?xbf16, strided<[1]>>
      memref.copy %subview, %subview_6 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
      %58 = bufferization.to_tensor %alloc restrict writable : memref<8192xbf16>
      %59 = arith.extf %58 : tensor<8192xbf16> to tensor<8192xf32>
      %alloc_7 = memref.alloc() : memref<8192xbf16>
      scf.if %57 {
        linalg.fill ins(%cst_0 : bf16) outs(%alloc_7 : memref<8192xbf16>)
      } {hivm.unlikely_condition}
      %subview_8 = memref.subview %reinterpret_cast[0] [%56] [1] : memref<8192xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
      %subview_9 = memref.subview %alloc_7[0] [%56] [1] : memref<8192xbf16> to memref<?xbf16, strided<[1]>>
      memref.copy %subview_8, %subview_9 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
      %60 = bufferization.to_tensor %alloc_7 restrict writable : memref<8192xbf16>
      %61 = arith.extf %60 : tensor<8192xbf16> to tensor<8192xf32>
      %alloc_10 = memref.alloc() : memref<2xbf16>
      %62 = arith.index_cast %11 : i64 to index
      %63 = arith.addi %62, %c2 : index
      %64 = arith.maxsi %62, %c128 : index
      %65 = arith.minsi %63, %64 : index
      %66 = arith.subi %65, %62 : index
      %67 = arith.cmpi slt, %66, %c2 : index
      scf.if %67 {
        linalg.fill ins(%cst_0 : bf16) outs(%alloc_10 : memref<2xbf16>)
      } {hivm.unlikely_condition}
      %subview_11 = memref.subview %reinterpret_cast_1[0] [%66] [1] : memref<2xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
      %subview_12 = memref.subview %alloc_10[0] [%66] [1] : memref<2xbf16> to memref<?xbf16, strided<[1]>>
      memref.copy %subview_11, %subview_12 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
      %68 = bufferization.to_tensor %alloc_10 restrict writable : memref<2xbf16>
      %69 = arith.extf %68 : tensor<2xbf16> to tensor<2xf32>
      %alloc_13 = memref.alloc() : memref<2xf32>
      scf.if %67 {
        linalg.fill ins(%cst : f32) outs(%alloc_13 : memref<2xf32>)
      } {hivm.unlikely_condition}
      %subview_14 = memref.subview %reinterpret_cast_2[0] [%66] [1] : memref<2xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_15 = memref.subview %alloc_13[0] [%66] [1] : memref<2xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview_14, %subview_15 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %70 = bufferization.to_tensor %alloc_13 restrict writable : memref<2xf32>
      %71 = arith.mulf %59, %21 : tensor<8192xf32>
      %broadcasted = linalg.broadcast ins(%71 : tensor<8192xf32>) outs(%0 : tensor<8192x2xf32>) dimensions = [1] 
      %broadcasted_16 = linalg.broadcast ins(%70 : tensor<2xf32>) outs(%0 : tensor<8192x2xf32>) dimensions = [0] 
      %72 = arith.mulf %broadcasted, %broadcasted_16 : tensor<8192x2xf32>
      %73 = arith.addf %arg26, %72 : tensor<8192x2xf32>
      %broadcasted_17 = linalg.broadcast ins(%69 : tensor<2xf32>) outs(%0 : tensor<8192x2xf32>) dimensions = [0] 
      %74 = arith.mulf %73, %broadcasted_17 : tensor<8192x2xf32>
      %75 = linalg.fill ins(%cst : f32) outs(%20 : tensor<8192xf32>) -> tensor<8192xf32>
      %reduced = linalg.reduce ins(%74 : tensor<8192x2xf32>) outs(%75 : tensor<8192xf32>) dimensions = [1] 
        (%in: f32, %init: f32) {
          %86 = arith.addf %in, %init : f32
          linalg.yield %86 : f32
        }
      %broadcasted_18 = linalg.broadcast ins(%61 : tensor<8192xf32>) outs(%0 : tensor<8192x2xf32>) dimensions = [1] 
      %76 = arith.mulf %73, %broadcasted_18 : tensor<8192x2xf32>
      %77 = tensor.empty() : tensor<2xf32>
      %78 = linalg.fill ins(%cst : f32) outs(%77 : tensor<2xf32>) -> tensor<2xf32>
      %reduced_19 = linalg.reduce ins(%76 : tensor<8192x2xf32>) outs(%78 : tensor<2xf32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %86 = arith.addf %in, %init : f32
          linalg.yield %86 : f32
        }
      %extracted_slice = tensor.extract_slice %reduced[0] [%56] [1] : tensor<8192xf32> to tensor<?xf32>
      %subview_20 = memref.subview %reinterpret_cast_4[0] [%56] [1] : memref<8192xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %extracted_slice in writable %subview_20 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
      %extracted_slice_21 = tensor.extract_slice %reduced_19[0] [%66] [1] : tensor<2xf32> to tensor<?xf32>
      %subview_22 = memref.subview %reinterpret_cast_5[0] [%66] [1] : memref<2xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %extracted_slice_21 in writable %subview_22 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
      %79 = arith.addi %arg23, %c-1024_i64 : i64
      %80 = arith.addi %arg19, %c-1024_i64 : i64
      %81 = arith.addi %arg20, %c-1024_i64 : i64
      %82 = arith.addi %arg21, %c-1024_i64 : i64
      %83 = arith.addi %arg22, %c-1024_i64 : i64
      %84 = arith.addi %arg24, %c-1024_i64 : i64
      %85 = arith.addi %arg25, %c-1024_i64 : i64
      scf.yield %80, %81, %82, %83, %79, %84, %85, %73 : i64, i64, i64, i64, i64, i64, i64, tensor<8192x2xf32>
    }
    return
  }
}

