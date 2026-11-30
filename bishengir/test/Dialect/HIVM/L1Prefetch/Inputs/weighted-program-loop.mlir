module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @_weighted_layer_norm_bwd_dx(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xbf16>, %arg9: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg10: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: f32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: i32, %arg21: i32, %arg22: i32, %arg23: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : bf16
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %c8192 = arith.constant 8192 : index
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<8192xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<8192xf32>) -> tensor<8192xf32>
    %2 = arith.divsi %arg17, %arg18 : i32
    %3 = arith.remsi %arg17, %arg18 : i32
    %4 = arith.cmpi slt, %arg21, %3 : i32
    %5 = scf.if %4 -> (i32) {
      %22 = arith.addi %2, %c1_i32 : i32
      scf.yield %22 : i32
    } else {
      scf.yield %2 : i32
    }
    %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [0], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1]>>
    %alloc = memref.alloc() : memref<8192xbf16>
    %6 = arith.index_cast %arg15 : i32 to index
    %7 = arith.maxsi %6, %c0 : index
    %8 = arith.minsi %7, %c8192 : index
    %9 = arith.cmpi slt, %8, %c8192 : index
    scf.if %9 {
      linalg.fill ins(%cst : bf16) outs(%alloc : memref<8192xbf16>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast[0] [%8] [1] : memref<8192xbf16, strided<[1]>> to memref<?xbf16, strided<[1]>>
    %subview_2 = memref.subview %alloc[0] [%8] [1] : memref<8192xbf16> to memref<?xbf16, strided<[1]>>
    memref.copy %subview, %subview_2 : memref<?xbf16, strided<[1]>> to memref<?xbf16, strided<[1]>>
    %10 = bufferization.to_tensor %alloc restrict writable : memref<8192xbf16>
    %11 = arith.extf %10 : tensor<8192xbf16> to tensor<8192xf32>
    %12 = arith.sitofp %arg15 : i32 to f32
    %13 = arith.divf %cst_0, %12 : f32
    %14 = arith.extsi %arg21 : i32 to i64
    %15 = arith.extsi %arg15 : i32 to i64
    %16 = arith.muli %14, %15 : i64
    %17 = arith.index_cast %16 : i64 to index
    %reinterpret_cast_3 = memref.reinterpret_cast %arg4 to offset: [%17], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
    %reinterpret_cast_4 = memref.reinterpret_cast %arg5 to offset: [%17], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
    %18 = arith.extsi %arg13 : i32 to i64
    %19 = arith.extsi %arg12 : i32 to i64
    %20 = arith.extsi %arg11 : i32 to i64
    %21:3 = scf.for %arg24 = %c0_i32 to %5 step %c1_i32 iter_args(%arg25 = %arg21, %arg26 = %1, %arg27 = %1) -> (i32, tensor<8192xf32>, tensor<8192xf32>)  : i32 {
      %22 = arith.extsi %arg25 : i32 to i64
      %23 = arith.muli %22, %18 : i64
      %24 = arith.muli %22, %19 : i64
      %25 = arith.muli %22, %20 : i64
      %26 = arith.index_cast %23 : i64 to index
      %reinterpret_cast_8 = memref.reinterpret_cast %arg6 to offset: [%26], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      %alloc_9 = memref.alloc() : memref<8192xbf16>
      scf.if %9 {
        linalg.fill ins(%cst : bf16) outs(%alloc_9 : memref<8192xbf16>)
      } {hivm.unlikely_condition}
      %subview_10 = memref.subview %reinterpret_cast_8[0] [%8] [1] : memref<8192xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
      %subview_11 = memref.subview %alloc_9[0] [%8] [1] : memref<8192xbf16> to memref<?xbf16, strided<[1]>>
      memref.copy %subview_10, %subview_11 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
      %27 = bufferization.to_tensor %alloc_9 restrict writable : memref<8192xbf16>
      %28 = arith.extf %27 : tensor<8192xbf16> to tensor<8192xf32>
      %29 = arith.index_cast %24 : i64 to index
      %reinterpret_cast_12 = memref.reinterpret_cast %arg3 to offset: [%29], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      %alloc_13 = memref.alloc() : memref<8192xbf16>
      scf.if %9 {
        linalg.fill ins(%cst : bf16) outs(%alloc_13 : memref<8192xbf16>)
      } {hivm.unlikely_condition}
      %subview_14 = memref.subview %reinterpret_cast_12[0] [%8] [1] : memref<8192xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
      %subview_15 = memref.subview %alloc_13[0] [%8] [1] : memref<8192xbf16> to memref<?xbf16, strided<[1]>>
      memref.copy %subview_14, %subview_15 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
      %30 = bufferization.to_tensor %alloc_13 restrict writable : memref<8192xbf16>
      %31 = arith.extf %30 : tensor<8192xbf16> to tensor<8192xf32>
      %32 = arith.index_cast %arg25 : i32 to index
      %reinterpret_cast_16 = memref.reinterpret_cast %arg9 to offset: [%32], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
      %33 = memref.load %reinterpret_cast_16[%c0] : memref<1xf32, strided<[1], offset: ?>>
      %reinterpret_cast_17 = memref.reinterpret_cast %arg10 to offset: [%32], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
      %34 = memref.load %reinterpret_cast_17[%c0] : memref<1xf32, strided<[1], offset: ?>>
      %35 = linalg.fill ins(%33 : f32) outs(%0 : tensor<8192xf32>) -> tensor<8192xf32>
      %36 = arith.subf %28, %35 : tensor<8192xf32>
      %37 = linalg.fill ins(%34 : f32) outs(%0 : tensor<8192xf32>) -> tensor<8192xf32>
      %38 = arith.mulf %36, %37 : tensor<8192xf32>
      %39 = arith.mulf %11, %31 : tensor<8192xf32>
      %extracted_slice_18 = tensor.extract_slice %38[0] [%8] [1] : tensor<8192xf32> to tensor<?xf32>
      %inserted_slice = tensor.insert_slice %extracted_slice_18 into %1[0] [%8] [1] : tensor<?xf32> into tensor<8192xf32>
      %extracted_slice_19 = tensor.extract_slice %39[0] [%8] [1] : tensor<8192xf32> to tensor<?xf32>
      %inserted_slice_20 = tensor.insert_slice %extracted_slice_19 into %1[0] [%8] [1] : tensor<?xf32> into tensor<8192xf32>
      %40 = arith.mulf %inserted_slice, %inserted_slice_20 : tensor<8192xf32>
      %41 = bufferization.alloc_tensor() : tensor<f32>
      %42 = linalg.fill ins(%cst_1 : f32) outs(%41 : tensor<f32>) -> tensor<f32>
      %reduced = linalg.reduce ins(%40 : tensor<8192xf32>) outs(%42 : tensor<f32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %60 = arith.addf %in, %init : f32
          linalg.yield %60 : f32
        }
      %extracted = tensor.extract %reduced[] : tensor<f32>
      %43 = tensor.empty() : tensor<1xf32>
      %inserted = tensor.insert %extracted into %43[%c0] : tensor<1xf32>
      %inserted_21 = tensor.insert %13 into %43[%c0] : tensor<1xf32>
      %44 = arith.mulf %inserted, %inserted_21 : tensor<1xf32>
      %extracted_22 = tensor.extract %44[%c0] : tensor<1xf32>
      %45 = bufferization.alloc_tensor() : tensor<f32>
      %46 = linalg.fill ins(%cst_1 : f32) outs(%45 : tensor<f32>) -> tensor<f32>
      %reduced_23 = linalg.reduce ins(%inserted_slice_20 : tensor<8192xf32>) outs(%46 : tensor<f32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %60 = arith.addf %in, %init : f32
          linalg.yield %60 : f32
        }
      %extracted_24 = tensor.extract %reduced_23[] : tensor<f32>
      %inserted_25 = tensor.insert %extracted_24 into %43[%c0] : tensor<1xf32>
      %47 = arith.mulf %inserted_25, %inserted_21 : tensor<1xf32>
      %extracted_26 = tensor.extract %47[%c0] : tensor<1xf32>
      %48 = linalg.fill ins(%extracted_22 : f32) outs(%0 : tensor<8192xf32>) -> tensor<8192xf32>
      %49 = arith.mulf %inserted_slice, %48 : tensor<8192xf32>
      %50 = linalg.fill ins(%extracted_26 : f32) outs(%0 : tensor<8192xf32>) -> tensor<8192xf32>
      %51 = arith.addf %49, %50 : tensor<8192xf32>
      %52 = arith.subf %inserted_slice_20, %51 : tensor<8192xf32>
      %53 = arith.mulf %52, %37 : tensor<8192xf32>
      %54 = arith.index_cast %25 : i64 to index
      %reinterpret_cast_27 = memref.reinterpret_cast %arg2 to offset: [%54], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      %55 = arith.truncf %53 : tensor<8192xf32> to tensor<8192xbf16>
      %extracted_slice_28 = tensor.extract_slice %55[0] [%8] [1] : tensor<8192xbf16> to tensor<?xbf16>
      %subview_29 = memref.subview %reinterpret_cast_27[0] [%8] [1] : memref<8192xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %extracted_slice_28 in writable %subview_29 : (tensor<?xbf16>, memref<?xbf16, strided<[1], offset: ?>>) -> ()
      %56 = arith.mulf %31, %inserted_slice : tensor<8192xf32>
      %57 = arith.addf %arg26, %56 : tensor<8192xf32>
      %58 = arith.addf %arg27, %31 : tensor<8192xf32>
      %59 = arith.addi %arg25, %arg18 : i32
      scf.yield %59, %57, %58 : i32, tensor<8192xf32>, tensor<8192xf32>
    }
    %extracted_slice = tensor.extract_slice %21#1[0] [%8] [1] : tensor<8192xf32> to tensor<?xf32>
    %subview_5 = memref.subview %reinterpret_cast_3[0] [%8] [1] : memref<8192xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_5 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    %extracted_slice_6 = tensor.extract_slice %21#2[0] [%8] [1] : tensor<8192xf32> to tensor<?xf32>
    %subview_7 = memref.subview %reinterpret_cast_4[0] [%8] [1] : memref<8192xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_6 in writable %subview_7 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    return
  }
}

