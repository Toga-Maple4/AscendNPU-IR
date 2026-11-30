module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @apply_all_penalties_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 2 : i32}, %arg3: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : bf16
    %c16384 = arith.constant 16384 : index
    %c0 = arith.constant 0 : index
    %c16384_i32 = arith.constant 16384 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %c0_i8 = arith.constant 0 : i8
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16384xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<16384xf32>) -> tensor<16384xf32>
    %2 = tensor.empty() : tensor<16384xi8>
    %3 = linalg.fill ins(%c0_i8 : i8) outs(%2 : tensor<16384xi8>) -> tensor<16384xi8>
    %4 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<16384xf32>) -> tensor<16384xf32>
    %5 = arith.addi %arg9, %arg15 : i32
    %6 = arith.subi %5, %c1_i32 : i32
    %7 = arith.divsi %6, %arg15 : i32
    %8 = arith.muli %arg18, %7 : i32
    %9 = arith.addi %8, %7 : i32
    %10 = arith.minsi %9, %arg9 : i32
    scf.for %arg21 = %8 to %10 step %c1_i32  : i32 {
      %11 = arith.index_cast %arg21 : i32 to index
      %reinterpret_cast = memref.reinterpret_cast %arg6 to offset: [%11], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
      %12 = memref.load %reinterpret_cast[%c0] : memref<1xf32, strided<[1], offset: ?>>
      %reinterpret_cast_2 = memref.reinterpret_cast %arg7 to offset: [%11], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
      %13 = memref.load %reinterpret_cast_2[%c0] : memref<1xf32, strided<[1], offset: ?>>
      %reinterpret_cast_3 = memref.reinterpret_cast %arg8 to offset: [%11], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
      %14 = memref.load %reinterpret_cast_3[%c0] : memref<1xf32, strided<[1], offset: ?>>
      %15 = arith.muli %arg21, %arg11 : i32
      %16 = arith.muli %arg21, %arg12 : i32
      %17 = arith.muli %arg21, %arg13 : i32
      %18 = arith.muli %arg21, %arg14 : i32
      %19 = linalg.fill ins(%12 : f32) outs(%0 : tensor<16384xf32>) -> tensor<16384xf32>
      %20 = linalg.fill ins(%13 : f32) outs(%0 : tensor<16384xf32>) -> tensor<16384xf32>
      %21 = linalg.fill ins(%14 : f32) outs(%0 : tensor<16384xf32>) -> tensor<16384xf32>
      scf.for %arg22 = %c0_i32 to %arg10 step %c16384_i32  : i32 {
        %22 = arith.index_cast %15 : i32 to index
        %23 = arith.index_cast %arg22 : i32 to index
        %24 = arith.addi %22, %23 : index
        %reinterpret_cast_4 = memref.reinterpret_cast %arg2 to offset: [%24], sizes: [16384], strides: [1] : memref<?xbf16> to memref<16384xbf16, strided<[1], offset: ?>>
        %alloc = memref.alloc() : memref<16384xbf16>
        %25 = arith.addi %23, %c16384 : index
        %26 = arith.index_cast %arg10 : i32 to index
        %27 = arith.maxsi %23, %26 : index
        %28 = arith.minsi %25, %27 : index
        %29 = arith.subi %28, %23 : index
        %30 = arith.cmpi slt, %29, %c16384 : index
        scf.if %30 {
          linalg.fill ins(%cst : bf16) outs(%alloc : memref<16384xbf16>)
        } {hivm.unlikely_condition}
        %subview = memref.subview %reinterpret_cast_4[0] [%29] [1] : memref<16384xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
        %subview_5 = memref.subview %alloc[0] [%29] [1] : memref<16384xbf16> to memref<?xbf16, strided<[1]>>
        memref.copy %subview, %subview_5 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
        %31 = bufferization.to_tensor %alloc restrict writable : memref<16384xbf16>
        %32 = arith.index_cast %16 : i32 to index
        %33 = arith.addi %32, %23 : index
        %reinterpret_cast_6 = memref.reinterpret_cast %arg3 to offset: [%33], sizes: [16384], strides: [1] : memref<?xi8> to memref<16384xi8, strided<[1], offset: ?>>
        %alloc_7 = memref.alloc() : memref<16384xi8>
        scf.if %30 {
          linalg.fill ins(%c0_i8 : i8) outs(%alloc_7 : memref<16384xi8>)
        } {hivm.unlikely_condition}
        %subview_8 = memref.subview %reinterpret_cast_6[0] [%29] [1] : memref<16384xi8, strided<[1], offset: ?>> to memref<?xi8, strided<[1], offset: ?>>
        %subview_9 = memref.subview %alloc_7[0] [%29] [1] : memref<16384xi8> to memref<?xi8, strided<[1]>>
        memref.copy %subview_8, %subview_9 {was_bool_to_int8 = true} : memref<?xi8, strided<[1], offset: ?>> to memref<?xi8, strided<[1]>>
        %34 = bufferization.to_tensor %alloc_7 restrict writable {was_bool_to_int8 = true} : memref<16384xi8>
        %35 = arith.index_cast %17 : i32 to index
        %36 = arith.addi %35, %23 : index
        %reinterpret_cast_10 = memref.reinterpret_cast %arg4 to offset: [%36], sizes: [16384], strides: [1] : memref<?xi8> to memref<16384xi8, strided<[1], offset: ?>>
        %alloc_11 = memref.alloc() : memref<16384xi8>
        scf.if %30 {
          linalg.fill ins(%c0_i8 : i8) outs(%alloc_11 : memref<16384xi8>)
        } {hivm.unlikely_condition}
        %subview_12 = memref.subview %reinterpret_cast_10[0] [%29] [1] : memref<16384xi8, strided<[1], offset: ?>> to memref<?xi8, strided<[1], offset: ?>>
        %subview_13 = memref.subview %alloc_11[0] [%29] [1] : memref<16384xi8> to memref<?xi8, strided<[1]>>
        memref.copy %subview_12, %subview_13 {was_bool_to_int8 = true} : memref<?xi8, strided<[1], offset: ?>> to memref<?xi8, strided<[1]>>
        %37 = bufferization.to_tensor %alloc_11 restrict writable {was_bool_to_int8 = true} : memref<16384xi8>
        %38 = arith.index_cast %18 : i32 to index
        %39 = arith.addi %38, %23 : index
        %reinterpret_cast_14 = memref.reinterpret_cast %arg5 to offset: [%39], sizes: [16384], strides: [1] : memref<?xi32> to memref<16384xi32, strided<[1], offset: ?>>
        %alloc_15 = memref.alloc() : memref<16384xi32>
        scf.if %30 {
          linalg.fill ins(%c0_i32 : i32) outs(%alloc_15 : memref<16384xi32>)
        } {hivm.unlikely_condition}
        %subview_16 = memref.subview %reinterpret_cast_14[0] [%29] [1] : memref<16384xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
        %subview_17 = memref.subview %alloc_15[0] [%29] [1] : memref<16384xi32> to memref<?xi32, strided<[1]>>
        memref.copy %subview_16, %subview_17 : memref<?xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1]>>
        %40 = bufferization.to_tensor %alloc_15 restrict writable : memref<16384xi32>
        %41 = arith.sitofp %40 : tensor<16384xi32> to tensor<16384xf32>
        %42 = arith.ori %34, %37 : tensor<16384xi8>
        %43 = arith.cmpi ne, %42, %3 : tensor<16384xi8>
        %44 = arith.select %43, %19, %4 : tensor<16384xi1>, tensor<16384xf32>
        %45 = arith.extf %31 : tensor<16384xbf16> to tensor<16384xf32>
        %46 = arith.cmpf ogt, %45, %1 : tensor<16384xf32>
        %47 = arith.divf %4, %44 : tensor<16384xf32>
        %48 = arith.select %46, %47, %44 : tensor<16384xi1>, tensor<16384xf32>
        %49 = arith.mulf %45, %48 : tensor<16384xf32>
        %50 = arith.mulf %20, %41 : tensor<16384xf32>
        %51 = arith.subf %49, %50 : tensor<16384xf32>
        %52 = arith.sitofp %37 : tensor<16384xi8> to tensor<16384xf32>
        %53 = arith.mulf %21, %52 : tensor<16384xf32>
        %54 = arith.subf %51, %53 : tensor<16384xf32>
        %55 = arith.truncf %54 : tensor<16384xf32> to tensor<16384xbf16>
        %extracted_slice = tensor.extract_slice %55[0] [%29] [1] : tensor<16384xbf16> to tensor<?xbf16>
        bufferization.materialize_in_destination %extracted_slice in writable %subview : (tensor<?xbf16>, memref<?xbf16, strided<[1], offset: ?>>) -> ()
      }
    }
    return
  }
}

