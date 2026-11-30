// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --enable-vf-fusion=true --enable-auto-bind-sub-block=true --limit-auto-multi-buffer-of-local-buffer=no-limit --enable-vf-merge-level=1 --save-temps=%t.temps -o %t
// RUN: FileCheck %s --check-prefix=CONTRACT < %t.program_split.json
// RUN: FileCheck %s --check-prefix=FINAL < %t.temps/module.hivm.opt.mlir
// CONTRACT: "kind":"split_mix_half_grid"
// FINAL: call @load_gm_to_cbuf_2d_float_program_split
// FINAL: call @l12ub_2d_to_2d_float
// FINAL: call @cumsum_2d_float_dim0_comp(
// Original chunk-cumsum row470, explicit BT256 source-parameter variant.
// Admission requires ordinary MB failure; no forced transformation is used.
// Resolve the frontend intrinsic through ordinary lowering and retain its
// compensated arithmetic requirement before replacing the input-copy graph.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func private @triton_cumsum(tensor<256x64xf32>, i32, i1) -> tensor<256x64xf32>
  func.func @chunk_local_cumsum_vector_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %c64 = arith.constant 64 : index
    %c256 = arith.constant 256 : index
    %c12288 = arith.constant 12288 : index
    %c128_i64 = arith.constant 128 : i64
    %c96_i64 = arith.constant 96 : i64
    %c256_i64 = arith.constant 256 : i64
    %c64_i32 = arith.constant 64 : i32
    %0 = arith.extsi %arg9 : i32 to i64
    %1 = arith.extsi %arg10 : i32 to i64
    %2 = arith.divsi %1, %c96_i64 : i64
    %3 = arith.remsi %1, %c96_i64 : i64
    %4 = arith.extsi %arg4 : i32 to i64
    %5 = arith.muli %2, %4 : i64
    %6 = arith.muli %0, %c256_i64 : i64
    %7 = arith.muli %arg8, %c64_i32 : i32
    %8 = arith.muli %5, %c96_i64 : i64
    %9 = arith.addi %8, %3 : i64
    %10 = arith.muli %9, %c128_i64 : i64
    %11 = arith.index_cast %10 : i64 to index
    %12 = arith.index_cast %6 : i64 to index
    %13 = arith.muli %12, %c12288 : index
    %14 = arith.addi %11, %13 : index
    %15 = arith.index_cast %7 : i32 to index
    %16 = arith.addi %14, %15 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%16], sizes: [256, 64], strides: [12288, 1] : memref<?xf32> to memref<256x64xf32, strided<[12288, 1], offset: ?>>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%16], sizes: [256, 64], strides: [12288, 1] : memref<?xf32> to memref<256x64xf32, strided<[12288, 1], offset: ?>>
    %alloc = memref.alloc() : memref<256x64xf32>
    %17 = arith.addi %12, %c256 : index
    %18 = arith.index_cast %arg4 : i32 to index
    %19 = arith.maxsi %12, %18 : index
    %20 = arith.minsi %17, %19 : index
    %21 = arith.subi %20, %12 : index
    %22 = arith.addi %15, %c64 : index
    %23 = arith.maxsi %15, %c128 : index
    %24 = arith.minsi %22, %23 : index
    %25 = arith.subi %24, %15 : index
    %26 = arith.minsi %21, %c256 : index
    %27 = arith.maxsi %26, %c0 : index
    %28 = arith.minsi %25, %c64 : index
    %29 = arith.maxsi %28, %c0 : index
    %30 = arith.cmpi slt, %27, %c256 : index
    %31 = arith.cmpi slt, %29, %c64 : index
    %32 = arith.ori %30, %31 : i1
    scf.if %32 {
      linalg.fill ins(%cst : f32) outs(%alloc : memref<256x64xf32>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast[0, 0] [%27, %29] [1, 1] : memref<256x64xf32, strided<[12288, 1], offset: ?>> to memref<?x?xf32, strided<[12288, 1], offset: ?>>
    %subview_1 = memref.subview %alloc[0, 0] [%27, %29] [1, 1] : memref<256x64xf32> to memref<?x?xf32, strided<[64, 1]>>
    memref.copy %subview, %subview_1 : memref<?x?xf32, strided<[12288, 1], offset: ?>> to memref<?x?xf32, strided<[64, 1]>>
    %33 = bufferization.to_tensor %alloc restrict writable : memref<256x64xf32>
    %34 = call @triton_cumsum(%33, %c0_i32, %true) : (tensor<256x64xf32>, i32, i1) -> tensor<256x64xf32>
    %extracted_slice = tensor.extract_slice %34[0, 0] [%27, %29] [1, 1] : tensor<256x64xf32> to tensor<?x?xf32>
    %subview_2 = memref.subview %reinterpret_cast_0[0, 0] [%27, %29] [1, 1] : memref<256x64xf32, strided<[12288, 1], offset: ?>> to memref<?x?xf32, strided<[12288, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_2 : (tensor<?x?xf32>, memref<?x?xf32, strided<[12288, 1], offset: ?>>) -> ()
    return
  }
}

