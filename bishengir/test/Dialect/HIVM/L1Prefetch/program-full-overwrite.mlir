// A complete copy initializes every element; identity views and padding are not
// required. Independent reductions and multiple completion stores remain intact.
// RUN: bishengir-opt %s --l1-prefetch-analyze --l1-prefetch-normalize | FileCheck %s
// RUN: python3 %S/Inputs/check_full_overwrite.py %s bishengir-opt
// CHECK: program_split.launch = {
// CHECK-SAME: program_tile = 1 : i32
// CHECK: hivm.hir.load
// CHECK: linalg.reduce
// CHECK: bufferization.materialize_in_destination
// CHECK: bufferization.materialize_in_destination
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --enable-vf-fusion=true --enable-auto-bind-sub-block=true --limit-auto-multi-buffer-of-local-buffer=no-limit --enable-vf-merge-level=1 -o %t
// RUN: FileCheck %s --check-prefix=CONTRACT < %t.program_split.json
// CONTRACT: "kind":"split_mix_half_grid"
// CONTRACT-SAME: "kind":"program_tiles"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @independent_full_rows(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg5: f32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, ascend.memory.pointer_args_noalias, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %c4096 = arith.constant 4096 : index
    %c8_i32 = arith.constant 8 : i32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %0 = tensor.empty() : tensor<8xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<8xf32>) -> tensor<8xf32>
    %2 = arith.muli %arg9, %c8_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %3, %c4096 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%4], sizes: [8, 4096], strides: [4096, 1] : memref<?xbf16> to memref<8x4096xbf16, strided<[4096, 1], offset: ?>>
    %alloc = memref.alloc() : memref<8x4096xbf16>
    memref.copy %reinterpret_cast, %alloc : memref<8x4096xbf16, strided<[4096, 1], offset: ?>> to memref<8x4096xbf16>
    %5 = bufferization.to_tensor %alloc restrict writable : memref<8x4096xbf16>
    %6 = arith.extf %5 : tensor<8x4096xbf16> to tensor<8x4096xf32>
    %7 = arith.mulf %6, %6 : tensor<8x4096xf32>
    %8 = linalg.fill ins(%cst : f32) outs(%0 : tensor<8xf32>) -> tensor<8xf32>
    %reduced = linalg.reduce ins(%7 : tensor<8x4096xf32>) outs(%8 : tensor<8xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %16 = arith.addf %in, %init : f32
        linalg.yield %16 : f32
      }
    %9 = linalg.fill ins(%arg5 : f32) outs(%0 : tensor<8xf32>) -> tensor<8xf32>
    %10 = arith.addf %reduced, %9 : tensor<8xf32>
    %11 = math.sqrt %10 : tensor<8xf32>
    %12 = arith.divf %1, %11 : tensor<8xf32>
    %13 = tensor.empty() : tensor<8x4096xf32>
    %broadcasted = linalg.broadcast ins(%12 : tensor<8xf32>) outs(%13 : tensor<8x4096xf32>) dimensions = [1]
    %14 = arith.mulf %6, %broadcasted : tensor<8x4096xf32>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%4], sizes: [8, 4096], strides: [4096, 1] : memref<?xbf16> to memref<8x4096xbf16, strided<[4096, 1], offset: ?>>
    %15 = arith.truncf %14 : tensor<8x4096xf32> to tensor<8x4096xbf16>
    bufferization.materialize_in_destination %15 in writable %reinterpret_cast_1 : (tensor<8x4096xbf16>, memref<8x4096xbf16, strided<[4096, 1], offset: ?>>) -> ()
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [%3], sizes: [8], strides: [1] : memref<?xf32> to memref<8xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %12 in writable %reinterpret_cast_2 : (tensor<8xf32>, memref<8xf32, strided<[1], offset: ?>>) -> ()
    return
  }
}
