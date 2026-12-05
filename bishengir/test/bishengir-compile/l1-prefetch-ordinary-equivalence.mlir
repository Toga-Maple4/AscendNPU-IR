// Requesting split must not perturb a successfully compiled ordinary kernel.
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=false -o %t.off.o
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true -o %t.on.o > %t.on.log 2>&1
// RUN: FileCheck %s --check-prefix=ORDER < %t.on.log
// RUN: cmp %t.off.o %t.on.o
// RUN: FileCheck %s --check-prefix=RESULT < %t.on.o.program_split.json
// RESULT: "reason":"not_analyzed","inputs":0,"compute_score":null
// RESULT-SAME: "kind":"ordinary","reason":"ordinary_compiled"
// ORDER: trying ordinary MB with reuse and fusion recovery
// ORDER-NOT: analyzing candidate
// ORDER-NOT: [program-split] reject:
// Even a small MB-success input must not import a source-supplied physical plan.
// RUN: sed 's/ascend.memory.pointer_args_noalias,/ascend.memory.pointer_args_noalias, program_split.plan_version = 1 : i32,/' %s > %t.spoofed.mlir
// RUN: not bishengir-compile %t.spoofed.mlir --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true -o %t.spoofed.o 2>&1 | FileCheck %s --check-prefix=SPOOF
// SPOOF: [program-split] reject: preexisting_program_split_plan
// SPOOF-NOT: trying ordinary MB
// SPOOF-NOT: analyzing candidate
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @_gelu_direct_56aiv(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", ascend.memory.pointer_args_noalias, mix_mode = "aiv", parallel_mode = "simd"} {
    %c2048 = arith.constant 2048 : index
    %cst = arith.constant 4.471500e-02 : f32
    %cst_0 = arith.constant -1.59576917 : f32
    %c4_i32 = arith.constant 4 : i32
    %c56_i32 = arith.constant 56 : i32
    %c2048_i32 = arith.constant 512 : i32
    %c16_i32 = arith.constant 16 : i32
    %c0_i32 = arith.constant 0 : i32
    %c148_i32 = arith.constant 148 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %0 = tensor.empty() : tensor<16x512xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<16x512xf32>) -> tensor<16x512xf32>
    %2 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<16x512xf32>) -> tensor<16x512xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%0 : tensor<16x512xf32>) -> tensor<16x512xf32>
    scf.for %arg10 = %c0_i32 to %c148_i32 step %c1_i32  : i32 {
      %4 = arith.divsi %arg10, %c4_i32 : i32
      %5 = arith.remsi %arg10, %c4_i32 : i32
      %6 = arith.muli %4, %c56_i32 : i32
      %7 = arith.addi %arg7, %6 : i32
      %8 = arith.cmpi slt, %7, %c2048_i32 : i32
      %9 = arith.muli %7, %c16_i32 : i32
      %10 = arith.muli %5, %c2048_i32 : i32
      scf.if %8 {
        %11 = arith.index_cast %9 : i32 to index
        %12 = arith.muli %11, %c2048 : index
        %13 = arith.index_cast %10 : i32 to index
        %14 = arith.addi %12, %13 : index
        %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%14], sizes: [16, 512], strides: [2048, 1] : memref<?xf32> to memref<16x512xf32, strided<[2048, 1], offset: ?>>
        %alloc = memref.alloc() : memref<16x512xf32>
        memref.copy %reinterpret_cast, %alloc : memref<16x512xf32, strided<[2048, 1], offset: ?>> to memref<16x512xf32>
        %15 = bufferization.to_tensor %alloc restrict writable : memref<16x512xf32>
        %16 = arith.mulf %15, %15 : tensor<16x512xf32>
        %17 = arith.mulf %16, %15 : tensor<16x512xf32>
        %18 = arith.mulf %17, %3 : tensor<16x512xf32>
        %19 = arith.addf %15, %18 : tensor<16x512xf32>
        %20 = arith.mulf %19, %2 : tensor<16x512xf32>
        %21 = math.exp %20 : tensor<16x512xf32>
        %22 = arith.addf %21, %1 : tensor<16x512xf32>
        %23 = arith.divf %15, %22 : tensor<16x512xf32>
        %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [%14], sizes: [16, 512], strides: [2048, 1] : memref<?xf32> to memref<16x512xf32, strided<[2048, 1], offset: ?>>
        bufferization.materialize_in_destination %23 in writable %reinterpret_cast_2 : (tensor<16x512xf32>, memref<16x512xf32, strided<[2048, 1], offset: ?>>) -> ()
      }
    }
    return
  }
}
