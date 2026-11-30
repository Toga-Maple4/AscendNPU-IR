// RUN: bishengir-opt %s --hfusion-flatten-ops="flatten-mode=tidy register-based=true multi-dynamic-shape=false" --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @load_reduce
// CHECK: hivm.hir.load ins({{.*}} : memref<?x64xf32, strided<[64, 1]>>) outs({{.*}} : memref<?x64xf32, strided<[64, 1]>>)
// CHECK: linalg.reduce
// Ordinary load feeding a reduction. Its source/destination axes are equal.
func.func @load_reduce(%base: memref<?xf32>, %live: index) -> tensor<128xf32> {
  %zero = arith.constant 0.0 : f32
  %src = memref.reinterpret_cast %base to offset: [0], sizes: [128, 64], strides: [64, 1] : memref<?xf32> to memref<128x64xf32, strided<[64, 1]>>
  %dst = memref.alloc() : memref<128x64xf32>
  %s = memref.subview %src[0, 0] [%live, 64] [1, 1] : memref<128x64xf32, strided<[64, 1]>> to memref<?x64xf32, strided<[64, 1]>>
  %d = memref.subview %dst[0, 0] [%live, 64] [1, 1] : memref<128x64xf32> to memref<?x64xf32, strided<[64, 1]>>
  hivm.hir.load ins(%s : memref<?x64xf32, strided<[64, 1]>>) outs(%d : memref<?x64xf32, strided<[64, 1]>>) pad_mode = <PadValue> pad_value = %zero : f32
  %t = bufferization.to_tensor %dst restrict writable : memref<128x64xf32>
  %empty = tensor.empty() : tensor<128xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<128xf32>) -> tensor<128xf32>
  %result = linalg.reduce ins(%t : tensor<128x64xf32>) outs(%init : tensor<128xf32>) dimensions = [1]
    (%a: f32, %b: f32) {
      %sum = arith.addf %a, %b : f32
      linalg.yield %sum : f32
    }
  return %result : tensor<128xf32>
}

// -----
// CHECK-LABEL: func.func @padded_load_reduce
// CHECK: hivm.hir.load ins({{.*}} : memref<?x63xf32, strided<[63, 1]>>) outs({{.*}} : memref<?x64xf32, strided<[64, 1]>>)
// CHECK: linalg.reduce
// Ordinary load feeding a reduction. Its source/destination axes are equal.
func.func @padded_load_reduce(%base: memref<?xf32>, %live: index) -> tensor<128xf32> {
  %zero = arith.constant 0.0 : f32
  %src = memref.reinterpret_cast %base to offset: [0], sizes: [128, 63], strides: [63, 1] : memref<?xf32> to memref<128x63xf32, strided<[63, 1]>>
  %dst = memref.alloc() : memref<128x64xf32>
  %s = memref.subview %src[0, 0] [%live, 63] [1, 1] : memref<128x63xf32, strided<[63, 1]>> to memref<?x63xf32, strided<[63, 1]>>
  %d = memref.subview %dst[0, 0] [%live, 64] [1, 1] : memref<128x64xf32> to memref<?x64xf32, strided<[64, 1]>>
  hivm.hir.load ins(%s : memref<?x63xf32, strided<[63, 1]>>) outs(%d : memref<?x64xf32, strided<[64, 1]>>) pad_mode = <PadValue> pad_value = %zero : f32
  %t = bufferization.to_tensor %dst restrict writable : memref<128x64xf32>
  %empty = tensor.empty() : tensor<128xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<128xf32>) -> tensor<128xf32>
  %result = linalg.reduce ins(%t : tensor<128x64xf32>) outs(%init : tensor<128xf32>) dimensions = [1]
    (%a: f32, %b: f32) {
      %sum = arith.addf %a, %b : f32
      linalg.yield %sum : f32
    }
  return %result : tensor<128xf32>
}

// -----
// CHECK-LABEL: func.func @independent_live_extents
// CHECK: hivm.hir.load ins({{.*}} : memref<?x64xf32, strided<[64, 1]>>) outs({{.*}} : memref<?x64xf32, strided<[64, 1]>>)
// CHECK: linalg.reduce
// Ordinary load feeding a reduction. Its source/destination axes are equal.
func.func @independent_live_extents(%base: memref<?xf32>, %live: index, %other: index) -> tensor<128xf32> {
  %zero = arith.constant 0.0 : f32
  %src = memref.reinterpret_cast %base to offset: [0], sizes: [128, 64], strides: [64, 1] : memref<?xf32> to memref<128x64xf32, strided<[64, 1]>>
  %dst = memref.alloc() : memref<128x64xf32>
  %s = memref.subview %src[0, 0] [%live, 64] [1, 1] : memref<128x64xf32, strided<[64, 1]>> to memref<?x64xf32, strided<[64, 1]>>
  %d = memref.subview %dst[0, 0] [%other, 64] [1, 1] : memref<128x64xf32> to memref<?x64xf32, strided<[64, 1]>>
  hivm.hir.load ins(%s : memref<?x64xf32, strided<[64, 1]>>) outs(%d : memref<?x64xf32, strided<[64, 1]>>) pad_mode = <PadValue> pad_value = %zero : f32
  %t = bufferization.to_tensor %dst restrict writable : memref<128x64xf32>
  %empty = tensor.empty() : tensor<128xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<128xf32>) -> tensor<128xf32>
  %result = linalg.reduce ins(%t : tensor<128x64xf32>) outs(%init : tensor<128xf32>) dimensions = [1]
    (%a: f32, %b: f32) {
      %sum = arith.addf %a, %b : f32
      linalg.yield %sum : f32
    }
  return %result : tensor<128xf32>
}

// -----
