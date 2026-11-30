// RUN: bishengir-opt %s --hfusion-inline-brc --canonicalize | FileCheck %s
// The scalar preparation helper may convert only named operations it generalizes.
// Existing multi-operation generic bodies have a different proof precondition.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @existing_generic_only
  // CHECK: linalg.generic
  // CHECK: arith.mulf
  // CHECK: arith.addf
  // CHECK: linalg.yield
  func.func @existing_generic_only(%a: tensor<32xf32>, %b: tensor<32xf32>) -> tensor<32xf32> attributes {program_split.transformed} {
    %empty = tensor.empty() : tensor<32xf32>
    %result = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%a, %b : tensor<32xf32>, tensor<32xf32>) outs(%empty : tensor<32xf32>) {
    ^bb0(%x: f32, %y: f32, %unused: f32):
      %product = arith.mulf %x, %y : f32
      %sum = arith.addf %product, %x : f32
      linalg.yield %sum : f32
    } -> tensor<32xf32>
    return %result : tensor<32xf32>
  }
  // Strict root selection must also exclude existing generic use-def neighbors.
  // CHECK-LABEL: func.func @existing_generic_neighbors
  // CHECK: linalg.generic
  // CHECK: arith.mulf
  // CHECK: arith.addf
  // CHECK: linalg.yield
  // CHECK-NOT: linalg.fill
  // CHECK: linalg.elemwise_binary
  // CHECK-SAME: ins({{.*}} : tensor<32xf32>, f32)
  // CHECK: linalg.generic
  // CHECK: arith.mulf
  // CHECK: arith.addf
  // CHECK: linalg.yield
  func.func @existing_generic_neighbors(%a: tensor<32xf32>, %b: tensor<32xf32>, %scale: f32) -> tensor<32xf32> attributes {program_split.transformed} {
    %empty = tensor.empty() : tensor<32xf32>
    %before = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%a, %b : tensor<32xf32>, tensor<32xf32>) outs(%empty : tensor<32xf32>) {
    ^bb0(%x: f32, %y: f32, %unused: f32):
      %product = arith.mulf %x, %y : f32
      %sum = arith.addf %product, %x : f32
      linalg.yield %sum : f32
    } -> tensor<32xf32>
    %filled = linalg.fill ins(%scale : f32) outs(%empty : tensor<32xf32>) -> tensor<32xf32>
    %scaled = linalg.mul ins(%before, %filled : tensor<32xf32>, tensor<32xf32>) outs(%empty : tensor<32xf32>) -> tensor<32xf32>
    %after = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%scaled, %b : tensor<32xf32>, tensor<32xf32>) outs(%empty : tensor<32xf32>) {
    ^bb0(%x: f32, %y: f32, %unused: f32):
      %product = arith.mulf %x, %y : f32
      %sum = arith.addf %product, %x : f32
      linalg.yield %sum : f32
    } -> tensor<32xf32>
    return %after : tensor<32xf32>
  }
}
