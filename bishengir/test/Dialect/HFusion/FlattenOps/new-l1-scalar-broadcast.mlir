// RUN: bishengir-opt %s --hfusion-inline-brc --canonicalize | FileCheck %s
// New-L1 changes a vector-only entry into MIX. Preserve ordinary scalar operand
// preparation so the existing inliner does not materialize full broadcast tiles.
// No new fusion policy is introduced; ordinary MIX preparation stays unchanged.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @new_l1
  // CHECK-NOT: linalg.fill
  // CHECK: linalg.elemwise_binary
  // CHECK-SAME: ins({{.*}} : tensor<16x32xf32>, f32)
  func.func @new_l1(%input: tensor<16x32xf32>, %scale: f32) -> tensor<16x32xf32> attributes {program_split.transformed} {
    %empty = tensor.empty() : tensor<16x32xf32>
    %filled = linalg.fill ins(%scale : f32) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
    %result = linalg.mul ins(%input, %filled : tensor<16x32xf32>, tensor<16x32xf32>) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
    return %result : tensor<16x32xf32>
  }
  // CHECK-LABEL: func.func @ordinary
  // CHECK: linalg.fill
  // CHECK: linalg.mul
  func.func @ordinary(%input: tensor<16x32xf32>, %scale: f32) -> tensor<16x32xf32> {
    %empty = tensor.empty() : tensor<16x32xf32>
    %filled = linalg.fill ins(%scale : f32) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
    %result = linalg.mul ins(%input, %filled : tensor<16x32xf32>, tensor<16x32xf32>) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
    return %result : tensor<16x32xf32>
  }
  // A map has no output region argument and cannot use named-op generalization.
  // CHECK-LABEL: func.func @mapped
  // CHECK: linalg.map
  func.func @mapped(%a: tensor<32xi32>, %b: tensor<32xi32>) -> tensor<32xi32> attributes {program_split.transformed} {
    %empty = tensor.empty() : tensor<32xi32>
    %result = linalg.map { arith.andi } ins(%a, %b : tensor<32xi32>, tensor<32xi32>) outs(%empty : tensor<32xi32>)
    return %result : tensor<32xi32>
  }
}
