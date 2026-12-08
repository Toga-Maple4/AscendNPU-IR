// RUN: bishengir-opt %s --vf-fusion | FileCheck %s --check-prefix=VECTOR
// RUN: sed 's/program_split.transformed, //' %s | bishengir-opt --vf-fusion | FileCheck %s --check-prefix=NATIVE
// RUN: sed 's/hivm.part_of_mix, program_split.transformed, //' %s | bishengir-opt --vf-fusion | FileCheck %s --check-prefix=VECTOR

// New-L1 changes input delivery, not the original vector computation's fusion
// policy. Preserve the vector insert_slice boundary for converted functions.
// Native MIX still fuses the padding fill and insertion with the computation;
// ordinary vector code retains its existing partition. The outliner is unchanged.

// VECTOR-LABEL: func.func private @padding_compute_fused_0(
// VECTOR-NOT: linalg.fill
// VECTOR: linalg.elemwise_binary {fun = #linalg.binary_fn<div>}
// VECTOR: linalg.broadcast
// VECTOR: linalg.sub
// VECTOR-NOT: tensor.insert_slice
// VECTOR: return
// VECTOR-LABEL: func.func @padding_compute(
// VECTOR: linalg.fill
// VECTOR: call @padding_compute_fused_0
// VECTOR: tensor.insert_slice
// VECTOR: linalg.mul
// VECTOR: return

// NATIVE-LABEL: func.func private @padding_compute_fused_0(
// NATIVE: linalg.fill
// NATIVE: linalg.elemwise_binary {fun = #linalg.binary_fn<div>}
// NATIVE: linalg.broadcast
// NATIVE: linalg.sub
// NATIVE: tensor.insert_slice
// NATIVE: linalg.mul
// NATIVE: return
// NATIVE-LABEL: func.func @padding_compute(
// NATIVE-NOT: linalg.fill
// NATIVE: call @padding_compute_fused_0
// NATIVE-NOT: tensor.insert_slice
// NATIVE: return

module {
  func.func @padding_compute(%input: tensor<8x64xf32>, %mean: tensor<8xf32>, %rows: index, %cols: index) -> (tensor<8xf32>, tensor<8x64xf32>) attributes {hivm.part_of_mix, program_split.transformed, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
    %zero = arith.constant 0.0 : f32
    %scale = arith.constant 64.0 : f32
    %tile = tensor.empty() : tensor<8x64xf32>
    %row = tensor.empty() : tensor<8xf32>
    %padding = linalg.fill ins(%zero : f32) outs(%tile : tensor<8x64xf32>) -> tensor<8x64xf32>
    %div = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%mean, %scale : tensor<8xf32>, f32) outs(%row : tensor<8xf32>) -> tensor<8xf32>
    %broadcast = linalg.broadcast ins(%div : tensor<8xf32>) outs(%tile : tensor<8x64xf32>) dimensions = [1]
    %sub = linalg.sub ins(%input, %broadcast : tensor<8x64xf32>, tensor<8x64xf32>) outs(%tile : tensor<8x64xf32>) -> tensor<8x64xf32>
    %slice = tensor.extract_slice %sub[0, 0] [%rows, %cols] [1, 1] : tensor<8x64xf32> to tensor<?x?xf32>
    %insert = tensor.insert_slice %slice into %padding[0, 0] [%rows, %cols] [1, 1] : tensor<?x?xf32> into tensor<8x64xf32>
    %square = linalg.mul ins(%insert, %insert : tensor<8x64xf32>, tensor<8x64xf32>) outs(%tile : tensor<8x64xf32>) -> tensor<8x64xf32>
    return %div, %square : tensor<8xf32>, tensor<8x64xf32>
  }
}
