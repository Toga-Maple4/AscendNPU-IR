// RUN: bishengir-opt %s --hfusion-fold-unit-dims | FileCheck %s

// CHECK-LABEL: func.func @selected
// CHECK: %[[BUFFER:.*]] = memref.alloc() : memref<1x128x64xf16>
// CHECK: annotation.mark %[[BUFFER]]
// CHECK: memref.copy {{.*}}memref<1x?x?xf16
// CHECK-LABEL: func.func @unselected
// CHECK: memref.alloc() : memref<128x64xf16>
// CHECK-LABEL: func.func @ordinary
// CHECK: memref.alloc() : memref<128x64xf16>
// CHECK: memref.expand_shape

func.func @selected(%src: memref<1x128x64xf16>, %rows: index, %cols: index) -> tensor<1x128x64xf16> attributes {program_split.transformed} {
  %dst = memref.alloc() : memref<1x128x64xf16>
  annotation.mark %dst {program_split.selected_input = 0 : i32} : memref<1x128x64xf16>
  %s = memref.subview %src[0, 0, 0] [1, %rows, %cols] [1, 1, 1] : memref<1x128x64xf16> to memref<1x?x?xf16, strided<[8192, 64, 1]>>
  %d = memref.subview %dst[0, 0, 0] [1, %rows, %cols] [1, 1, 1] : memref<1x128x64xf16> to memref<1x?x?xf16, strided<[8192, 64, 1]>>
  memref.copy %s, %d : memref<1x?x?xf16, strided<[8192, 64, 1]>> to memref<1x?x?xf16, strided<[8192, 64, 1]>>
  %t = bufferization.to_tensor %dst restrict writable : memref<1x128x64xf16>
  return %t : tensor<1x128x64xf16>
}

func.func @unselected(%src: memref<1x128x64xf16>, %rows: index, %cols: index) -> tensor<1x128x64xf16> attributes {program_split.transformed} {
  %dst = memref.alloc() : memref<1x128x64xf16>
  
  %s = memref.subview %src[0, 0, 0] [1, %rows, %cols] [1, 1, 1] : memref<1x128x64xf16> to memref<1x?x?xf16, strided<[8192, 64, 1]>>
  %d = memref.subview %dst[0, 0, 0] [1, %rows, %cols] [1, 1, 1] : memref<1x128x64xf16> to memref<1x?x?xf16, strided<[8192, 64, 1]>>
  memref.copy %s, %d : memref<1x?x?xf16, strided<[8192, 64, 1]>> to memref<1x?x?xf16, strided<[8192, 64, 1]>>
  %t = bufferization.to_tensor %dst restrict writable : memref<1x128x64xf16>
  return %t : tensor<1x128x64xf16>
}

func.func @ordinary(%src: memref<1x128x64xf16>, %rows: index, %cols: index) -> tensor<1x128x64xf16> {
  %dst = memref.alloc() : memref<1x128x64xf16>
  annotation.mark %dst {program_split.selected_input = 0 : i32} : memref<1x128x64xf16>
  %s = memref.subview %src[0, 0, 0] [1, %rows, %cols] [1, 1, 1] : memref<1x128x64xf16> to memref<1x?x?xf16, strided<[8192, 64, 1]>>
  %d = memref.subview %dst[0, 0, 0] [1, %rows, %cols] [1, 1, 1] : memref<1x128x64xf16> to memref<1x?x?xf16, strided<[8192, 64, 1]>>
  memref.copy %s, %d : memref<1x?x?xf16, strided<[8192, 64, 1]>> to memref<1x?x?xf16, strided<[8192, 64, 1]>>
  %t = bufferization.to_tensor %dst restrict writable : memref<1x128x64xf16>
  return %t : tensor<1x128x64xf16>
}
