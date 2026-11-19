// RUN: bishengir-opt %s --annotation-lowering --convert-hivm-to-llvm | FileCheck %s
// The complete pipeline removes annotation marks before LLVM conversion.
// Protocol provenance must preserve polling semantics without changing ordinary
// unmarked SSBUF loads.
// CHECK-LABEL: llvm.func @poll
// CHECK: llvm.load volatile
// CHECK-LABEL: llvm.func @ordinary
// CHECK-NOT: llvm.load volatile
// CHECK: llvm.load
module {
  func.func @poll(%address: i64) -> i32 attributes {program_split.ssbuf_release = 0 : i64} {
    %p = hivm.hir.pointer_cast(%address) : memref<i32, #hivm.address_space<ssbuf>>
    %v = memref.load %p[] : memref<i32, #hivm.address_space<ssbuf>>
    annotation.mark %v {memref_ext.volatile} : i32
    return %v : i32
  }
  func.func @ordinary(%address: i64) -> i32 {
    %p = hivm.hir.pointer_cast(%address) : memref<i32, #hivm.address_space<ssbuf>>
    %v = memref.load %p[] : memref<i32, #hivm.address_space<ssbuf>>
    return %v : i32
  }
}
