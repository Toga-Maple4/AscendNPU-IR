// Integer staging preserves values bit-for-bit through the existing DMA ABI.
// RUN: %python %S/Inputs/check_program_integer_tiles.py bishengir-opt bishengir-compile %s %t
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @integer_tiles(%lock: memref<?xi8>, %workspace: memref<?xi8>,
                          %a: memref<?xi32>, %b: memref<?xi32>, %o: memref<?xi32>,
                          %gx: i32, %gy: i32, %gz: i32,
                          %px: i32, %py: i32, %pz: i32)
      attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
                  ascend.memory.pointer_args_noalias, global_kernel = "local",
                  mix_mode = "aiv", parallel_mode = "simd"} {
    %tile = arith.constant 32768 : index
    %id = arith.index_cast %px : i32 to index
    %offset = arith.muli %id, %tile : index
    %av = memref.reinterpret_cast %a to offset: [%offset], sizes: [128, 128], strides: [256, 1]
      : memref<?xi32> to memref<128x128xi32, strided<[256, 1], offset: ?>>
    %bv = memref.reinterpret_cast %b to offset: [%offset], sizes: [128, 128], strides: [256, 1]
      : memref<?xi32> to memref<128x128xi32, strided<[256, 1], offset: ?>>
    %ov = memref.reinterpret_cast %o to offset: [%offset], sizes: [128, 128], strides: [256, 1]
      : memref<?xi32> to memref<128x128xi32, strided<[256, 1], offset: ?>>
    %aa = memref.alloc() : memref<128x128xi32>
    %ba = memref.alloc() : memref<128x128xi32>
    memref.copy %av, %aa : memref<128x128xi32, strided<[256, 1], offset: ?>> to memref<128x128xi32>
    memref.copy %bv, %ba : memref<128x128xi32, strided<[256, 1], offset: ?>> to memref<128x128xi32>
    %at = bufferization.to_tensor %aa restrict writable : memref<128x128xi32>
    %bt = bufferization.to_tensor %ba restrict writable : memref<128x128xi32>
    %sum = arith.addi %at, %bt : tensor<128x128xi32>
    bufferization.materialize_in_destination %sum in writable %ov
      : (tensor<128x128xi32>, memref<128x128xi32, strided<[256, 1], offset: ?>>) -> ()
    return
  }
}
