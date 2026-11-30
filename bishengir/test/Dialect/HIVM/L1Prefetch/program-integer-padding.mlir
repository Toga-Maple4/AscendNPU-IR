// The last column is observable output, so both original zero initialization
// and repair of the 32-byte ND delivery tail are necessary for integer input.
// RUN: %python %S/Inputs/check_integer_padding.py bishengir-opt bishengir-compile %s %t
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @integer_tiles(%lock: memref<?xi8>, %workspace: memref<?xi8>,
                          %a: memref<?xi8>, %b: memref<?xi8>, %o: memref<?xi8>,
                          %gx: i32, %gy: i32, %gz: i32,
                          %px: i32, %py: i32, %pz: i32)
      attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
                  ascend.memory.pointer_args_noalias, global_kernel = "local",
                  mix_mode = "aiv", parallel_mode = "simd"} {
    %tile = arith.constant 131072 : index
    %id = arith.index_cast %px : i32 to index
    %offset = arith.muli %id, %tile : index
    %av = memref.reinterpret_cast %a to offset: [%offset], sizes: [512, 128], strides: [256, 1]
      : memref<?xi8> to memref<512x128xi8, strided<[256, 1], offset: ?>>
    %bv = memref.reinterpret_cast %b to offset: [%offset], sizes: [512, 128], strides: [256, 1]
      : memref<?xi8> to memref<512x128xi8, strided<[256, 1], offset: ?>>
    %ov = memref.reinterpret_cast %o to offset: [%offset], sizes: [512, 128], strides: [256, 1]
      : memref<?xi8> to memref<512x128xi8, strided<[256, 1], offset: ?>>
    %aa = memref.alloc() : memref<512x128xi8>
    %ba = memref.alloc() : memref<512x128xi8>
    %z = arith.constant 0 : i8
    linalg.fill ins(%z : i8) outs(%aa : memref<512x128xi8>)
    linalg.fill ins(%z : i8) outs(%ba : memref<512x128xi8>)
    %as = memref.subview %av[0, 0] [512, 127] [1, 1] : memref<512x128xi8, strided<[256, 1], offset: ?>> to memref<512x127xi8, strided<[256, 1], offset: ?>>
    %atarget = memref.subview %aa[0, 0] [512, 127] [1, 1] : memref<512x128xi8> to memref<512x127xi8, strided<[128, 1]>>
    %bs = memref.subview %bv[0, 0] [512, 127] [1, 1] : memref<512x128xi8, strided<[256, 1], offset: ?>> to memref<512x127xi8, strided<[256, 1], offset: ?>>
    %btarget = memref.subview %ba[0, 0] [512, 127] [1, 1] : memref<512x128xi8> to memref<512x127xi8, strided<[128, 1]>>
    memref.copy %as, %atarget : memref<512x127xi8, strided<[256, 1], offset: ?>> to memref<512x127xi8, strided<[128, 1]>>
    memref.copy %bs, %btarget : memref<512x127xi8, strided<[256, 1], offset: ?>> to memref<512x127xi8, strided<[128, 1]>>
    %at = bufferization.to_tensor %aa restrict writable : memref<512x128xi8>
    %bt = bufferization.to_tensor %ba restrict writable : memref<512x128xi8>
    %sum = arith.addi %at, %bt : tensor<512x128xi8>
    bufferization.materialize_in_destination %sum in writable %ov
      : (tensor<512x128xi8>, memref<512x128xi8, strided<[256, 1], offset: ?>>) -> ()
    return
  }
}
