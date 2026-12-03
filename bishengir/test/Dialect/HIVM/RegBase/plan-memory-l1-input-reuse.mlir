// RUN: %python %S/Inputs/check_l1_input_reuse_preference.py bishengir-opt %s %t
// The split AIV receives input from its peer, so its selected UB root is named
// by the existing final-reader mark rather than a local MTE1 operation.
// This planner-only fixture checks allocation preference, not execution.
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @cube() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    return
  }
  func.func private @compute(%input: memref<16384xf32, #hivm.address_space<ub>>,
                             %output: memref<16384xf32, #hivm.address_space<ub>>)
      attributes {hivm.vector_function, no_inline} {
    %zero = arith.constant 0 : index
    %end = arith.constant 16384 : index
    %step = arith.constant 64 : index
    %pad = arith.constant 0.0 : f32
    scf.for %i = %zero to %end step %step {
      %value = vector.transfer_read %input[%i], %pad {in_bounds = [true]} : memref<16384xf32, #hivm.address_space<ub>>, vector<64xf32>
      %sum = arith.addf %value, %value : vector<64xf32>
      vector.transfer_write %sum, %output[%i] {in_bounds = [true]} : vector<64xf32>, memref<16384xf32, #hivm.address_space<ub>>
    }
    return
  }
  func.func @load_compute_store(%src: memref<16384xf32, #hivm.address_space<gm>>,
                               %dst: memref<16384xf32, #hivm.address_space<gm>>)
      attributes {program_split.transformed, hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0 : index
    %end = arith.constant 4 : index
    %one = arith.constant 1 : index
    scf.for %i = %zero to %end step %one {
      %input = memref.alloc() : memref<16384xf32, #hivm.address_space<ub>>
      annotation.mark %input {hivm.sync_memory_read_id = 0 : i32} : memref<16384xf32, #hivm.address_space<ub>>
      %output = memref.alloc() : memref<16384xf32, #hivm.address_space<ub>>
      func.call @compute(%input, %output) {hivm.vector_function, no_inline} : (memref<16384xf32, #hivm.address_space<ub>>, memref<16384xf32, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%output : memref<16384xf32, #hivm.address_space<ub>>) outs(%dst : memref<16384xf32, #hivm.address_space<gm>>)
    }
    return
  }
}
