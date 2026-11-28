// RUN: %python %S/Inputs/check_memory_retry_policy.py bishengir-opt %s %t
// The same load/VF/store loop exercises legal reuse and preserving MB. The
// checker substitutes only tile width, MB marks and attempt-local policy.
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @cube() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    return
  }
  func.func private @compute(%input: memref<32768xf32, #hivm.address_space<ub>>,
                             %output: memref<32768xf32, #hivm.address_space<ub>>)
      attributes {hivm.vector_function, no_inline} {
    %zero = arith.constant 0 : index
    %end = arith.constant 32768 : index
    %step = arith.constant 64 : index
    %pad = arith.constant 0.0 : f32
    scf.for %i = %zero to %end step %step {
      %value = vector.transfer_read %input[%i], %pad {in_bounds = [true]} : memref<32768xf32, #hivm.address_space<ub>>, vector<64xf32>
      %sum = arith.addf %value, %value : vector<64xf32>
      vector.transfer_write %sum, %output[%i] {in_bounds = [true]} : vector<64xf32>, memref<32768xf32, #hivm.address_space<ub>>
    }
    return
  }
  func.func @load_compute_store(%src: memref<32768xf32, #hivm.address_space<gm>>,
                               %dst: memref<32768xf32, #hivm.address_space<gm>>)
      attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0 : index
    %end = arith.constant 4 : index
    %one = arith.constant 1 : index
    scf.for %i = %zero to %end step %one {
      %input = memref.alloc() : memref<32768xf32, #hivm.address_space<ub>>
      // INPUT_MARK
      %output = memref.alloc() : memref<32768xf32, #hivm.address_space<ub>>
      // OUTPUT_MARK
      hivm.hir.load ins(%src : memref<32768xf32, #hivm.address_space<gm>>) outs(%input : memref<32768xf32, #hivm.address_space<ub>>)
      func.call @compute(%input, %output) {hivm.vector_function, no_inline} : (memref<32768xf32, #hivm.address_space<ub>>, memref<32768xf32, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%output : memref<32768xf32, #hivm.address_space<ub>>) outs(%dst : memref<32768xf32, #hivm.address_space<gm>>)
    }
    return
  }
}
