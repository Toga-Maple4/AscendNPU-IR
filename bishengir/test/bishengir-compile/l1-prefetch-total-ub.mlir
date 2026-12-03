// The selected 64 KiB, 8 KiB and 8 KiB inputs each have two slots;
// their 160 KiB total fits in 248 KiB UB.
// The *whole* ordinary plan fails at 256.094 KiB. A real multibuffered selected
// input and that structured failure admit a trial; the final planner proves fit.
// The source is the unchanged original weighted LayerNorm forward row294 input.
// RUN: bishengir-compile %S/../Dialect/HIVM/L1Prefetch/program-side-inputs.mlir --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --mlir-print-ir-after=hivm-plan-memory-regbase --mlir-print-ir-after=l1-prefetch-materialize --mlir-disable-threading -o %t.o > %t.log 2>&1
// RUN: FileCheck %s --check-prefix=PROOF < %t.log
// RUN: FileCheck %s --check-prefix=READERS < %t.log
// RUN: FileCheck %s --check-prefix=SPLIT < %t.o.program_split.json
// RUN: bishengir-compile %S/../Dialect/HIVM/L1Prefetch/program-side-inputs.mlir --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=false --enable-program-split-mix=true -o %t.single.o > %t.single.log 2>&1
// RUN: FileCheck %s --check-prefix=ORDINARY < %t.single.o.program_split.json
// RUN: not grep 'trying New-L1' %t.single.log
// RUN: sed 's/^    %20 = arith.cmpi slt, %17,/%equiv = arith.addi %17, %c0 : index\n    %20 = arith.cmpi slt, %equiv,/' %S/../Dialect/HIVM/L1Prefetch/program-side-inputs.mlir | bishengir-compile --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --mlir-print-ir-after=hivm-plan-memory-regbase --mlir-print-ir-after=l1-prefetch-materialize --mlir-disable-threading -o %t.equivalent.o > %t.equivalent.log 2>&1
// RUN: FileCheck %s --check-prefix=SPLIT < %t.equivalent.o.program_split.json
// RUN: FileCheck %s --check-prefix=READERS < %t.equivalent.log
// PROOF: hivm.memory_failure = {capacity_bits = 2031616 : i64, required_bits = 2097920 : i64, space = "UB"}
// PROOF: kind = "proven_ub_capacity_failure", lower_bound_bits = 1048576 : i64
// PROOF-SAME: slots = array<i32: 2, 2, 2>
// PROOF-SAME: ub_capacity_bits = 2031616 : i64, ub_required_bits = 2097920 : i64
// PROOF: trying New-L1 after UB failure and confirmed selected-input multibuffering
// PROOF: program_split.memory_result = {aligned_slot_bits = array<i64: 524288, 65536, 65536>, capacity_bits = 2031616 : i64, kind = "ordinary_plan_succeeded", lower_bound_bits = 655360 : i64
// PROOF-SAME: slots = array<i32: 1, 1, 1>
// READERS: IR Dump After L1PrefetchMaterialize
// READERS: hivm.hir.store{{.*}}hivm.sync_memory_read_ids = array<i32: 0, 1, 2>
// READERS: hivm.hir.store{{.*}}hivm.sync_memory_read_ids = array<i32: 0, 1, 2>
// READERS: hivm.hir.store{{.*}}hivm.sync_memory_read_ids = array<i32: 0, 1, 2>
// SPLIT: "kind":"split_mix_half_grid"
// SPLIT-SAME: "kind":"program_tiles"
// ORDINARY: "kind":"ordinary"
