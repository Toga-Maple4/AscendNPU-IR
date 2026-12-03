// RUN: mkdir -p %t.dir
// RUN: bishengir-compile %S/program-side-inputs.mlir --target=Ascend950PR_9579 --disable-ffts --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --enable-vf-fusion=true --enable-auto-bind-sub-block=true --limit-auto-multi-buffer-of-local-buffer=no-limit --enable-vf-merge-level=1 --save-temps=%t.dir -o %t.dir/kernel.o
// RUN: python3 %S/Inputs/check_initialization_participation.py %t.dir/module.hivm.opt.mlir
// Interpret scalar control flow only, never execute a device kernel. The actual
// final IR must skip initialization-only events on full pairs, while retaining
// any event that also protects reuse. Check final readers, complete deliveries,
// partial/mixed/inactive/zero domains and drains; removing balanced endpoints
// must fail when it removes the only ordering obligation.
// RUN: python3 %S/Inputs/check_initialization_controls.py %S/program-side-inputs.mlir bishengir-compile %t.controls
