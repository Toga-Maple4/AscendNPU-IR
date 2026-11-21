// RUN: mkdir -p %t.dir
// RUN: bishengir-compile %S/program-runtime-divisor.mlir --target=Ascend950PR_9579 --enable-lib-call-no-inline=false --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --enable-auto-blockify-loop=true --enable-auto-multi-buffer=true --enable-program-split-mix=true --enable-vf-fusion=true --enable-auto-bind-sub-block=true --limit-auto-multi-buffer-of-local-buffer=no-limit --enable-vf-merge-level=1 --l1-prefetch-trial-ssbuf-release --save-temps=%t.dir -o %t.dir/kernel.o
// RUN: %python %S/Inputs/check_ssbuf_final_drain.py %t.dir/kernel_mix_aic.ll

// Full compiler regression: the terminal release poll must survive annotation
// lowering, greedy canonicalization and final LLVM emission. Reuse the existing
// whole-program fixture rather than maintaining another workload copy.
