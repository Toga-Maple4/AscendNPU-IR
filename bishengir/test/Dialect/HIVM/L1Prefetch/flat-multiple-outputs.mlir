// RUN: python3 %S/Inputs/check_flat_outputs.py %S/l1-prefetch-flat.mlir bishengir-opt bishengir-compile %t
// Multiple bounded pointwise outputs reuse the existing flat ownership,
// padding-unobservability, materialization and final-reader synchronization.
