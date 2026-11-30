// Account unchanged side-input acquisition without authorizing its movement.
#ifndef BISHENGIR_L1PREFETCH_RETAINED_EFFECTS_H
#define BISHENGIR_L1PREFETCH_RETAINED_EFFECTS_H

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::hivm::l1prefetch {

// The caller retains the complete operation at its original AIV execution site,
// with the original per-AIV program order, and proves each external read root
// disjoint from every writer under the verified pointer noalias ABI. This is
// effect accounting only: it grants no address cloning or speculation.
inline bool isRetainedReadOnlyTensorInput(
    Operation *op, llvm::function_ref<bool(Value)> isStableExternalRead) {
  auto interface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!interface || op->getNumRegions())
    return false;
  SmallVector<MemoryEffects::EffectInstance> effects;
  interface.getEffects(effects);
  bool externalRead = false;
  for (const auto &effect : effects) {
    Value value = effect.getValue();
    if (!value || effect.getResource() != SideEffects::DefaultResource::get())
      return false;
    if (isa<MemoryEffects::Read>(effect.getEffect())) {
      if (isa<RankedTensorType>(value.getType()))
        continue;
      if (!isa<MemRefType>(value.getType()) || !isStableExternalRead(value))
        return false;
      externalRead = true;
      continue;
    }
    // A fresh tensor destination has no external storage to conflict with an
    // earlier selected GM read. Buffer writes and unknown resource effects
    // remain unaccounted; their ownership requires a separate proof.
    if (isa<MemoryEffects::Write>(effect.getEffect()) &&
        value.getDefiningOp<tensor::EmptyOp>())
      continue;
    return false;
  }
  return externalRead;
}

} // namespace mlir::hivm::l1prefetch
#endif
