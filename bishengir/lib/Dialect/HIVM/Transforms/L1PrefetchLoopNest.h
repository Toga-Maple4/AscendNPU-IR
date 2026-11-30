// Keep an ancestor prefix once per active row around a balanced inner stream.
#ifndef BISHENGIR_L1PREFETCH_LOOPNEST_H
#define BISHENGIR_L1PREFETCH_LOOPNEST_H

#include "L1PrefetchLoopDomain.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::hivm::l1prefetch {

struct ProgramAncestorSkeleton {
  scf::IfOp prefix;
  scf::ForOp inner;
  scf::IfOp payload;
  // Original prefix values remain defined inside the active prefix. Consumers
  // use the corresponding guarded result. AIC address reproduction must prove
  // and clone the original definition in the active peer's domain; an if-result
  // by itself is never proof of an address dependency.
  SmallVector<std::pair<Value, Value>> prefixBindings;
};

// A pure tensor generator has no memory effects or tensor reads. Identity
// output maps with parallel iterators generate each output element once, and
// each scalar-region operation must itself be safe to speculate. This covers
// semantically equivalent structured generators without testing an op name.
inline bool isSpeculatableTensorGenerator(Operation *op) {
  auto structured = dyn_cast<linalg::LinalgOp>(op);
  if (!structured || !structured.hasPureTensorSemantics() ||
      !isMemoryEffectFree(op) ||
      llvm::any_of(
          structured.getDpsInputs(),
          [](Value value) { return isa<ShapedType>(value.getType()); }) ||
      llvm::any_of(structured.getIteratorTypesArray(),
                   [](utils::IteratorType type) {
                     return type != utils::IteratorType::parallel;
                   }))
    return false;
  auto maps = structured.getIndexingMapsArray();
  for (unsigned output = 0; output < structured.getNumDpsInits(); ++output)
    if (!maps[structured.getNumDpsInputs() + output].isIdentity())
      return false;
  bool safe = true;
  Operation *terminator = structured.getBlock()->getTerminator();
  op->walk([&](Operation *nested) {
    if (nested != op && nested != terminator &&
        (!isMemoryEffectFree(nested) || !isSpeculatableDependency(nested)))
      safe = false;
  });
  return safe;
}

// Plan only scalar joins. Moving safe tensor generators to their original
// pre-inner position avoids introducing new tensor-phi buffers in UB.
inline llvm::SmallPtrSet<Operation *, 16>
programPureTensorPrefix(ArrayRef<Operation *> prefix) {
  llvm::SmallPtrSet<Operation *, 16> all(prefix.begin(), prefix.end()), pure;
  for (Operation *op : llvm::reverse(prefix)) {
    bool safe = isSpeculatableTensorGenerator(op) ||
                (isSpeculatableDependency(op) &&
                 llvm::none_of(op->getOperandTypes(), [](Type type) {
                   return isa<ShapedType>(type);
                 }));
    if (!llvm::any_of(op->getResultTypes(),
                      [](Type type) { return isa<RankedTensorType>(type); }) ||
        !isMemoryEffectFree(op) || !safe)
      continue;
    bool usersAfter = llvm::all_of(op->getUsers(), [&](Operation *user) {
      for (Operation *parent = user; parent; parent = parent->getParentOp())
        if (all.contains(parent))
          return pure.contains(parent);
      return true;
    });
    if (usersAfter)
      pure.insert(op);
  }
  return pure;
}

inline bool canExposeProgramInnerLoop(scf::ForOp ancestor, scf::ForOp inner) {
  if (!ancestor || !inner || ancestor.getNumRegionIterArgs() ||
      inner.getNumRegionIterArgs() || inner->getParentOp() != ancestor)
    return false;
  SmallVector<Operation *> prefix;
  for (Operation &op : ancestor.getBody()->without_terminator()) {
    if (&op == inner.getOperation())
      break;
    prefix.push_back(&op);
  }
  // An inactive row cannot provide the selected stream's step through a
  // scalar prefix join. Mirror expose's requirement before any rewriting.
  if (llvm::is_contained(prefix, inner.getStep().getDefiningOp()))
    return false;
  auto pure = programPureTensorPrefix(prefix);
  llvm::SmallPtrSet<Operation *, 16> guarded;
  for (Operation *op : prefix)
    if (!pure.contains(op))
      guarded.insert(op);
  for (Operation *op : prefix) {
    if (pure.contains(op))
      continue;
    for (Value value : op->getResults()) {
      bool escapes = llvm::any_of(value.getUsers(), [&](Operation *user) {
        for (Operation *parent = user; parent; parent = parent->getParentOp())
          if (guarded.contains(parent))
            return false;
        return true;
      });
      if (escapes && !isa<IntegerType, IndexType, FloatType>(value.getType()))
        return false;
    }
  }
  return true;
}

// Structural preparation only. The caller has proved the ancestor domain and
// must also prove/balance the selected inner domain before materialization.
// The original ancestor currently has no carried state; preserving a carried
// ancestor across split prefix/body/suffix needs a separate state derivation.
inline FailureOr<ProgramAncestorSkeleton>
exposeProgramInnerLoop(BalancedProgramLoop ancestor, scf::ForOp inner,
                       IRRewriter &rewriter) {
  if (!ancestor.loop || !ancestor.active || !inner ||
      ancestor.loop.getNumRegionIterArgs() || ancestor.active.getNumResults() ||
      inner->getParentOp() != ancestor.active)
    return failure();
  Block &body = ancestor.active.getThenRegion().front();
  SmallVector<Operation *> prefix;
  for (Operation &op : body.without_terminator()) {
    if (&op == inner.getOperation())
      break;
    prefix.push_back(&op);
  }
  llvm::SmallPtrSet<Operation *, 16> prefixSet(prefix.begin(), prefix.end());
  auto pureTensorSet = programPureTensorPrefix(prefix);
  SmallVector<Operation *> pureTensorPrefix;
  for (Operation *op : prefix)
    if (pureTensorSet.contains(op))
      pureTensorPrefix.push_back(op);
  llvm::erase_if(prefix,
                 [&](Operation *op) { return pureTensorSet.contains(op); });
  for (Operation *op : pureTensorPrefix)
    prefixSet.erase(op);
  auto step = getConstantIntValue(inner.getStep());
  if (!step || *step <= 0 ||
      prefixSet.contains(inner.getStep().getDefiningOp()))
    return failure(); // An inactive placeholder cannot supply the loop step.
  SmallVector<Value> escapes;
  SmallVector<Type> types;
  for (Operation *op : prefix)
    for (Value value : op->getResults()) {
      bool escapesPrefix = llvm::any_of(value.getUsers(), [&](Operation *user) {
        for (Operation *parent = user; parent; parent = parent->getParentOp())
          if (prefixSet.contains(parent))
            return false;
        return true;
      });
      if (!escapesPrefix)
        continue;
      Type type = value.getType();
      if (!isa<IntegerType, IndexType, FloatType>(type))
        return failure();
      escapes.push_back(value);
      types.push_back(type);
    }
  auto oldYield = dyn_cast<scf::YieldOp>(inner.getBody()->getTerminator());
  if (!oldYield || oldYield.getNumOperands() != inner.getNumRegionIterArgs())
    return failure();

  // All rejection checks precede mutation. Original reads/fills stay guarded,
  // once per ancestor iteration. No prefix expression is cloned into a tile.
  ProgramAncestorSkeleton result;
  result.inner = inner;
  OpBuilder::InsertionGuard insertionGuard(rewriter);
  Location loc = inner.getLoc();
  Value active = ancestor.active.getCondition();
  rewriter.setInsertionPoint(ancestor.active);
  result.prefix = rewriter.create<scf::IfOp>(loc, types, active, true);
  Block &prefixThen = result.prefix.getThenRegion().front();
  Block &prefixElse = result.prefix.getElseRegion().front();
  if (!prefixThen.empty())
    rewriter.eraseOp(prefixThen.getTerminator());
  if (!prefixElse.empty())
    rewriter.eraseOp(prefixElse.getTerminator());
  for (Operation *op : prefix)
    op->moveBefore(&prefixThen, prefixThen.end());
  rewriter.setInsertionPointToEnd(&prefixThen);
  rewriter.create<scf::YieldOp>(loc, escapes);
  rewriter.setInsertionPointToStart(&prefixElse);
  SmallVector<Value> placeholders;
  for (Type type : types)
    placeholders.push_back(rewriter.create<arith::ConstantOp>(
        loc, type, rewriter.getZeroAttr(type)));
  rewriter.create<scf::YieldOp>(loc, placeholders);
  for (Operation *op : pureTensorPrefix)
    op->moveBefore(ancestor.active);
  inner->moveBefore(ancestor.active);
  for (auto [original, replacement] :
       llvm::zip(escapes, result.prefix.getResults())) {
    original.replaceUsesWithIf(replacement, [&](OpOperand &use) {
      return !result.prefix->isAncestor(use.getOwner());
    });
    result.prefixBindings.emplace_back(original, replacement);
  }

  // Keep all original inner effects under the active-row predicate. Inactive
  // iterations execute only protocol inserted later outside this payload.
  rewriter.setInsertionPointToStart(inner.getBody());
  result.payload =
      rewriter.create<scf::IfOp>(loc, inner.getResultTypes(), active, true);
  Block &payloadThen = result.payload.getThenRegion().front();
  Block &payloadElse = result.payload.getElseRegion().front();
  if (!payloadThen.empty())
    rewriter.eraseOp(payloadThen.getTerminator());
  if (!payloadElse.empty())
    rewriter.eraseOp(payloadElse.getTerminator());
  for (Operation &op : llvm::make_early_inc_range(*inner.getBody()))
    if (&op != result.payload.getOperation())
      op.moveBefore(&payloadThen, payloadThen.end());
  rewriter.setInsertionPointToStart(&payloadElse);
  rewriter.create<scf::YieldOp>(loc, inner.getRegionIterArgs());
  rewriter.setInsertionPointToEnd(inner.getBody());
  rewriter.create<scf::YieldOp>(loc, result.payload.getResults());
  return result;
}

} // namespace mlir::hivm::l1prefetch
#endif
