// Shared dependency reproduction and execution-domain checks for New-L1.
#ifndef BISHENGIR_L1PREFETCH_DEPENDENCIES_H
#define BISHENGIR_L1PREFETCH_DEPENDENCIES_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::hivm::l1prefetch {

// Produced only by normalization of an accepted, launch-validated schedule.
// This records an execution-domain premise, NOT ranges for the trip count or
// its factors. Materialization consumes it before ordinary lowering.
constexpr llvm::StringLiteral kNonemptyTileStream =
    "program_split.nonempty_tile_stream";

// Argument role recorded from KernelLayout, never inferred from argument count.
// Consumed by MIX blockification; no external contract or normal-path change.
constexpr llvm::StringLiteral kLaunchGridAxis =
    "program_split.launch_grid_axis";

inline bool isNonemptyTileStream(scf::ForOp loop) {
  if (loop->hasAttr(kNonemptyTileStream))
    return true;
  auto lower = getConstantIntValue(loop.getLowerBound());
  auto upper = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  return lower && upper && step && *step > 0 && *lower < *upper;
}

// This LLVM revision declares integer remainder unconditionally speculatable,
// although its operation contract makes a zero divisor undefined. Keep this
// correction local to New-L1 movement; do not change ordinary compiler
// behavior.
inline bool isSpeculatableDependency(Operation *op) {
  if (isa<arith::RemSIOp, arith::RemUIOp>(op)) {
    APInt divisor;
    return matchPattern(op->getOperand(1), m_ConstantInt(&divisor)) &&
           !divisor.isZero() &&
           (!isa<arith::RemSIOp>(op) || !divisor.isAllOnes());
  }
  return isSpeculatable(op);
}

// Roots come from the caller's verified ABI/mapping. External values must
// dominate the destination and are reused, not speculated. For cloned values,
// either the original block's execution condition is preserved by the caller,
// or MLIR must prove speculation safe. Purity alone establishes neither.
class DependencyProof {
public:
  DependencyProof(Operation *scope, ValueRange roots,
                  ArrayRef<Block *> preservedBlocks,
                  Operation *destination = nullptr,
                  ArrayRef<Operation *> metadata = {}, bool addressOnly = true)
      : scope(scope), roots(roots.begin(), roots.end()),
        preservedBlocks(preservedBlocks.begin(), preservedBlocks.end()),
        destination(destination), metadata(metadata.begin(), metadata.end()),
        addressOnly(addressOnly) {}

  // Sinking an operation may reuse invariant values already available at the
  // destination. Their definitions are neither moved nor cloned (an allocation,
  // for example, must not be reclassified as a reproducible pure operation).
  void reuseDominating(Value value) {
    if (destination && dominance.dominates(value, destination))
      roots.push_back(value);
  }

  // Conditional scalar bounds retain the complete branch execution domain.
  // Enabled only by whole-Program-loop consumers, never historical schedules.
  void allowScalarConditionals() { scalarConditionals = true; }

  bool check(Value value) {
    if (llvm::is_contained(roots, value))
      return true;
    Operation *op = value.getDefiningOp();
    if (!op)
      return false; // A loop-carried value is not an implicitly permitted root.
    if (!scope->isAncestor(op) && op != scope)
      return destination && dominance.dominates(value, destination);
    if (addressOnly &&
        !isa<IntegerType, IndexType, MemRefType>(value.getType()))
      return false;
    return checkOperation(op);
  }

  // Relocation checks operations, including zero-result and non-address ops.
  // Do not apply an address result-type/count restriction to this API.
  bool checkOperation(Operation *op) {
    if (checked.contains(op))
      return true;
    if (scalarConditionals)
      if (auto conditional = dyn_cast<scf::IfOp>(op)) {
        if (conditional.getElseRegion().empty() ||
            llvm::any_of(conditional.getResultTypes(),
                         [](Type type) { return !type.isIntOrIndex(); }) ||
            !check(conditional.getCondition()))
          return false;
        // Keeping the branch predicate does not preserve an enclosing loop's
        // execution domain. Only inherit a preserved domain from the if itself;
        // otherwise each nested computation must independently be speculatable.
        bool preservedConditional =
            llvm::is_contained(preservedBlocks, conditional->getBlock());
        unsigned previousBlocks = preservedBlocks.size();
        bool valid = true;
        for (Region &region : op->getRegions()) {
          Block &block = region.front();
          if (preservedConditional)
            preservedBlocks.push_back(&block);
          for (Operation &nested : block.without_terminator())
            valid &=
                llvm::all_of(nested.getResults(),
                             [&](Value result) { return check(result); }) &&
                checkOperation(&nested);
          for (Value value : block.getTerminator()->getOperands())
            valid &= check(value);
        }
        preservedBlocks.resize(previousBlocks);
        if (valid)
          checked.insert(op);
        return valid;
      }
    bool approvedRead =
        isa<memref::LoadOp>(op) && llvm::is_contained(metadata, op);
    if (op->getNumRegions() || op->getNumSuccessors() ||
        (!approvedRead && !isMemoryEffectFree(op)))
      return false;
    if (!llvm::is_contained(preservedBlocks, op->getBlock()) &&
        !isSpeculatableDependency(op))
      return false;
    for (Value operand : op->getOperands())
      if (!check(operand))
        return false;
    checked.insert(op);
    return true;
  }

private:
  Operation *scope;
  SmallVector<Value> roots;
  SmallVector<Block *> preservedBlocks;
  Operation *destination;
  SmallVector<Operation *> metadata;
  bool addressOnly;
  bool scalarConditionals = false;
  llvm::SmallPtrSet<Operation *, 32> checked;
  DominanceInfo dominance;
};

// A scalar recurrence x[n+1] = x[n] +/- invariant has an exact modular
// closed form. Its original iter_arg and update remain on AIV; only address
// reproduction uses this fact. Other carried values, including tensor state,
// are not roots. InvariantProof must exclude the loop IV and all iter_args.
struct ScalarInduction {
  BlockArgument argument;
  Value initial, increment;
  bool subtract;
};

inline SmallVector<ScalarInduction>
scalarInductions(scf::ForOp loop, DependencyProof &invariantProof) {
  SmallVector<ScalarInduction> result;
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  for (auto [index, argument] : llvm::enumerate(loop.getRegionIterArgs())) {
    if (!isa<IntegerType>(argument.getType()))
      continue;
    Value increment;
    bool subtract = false;
    Value next = yield.getOperand(index);
    if (auto add = next.getDefiningOp<arith::AddIOp>()) {
      if (add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
        continue;
      if (add.getLhs() == argument)
        increment = add.getRhs();
      else if (add.getRhs() == argument)
        increment = add.getLhs();
    } else if (auto sub = next.getDefiningOp<arith::SubIOp>()) {
      if (sub.getOverflowFlags() != arith::IntegerOverflowFlags::none)
        continue;
      if (sub.getLhs() == argument) {
        increment = sub.getRhs();
        subtract = true;
      }
    }
    Value initial = loop.getInitArgs()[index];
    if (increment && invariantProof.check(increment) &&
        invariantProof.check(initial))
      result.push_back({argument, initial, increment, subtract});
  }
  return result;
}

inline DependencyProof stagingDependencies(func::FuncOp func, Operation *scope,
                                           ValueRange mappedRoots,
                                           Operation *destination,
                                           ArrayRef<Block *> preservedBlocks,
                                           bool addressOnly = true) {
  SmallVector<Value> roots(mappedRoots.begin(), mappedRoots.end());
  // Physical ABI arguments are available values, not positivity assumptions.
  llvm::append_range(roots, func.getArguments());
  SmallVector<Operation *> metadata;
  func.walk([&](memref::LoadOp load) {
    if (load->hasAttr("program_split.metadata") ||
        load->hasAttr("program_split.stable_read"))
      metadata.push_back(load);
  });
  return DependencyProof(scope, roots, preservedBlocks, destination, metadata,
                         addressOnly);
}

} // namespace mlir::hivm::l1prefetch
#endif
