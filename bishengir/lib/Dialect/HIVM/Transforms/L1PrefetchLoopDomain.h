// Preserve a Program loop while adding balanced participation for empty peers.
#ifndef BISHENGIR_L1PREFETCH_LOOPDOMAIN_H
#define BISHENGIR_L1PREFETCH_LOOPDOMAIN_H

#include "L1PrefetchDependencies.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::hivm::l1prefetch {

struct BalancedProgramLoop {
  scf::ForOp loop;
  scf::IfOp active;
  Value originalLower, originalUpper, originalStep, originalIV;
  SmallVector<ScalarInduction> scalarInductions;
};

// The caller proves commonTrips >= ownTrips >= 0, an original positive i32
// step, and that both counts describe the original (possibly empty) domains.
// A count must be derived inside the same valid-program/metadata domain as its
// original bound. This helper establishes no numerical or launch premise.
//
// commonTrips is a synchronization ordinal, not an original program IV. The
// original body executes only for its own ordinals. Preserve every operation,
// all loop-carried state and each body execution condition. Inactive iterations
// only carry state; the materializer adds their balanced transfer protocol.
inline FailureOr<BalancedProgramLoop>
balanceProgramLoop(scf::ForOp original, Value commonTrips, Value ownTrips,
                   Value activeProgram, ArrayRef<ScalarInduction> inductions,
                   IRRewriter &rewriter) {
  if (!original || !original.getInductionVar().getType().isInteger(32) ||
      !commonTrips.getType().isInteger(64) ||
      !ownTrips.getType().isInteger(64) ||
      (activeProgram && !activeProgram.getType().isInteger(1)))
    return failure();
  auto step = getConstantIntValue(original.getStep());
  if (!step || *step <= 0)
    return failure();
  auto originalYield =
      dyn_cast<scf::YieldOp>(original.getBody()->getTerminator());
  if (!originalYield ||
      originalYield.getNumOperands() != original.getNumRegionIterArgs())
    return failure();
  SmallVector<unsigned> inductionIndices;
  for (const ScalarInduction &induction : inductions) {
    auto found = llvm::find(original.getRegionIterArgs(), induction.argument);
    if (found == original.getRegionIterArgs().end())
      return failure();
    inductionIndices.push_back(found - original.getRegionIterArgs().begin());
  }

  // Reject all unsupported inputs above, before making the first mutation.
  BalancedProgramLoop result;
  result.originalLower = original.getLowerBound();
  result.originalUpper = original.getUpperBound();
  result.originalStep = original.getStep();
  OpBuilder::InsertionGuard insertionGuard(rewriter);
  Location loc = original.getLoc();
  rewriter.setInsertionPoint(original);
  Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 64);
  Value one = rewriter.create<arith::ConstantIntOp>(loc, 1, 64);
  result.loop = rewriter.create<scf::ForOp>(loc, zero, commonTrips, one,
                                            original.getInitArgs());
  result.loop->setAttrs(original->getAttrs());
  rewriter.setInsertionPointToStart(result.loop.getBody());
  Value active = rewriter.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::slt, result.loop.getInductionVar(), ownTrips);
  if (activeProgram)
    active = rewriter.create<arith::AndIOp>(loc, active, activeProgram);
  result.active = rewriter.create<scf::IfOp>(loc, original.getResultTypes(),
                                             active, /*withElseRegion=*/true);
  Block &thenBlock = result.active.getThenRegion().front();
  Block &elseBlock = result.active.getElseRegion().front();
  // Zero-result SCF builders insert terminators automatically.
  if (!thenBlock.empty())
    rewriter.eraseOp(thenBlock.getTerminator());
  if (!elseBlock.empty())
    rewriter.eraseOp(elseBlock.getTerminator());
  rewriter.setInsertionPointToStart(&thenBlock);
  Value lower = rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(),
                                                result.originalLower);
  Value wideStep = rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(),
                                                   result.originalStep);
  Value offset = rewriter.create<arith::MulIOp>(
      loc, result.loop.getInductionVar(), wideStep);
  Value wideIV = rewriter.create<arith::AddIOp>(loc, lower, offset);
  result.originalIV =
      rewriter.create<arith::TruncIOp>(loc, rewriter.getI32Type(), wideIV);
  SmallVector<Value> bodyArguments{result.originalIV};
  llvm::append_range(bodyArguments, result.loop.getRegionIterArgs());
  // Moving the original body preserves selected-load identities and nested
  // control. Its original yield becomes the active branch's yield.
  rewriter.mergeBlocks(original.getBody(), &thenBlock, bodyArguments);
  rewriter.setInsertionPointToStart(&elseBlock);
  rewriter.create<scf::YieldOp>(loc, result.loop.getRegionIterArgs());
  if (!result.loop.getBody()->empty() &&
      isa<scf::YieldOp>(result.loop.getBody()->back()))
    rewriter.eraseOp(result.loop.getBody()->getTerminator());
  rewriter.setInsertionPointToEnd(result.loop.getBody());
  rewriter.create<scf::YieldOp>(loc, result.active.getResults());
  result.scalarInductions.assign(inductions.begin(), inductions.end());
  for (auto [index, induction] : llvm::enumerate(result.scalarInductions))
    induction.argument =
        result.loop.getRegionIterArgs()[inductionIndices[index]];
  rewriter.replaceOp(original, result.loop.getResults());
  return result;
}

} // namespace mlir::hivm::l1prefetch
#endif
