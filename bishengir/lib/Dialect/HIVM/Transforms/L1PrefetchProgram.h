// Whole-program staging proofs. Computation and output addressing stay intact.
#ifndef BISHENGIR_L1PREFETCH_PROGRAM_H
#define BISHENGIR_L1PREFETCH_PROGRAM_H

#include "L1PrefetchAddress.h"
#include "L1PrefetchDependencies.h"
#include "L1PrefetchFacts.h"
#include "L1PrefetchLoopNest.h"
#include "L1PrefetchRetainedEffects.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

namespace mlir::hivm::l1prefetch {

// The AIC may reproduce scalar address calculations and explicitly proved
// stable reads in their original execution domain, never tensor computation.
inline bool programAddress(Value value, func::FuncOp func, KernelLayout &layout,
                           ArrayRef<Operation *> stableReads = {},
                           bool scalarConditionals = false) {
  SmallVector<Value> roots;
  for (BlockArgument arg : func.getArguments())
    if (arg.getArgNumber() >= layout.publicBegin() &&
        (isa<IntegerType, IndexType>(arg.getType()) ||
         (layout.isPublic(arg) && isa<MemRefType>(arg.getType()))))
      roots.push_back(arg);
  // These definitions are unconditional in the original logical program.
  // normalizeFlat keeps them inside its valid-program guard; materialization
  // reproduces that guard before the address. Runtime divisors need no invented
  // range: their original execution condition is retained.
  DependencyProof proof(func, roots, {&func.getBody().front()}, nullptr,
                        stableReads);
  if (scalarConditionals)
    proof.allowScalarConditionals();
  return proof.check(value);
}

// A Program loop may reproduce an address from public ABI values, the original
// row IV and pure arithmetic in the same row-loop execution domain.
// Loop-carried tensor accumulators are deliberately not roots.
inline bool programLoopAddress(Value value, func::FuncOp func,
                               KernelLayout &layout, scf::ForOp loop,
                               ArrayRef<Operation *> stableReads = {}) {
  SmallVector<Value> roots{loop.getInductionVar()};
  auto ancestor = dyn_cast<scf::ForOp>(loop->getParentOp());
  if (ancestor)
    roots.push_back(ancestor.getInductionVar());
  for (BlockArgument arg : func.getArguments())
    if (arg.getArgNumber() >= layout.publicBegin() &&
        (isa<IntegerType, IndexType>(arg.getType()) ||
         (layout.isPublic(arg) && isa<MemRefType>(arg.getType()))))
      roots.push_back(arg);
  SmallVector<Value> invariantRoots(roots.begin() + 1, roots.end());
  SmallVector<Block *> preserved{&func.getBody().front()};
  if (ancestor)
    preserved.push_back(ancestor.getBody());
  // Invariance does not require speculation. Materialization reconstructs
  // these scalar recurrences only inside this peer's original loop domain.
  SmallVector<Block *> invariantBlocks(preserved);
  invariantBlocks.push_back(loop.getBody());
  DependencyProof invariantProof(func.getOperation(), invariantRoots,
                                 invariantBlocks, nullptr, stableReads);
  invariantProof.allowScalarConditionals();
  for (auto induction : scalarInductions(loop, invariantProof))
    roots.push_back(induction.argument);
  preserved.push_back(loop.getBody());
  DependencyProof proof(func.getOperation(), roots, preserved, nullptr,
                        stableReads);
  proof.allowScalarConditionals();
  return proof.check(value);
}

// Equal executed loop domains are needed because the shared synchronization
// schedule has one ordinal per paired consumer. Track the verified early ABI
// program-ID arguments as well as lowered GetBlockIdxOp values. Equality of
// symbolic spans alone is insufficient: translated signed bounds may overflow.
inline bool dependsOnProgramSchedule(Value value, KernelLayout &layout) {
  SmallVector<Value> pending{value};
  llvm::SmallPtrSet<Operation *, 16> seen;
  while (!pending.empty()) {
    Value current = pending.pop_back_val();
    for (unsigned axis = 0; axis < 3; ++axis)
      if (current == layout.programId(axis))
        return true;
    Operation *def = current.getDefiningOp();
    if (!def)
      continue;
    if (isa<GetBlockIdxOp>(def))
      return true;
    if (seen.insert(def).second) {
      llvm::append_range(pending, def->getOperands());
      for (Region &region : def->getRegions())
        region.walk([&](Operation *nested) {
          llvm::append_range(pending, nested->getOperands());
        });
    }
  }
  return false;
}

inline LogicalResult
proveProgramLoopTripSpan(scf::ForOp loop, KernelLayout &layout,
                         std::string &reason,
                         ArrayRef<Operation *> stableReads = {}) {
  // Each valid adjacent peer evaluates its original bounds. If they differ,
  // materialization derives exact i64 trip counts and balances their maximum;
  // no symbolic span, sign or translated-bound equivalence is assumed.
  if (!programAddress(loop.getLowerBound(),
                      loop->getParentOfType<func::FuncOp>(), layout,
                      stableReads, true) ||
      !programAddress(loop.getUpperBound(),
                      loop->getParentOfType<func::FuncOp>(), layout,
                      stableReads, true)) {
    reason = "program_loop_unreproducible_execution_domain";
    return failure();
  }
  return success();
}

// Follow the dimension containing invalid rows, rather than recognizing a
// formula. Linalg indexing maps must preserve that parallel dimension in every
// result; reducing it would mix discarded values into observable outputs.
inline bool hasUnobservableRowPadding(bufferization::ToTensorOp input,
                                      Value liveRows, func::FuncOp func) {
  SmallVector<std::pair<Value, unsigned>> pending{{input.getResult(), 0}}, seen;
  bool reachesStore = false;
  while (!pending.empty()) {
    auto [value, dim] = pending.pop_back_val();
    if (llvm::is_contained(seen, std::make_pair(value, dim)))
      continue;
    seen.emplace_back(value, dim);
    auto sourceType = cast<RankedTensorType>(value.getType());
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (user->getParentOp() != func)
        return false;
      if (auto slice = dyn_cast<tensor::ExtractSliceOp>(user)) {
        if (slice.getSource() != value ||
            slice.getMixedSizes().size() != unsigned(sourceType.getRank()) ||
            slice.getMixedSizes()[dim] != OpFoldResult(liveRows) ||
            llvm::any_of(slice.getStaticOffsets(),
                         [](int64_t x) { return x != 0; }) ||
            llvm::any_of(slice.getStaticStrides(),
                         [](int64_t x) { return x != 1; }) ||
            slice.getResult().use_empty())
          return false;
        for (Operation *sink : slice.getResult().getUsers()) {
          auto store =
              dyn_cast<bufferization::MaterializeInDestinationOp>(sink);
          if (!store || store.getSource() != slice.getResult() ||
              store->getParentOp() != func)
            return false;
        }
        reachesStore = true;
        continue;
      }
      if (!isMemoryEffectFree(user))
        return false;
      if (auto linalg = dyn_cast<linalg::LinalgOp>(user)) {
        if (!linalg.hasPureTensorSemantics())
          return false;
        bool canSpeculate = true;
        user->walk([&](Operation *nested) {
          if (nested != user && !isa<linalg::YieldOp>(nested) &&
              !isSpeculatable(nested))
            canSpeculate = false;
        });
        if (!canSpeculate)
          return false;
        auto maps = linalg.getIndexingMapsArray();
        if (use.getOperandNumber() >= maps.size())
          return false;
        auto loopDim = dyn_cast<AffineDimExpr>(
            maps[use.getOperandNumber()].getResult(dim));
        if (!loopDim || linalg.getIteratorTypesArray()[loopDim.getPosition()] !=
                            utils::IteratorType::parallel)
          return false;
        for (auto result : llvm::enumerate(user->getResults())) {
          auto map = maps[linalg.getNumDpsInputs() + result.index()];
          auto found = llvm::find(map.getResults(), loopDim);
          if (found == map.getResults().end())
            return false;
          pending.emplace_back(result.value(),
                               found - map.getResults().begin());
        }
        continue;
      }
      if (!user->hasTrait<OpTrait::Elementwise>() || user->getNumRegions() ||
          !isSpeculatable(user))
        return false;
      for (Value result : user->getResults()) {
        auto type = dyn_cast<RankedTensorType>(result.getType());
        if (!type || type.getShape() != sourceType.getShape())
          return false;
        pending.emplace_back(result, dim);
      }
    }
  }
  return reachesStore;
}

// Signed min/max cannot exceed these compositional upper bounds. No cast,
// subtraction or multiplication is assumed nonnegative or non-wrapping here.
inline std::optional<int64_t> programExtentUpperBound(OpFoldResult extent) {
  if (auto constant = getConstantIntValue(extent))
    return constant;
  Value value = cast<Value>(extent);
  if (auto op = value.getDefiningOp<arith::MinSIOp>()) {
    auto lhs = programExtentUpperBound(op.getLhs());
    auto rhs = programExtentUpperBound(op.getRhs());
    if (lhs && rhs)
      return std::min(*lhs, *rhs);
    return lhs ? lhs : rhs;
  }
  if (auto op = value.getDefiningOp<arith::MaxSIOp>()) {
    auto lhs = programExtentUpperBound(op.getLhs());
    auto rhs = programExtentUpperBound(op.getRhs());
    if (lhs && rhs)
      return std::max(*lhs, *rhs);
  }
  return std::nullopt;
}

// Dual signed bound proof. Unknown leaves contribute no sign/range facts;
// only explicit min/max compositions and literal constants establish bounds.
inline std::optional<int64_t> programExtentLowerBound(OpFoldResult extent) {
  if (auto constant = getConstantIntValue(extent))
    return constant;
  Value value = cast<Value>(extent);
  // A5 index arithmetic is 64-bit. Sign extension of an i32 (or narrower)
  // integer preserves a proved nonnegative bound; no narrowing cast is used.
  if (auto cast = value.getDefiningOp<arith::IndexCastOp>()) {
    auto source = dyn_cast<IntegerType>(cast.getIn().getType());
    if (source && source.getWidth() <= 32)
      return programExtentLowerBound(cast.getIn());
  }
  if (auto op = value.getDefiningOp<arith::MaxSIOp>()) {
    auto lhs = programExtentLowerBound(op.getLhs());
    auto rhs = programExtentLowerBound(op.getRhs());
    if (lhs && rhs)
      return std::max(*lhs, *rhs);
    return lhs ? lhs : rhs;
  }
  if (auto op = value.getDefiningOp<arith::MinSIOp>()) {
    auto lhs = programExtentLowerBound(op.getLhs());
    auto rhs = programExtentLowerBound(op.getRhs());
    if (lhs && rhs)
      return std::min(*lhs, *rhs);
  }
  return std::nullopt;
}

// Transfers retain the original rectangle. Only its descriptor bounds need
// proving; the original scalar address expressions are cloned unchanged.
inline bool boundedProgramExtent(OpFoldResult extent, int64_t limit,
                                 bool allowComposedClamp = false) {
  if (auto value = getConstantIntValue(extent))
    return *value >= 0 && *value <= limit;
  Value value = cast<Value>(extent);
  if (auto clamp = value.getDefiningOp<arith::MaxSIOp>()) {
    if (isInt(clamp.getRhs(), 0)) {
      auto upper = clamp.getLhs().getDefiningOp<arith::MinSIOp>();
      if (upper && integer(upper.getRhs()) &&
          *integer(upper.getRhs()) <= limit && *integer(upper.getRhs()) >= 0)
        return true;
    }
  }
  if (allowComposedClamp) {
    auto lower = programExtentLowerBound(extent);
    auto upper = programExtentUpperBound(extent);
    if (lower && upper && *lower >= 0 && *upper <= limit)
      return true;
  }
  auto sub = value.getDefiningOp<arith::SubIOp>();
  Value bound = tileExtentBound(value);
  return sub && bound && boundedTileExtent(value, sub.getRhs(), bound, limit);
}

// Prove containment of the original destination rectangle, not a new range
// assumption on its logical program ID. A bounded suffix [offset, end) is
// contained when 0 <= offset <= end <= limit and size is exactly end-offset.
// Keep the original offset/size SSA for materialization and AIV padding.
inline bool zeroProgramOffset(OpFoldResult offset) {
  return programExtentLowerBound(offset) == std::optional<int64_t>(0) &&
         programExtentUpperBound(offset) == std::optional<int64_t>(0);
}

inline bool boundedProgramDestination(OpFoldResult size, OpFoldResult offset,
                                      int64_t limit,
                                      AddressEquivalence &equivalence) {
  if (auto literalOffset = getConstantIntValue(offset))
    if (auto literalSize = getConstantIntValue(size))
      return *literalOffset >= 0 && *literalOffset <= limit &&
             *literalSize >= 0 && *literalSize <= limit - *literalOffset;
  if (zeroProgramOffset(offset) && boundedProgramExtent(size, limit, true))
    return true;
  auto sizeValue = dyn_cast<Value>(size);
  auto offsetValue = dyn_cast<Value>(offset);
  auto difference =
      sizeValue ? sizeValue.getDefiningOp<arith::SubIOp>() : arith::SubIOp();
  if (!difference || !offsetValue ||
      !equivalence.equal(difference.getRhs(), offsetValue))
    return false;
  Value end = difference.getLhs();
  auto lower = programExtentLowerBound(end);
  auto upper = programExtentUpperBound(end);
  auto offsetLower = programExtentLowerBound(offset);
  if (!lower || !upper || !offsetLower || *lower < 0 || *upper > limit ||
      *offsetLower < 0)
    return false;
  // min(x,end) establishes offset<=end without making any claim about x's
  // maximum. The nonnegative offset premise above is independently proved.
  auto minimum = offsetValue.getDefiningOp<arith::MinSIOp>();
  return equivalence.equal(offsetValue, end) ||
         (minimum && (equivalence.equal(minimum.getLhs(), end) ||
                      equivalence.equal(minimum.getRhs(), end)));
}

// A shifted contiguous origin must retain the hardware's 32-byte alignment.
// Dynamic column origins remain unsupported; do not infer alignment from an
// empty transfer, whose intrinsic encoding is a separate hardware obligation.
inline bool alignedProgramDestination(OpFoldResult offset,
                                      unsigned elementBits) {
  if (zeroProgramOffset(offset))
    return true;
  auto literal = getConstantIntValue(offset);
  return literal && *literal >= 0 && *literal % (256 / elementBits) == 0;
}

// A copy can remain an ordinary AIV side input when the L1 DMA cannot express
// its layout. This is selection eligibility, not permission to ignore effects:
// the retained-side-input proof below still checks its storage and every
// writer.
inline StringRef programTransferLayoutFailure(memref::CopyOp copy,
                                              MemRefType tile) {
  auto source = accessView(copy.getSource());
  if (!source)
    return "program_unmodelled_access_dependency";
  auto strides = source.getMixedStrides();
  if (strides.size() != unsigned(tile.getRank()) ||
      getConstantIntValue(strides.back()) != 1)
    return "program_unsupported_transfer_layout";
  // ND delivery rounds the contiguous width to 32 bytes; an interior origin
  // must preserve that alignment. Bounds are proved for selected copies below.
  if (auto target = copy.getTarget().getDefiningOp<memref::SubViewOp>())
    if (!alignedProgramDestination(target.getMixedOffsets().back(),
                                   tile.getElementTypeBitWidth()))
      return "program_unsupported_transfer_alignment";
  return "";
}

inline bool initializesPartialRectangle(Value condition,
                                        ArrayRef<OpFoldResult> sizes,
                                        MemRefType tile,
                                        AddressEquivalence &equivalence) {
  SmallVector<Value> predicates{condition};
  for (unsigned i = 0; i < predicates.size(); ++i)
    if (auto either = predicates[i].getDefiningOp<arith::OrIOp>()) {
      predicates.push_back(either.getLhs());
      predicates.push_back(either.getRhs());
    }
  for (unsigned dim = 0; dim < sizes.size(); ++dim) {
    if (getConstantIntValue(sizes[dim]) == tile.getDimSize(dim))
      continue;
    if (!llvm::any_of(predicates, [&](Value value) {
          auto cmp = value.getDefiningOp<arith::CmpIOp>();
          return cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
                 (isa<Value>(sizes[dim])
                      ? equivalence.equal(cmp.getLhs(), cast<Value>(sizes[dim]))
                      : getConstantIntValue(cmp.getLhs()) ==
                            getConstantIntValue(sizes[dim])) &&
                 isInt(cmp.getRhs(), tile.getDimSize(dim));
        }))
      return false;
  }
  return true;
}

// A loopless program is kept whole: its stores and tensor operations are not
// remapped to input shapes. Selection is restricted by transport/lifetime
// capabilities, not by the identity of its arithmetic operations.
inline std::string analyzeProgramInputs(func::FuncOp func, KernelLayout &layout,
                                        EffectInventory &inventory,
                                        scf::ForOp loop = {}) {
  auto ancestor =
      loop ? dyn_cast<scf::ForOp>(loop->getParentOp()) : scf::ForOp{};
  if ((!loop && !inventory.loops.empty()) ||
      (loop && loop->getParentOp() != func &&
       (!ancestor || ancestor->getParentOp() != func)))
    return "program_unmodelled_memory_dependency";
  if (ancestor) {
    if (!canExposeProgramInnerLoop(ancestor, loop))
      return "program_loop_unpreservable_prefix_storage";
    auto step = getConstantIntValue(ancestor.getStep());
    if (!ancestor.getInductionVar().getType().isInteger(32) || !step ||
        *step <= 0 ||
        !programAddress(ancestor.getLowerBound(), func, layout, {}, true) ||
        !programAddress(ancestor.getUpperBound(), func, layout, {}, true))
      return "program_loop_unreproducible_ancestor_domain";
    // The selected inner stream currently has one uniform domain per row.
    // Empty/inactive rows participate without evaluating their prefix values.
    if (dependsOnProgramSchedule(loop.getLowerBound(), layout) ||
        dependsOnProgramSchedule(loop.getUpperBound(), layout))
      return "program_loop_unproved_uniform_inner_domain";
  }
  auto ordinaryStride =
      func->getAttrOfType<IntegerAttr>("l1_prefetch_ps.ordinary_vector_stride");
  if (loop && (!ordinaryStride || ordinaryStride.getInt() <= 0 ||
               ordinaryStride.getInt() % 2))
    return "program_loop_missing_ordinary_blockify_provenance";
  Operation *payload = loop ? loop.getOperation() : func.getOperation();
  auto inPayload = [&](Operation *op) { return op->getParentOp() == payload; };
  // Only the selected loads move. Nested control, side inputs and stores stay
  // in the original program subtree and retain their execution conditions.
  auto retainedPayload = [&](Operation *op) {
    return op->getParentOp() == func || (loop && func->isAncestor(op));
  };
  if (inventory.stores.empty())
    return "program_missing_completion_store";
  // Read-only scalar inputs may participate in address calculation. Their
  // storage stability is proved against every accounted writer below, and the
  // full effects walk still rejects unknown writes. Only unconditional entry
  // reads may be reproduced: normalizeFlat retains the valid-program guard.
  llvm::SmallPtrSet<Operation *, 16> stableReadProof;
  if (!accountReadOnlyScalars(layout, inventory, stableReadProof))
    return "program_unproved_scalar_read_storage";
  SmallVector<Operation *> stableReads;
  for (auto load : inventory.scalarLoads)
    if (load->getParentOp() == func && stableReadProof.contains(load))
      stableReads.push_back(load);
  auto address = [&](Value value) {
    return loop ? programLoopAddress(value, func, layout, loop, stableReads)
                : programAddress(value, func, layout, stableReads);
  };
  SmallVector<Value> outputs;
  for (auto store : inventory.stores) {
    auto view = accessView(store.getDest());
    if (!view || !retainedPayload(store) || !layout.isPublic(view.getSource()))
      return "program_unmodelled_output_access";
    outputs.push_back(storageRoot(store.getDest()));
  }
  SmallVector<memref::CopyOp> selected;
  SmallVector<MemRefType> inputTiles;
  auto transportTile = [](MemRefType type) -> MemRefType {
    return type.getRank() == 1
               ? MemRefType::get({1, type.getDimSize(0)}, type.getElementType())
               : type;
  };
  bool unsupportedTile = false;
  StringRef unsupportedTransfer;
  for (auto copy : inventory.copies) {
    auto dst = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    auto alloc = (dst ? Value(dst.getSource()) : Value(copy.getTarget()))
                     .getDefiningOp<memref::AllocOp>();
    // A selected source is read-only across the original program. In-place
    // copies retain their original AIV execution and the side-input proof.
    if (loop && llvm::is_contained(outputs, storageRoot(copy.getSource())))
      continue;
    if (!alloc || !inPayload(copy) || alloc.getType().getRank() < 1)
      continue;
    auto type = alloc.getType();
    // Test the existing DMA geometry requirements independently for each
    // allocation. Other copies remain ordinary side inputs, whose storage and
    // effects are checked below. A representative tile is serialization data,
    // not an eligibility template for the other inputs.
    if (!type.getLayout().isIdentity() || type.getMemorySpace() ||
        !validTile(transportTile(type), 1)) {
      unsupportedTile = true;
      continue;
    }
    if (auto reason = programTransferLayoutFailure(copy, type);
        !reason.empty()) {
      if (unsupportedTransfer.empty())
        unsupportedTransfer = reason;
      continue;
    }
    selected.push_back(copy);
  }
  if (selected.empty() && !unsupportedTransfer.empty())
    return unsupportedTransfer.str();
  if (selected.empty())
    return unsupportedTile ? "program_unsupported_selected_tile"
                           : "program_no_readonly_selected_input";
  // deriveAccessRoles validates public roots and orders roles by ABI argument.
  // Give the representative tile the same stable order before deriving it.
  for (auto copy : selected) {
    auto view = accessView(copy.getSource());
    if (!view || !layout.isPublic(view.getSource()))
      return "program_unmodelled_access_dependency";
  }
  llvm::sort(selected, [&](memref::CopyOp a, memref::CopyOp b) {
    return cast<BlockArgument>(accessView(a.getSource()).getSource())
               .getArgNumber() <
           cast<BlockArgument>(accessView(b.getSource()).getSource())
               .getArgNumber();
  });
  for (auto copy : selected) {
    auto dst = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    auto type = cast<MemRefType>(
        (dst ? Value(dst.getSource()) : copy.getTarget()).getType());
    if (!loop && type.getRank() > 2)
      return "program_unproved_inter_program_write_partition";
    inputTiles.push_back(type);
  }
  MemRefType tile = inputTiles.front();
  AccessRoles roles;
  // The singular contract output is representative: collectSelection also
  // chooses the last store. Aliasing and completion account for ALL stores.
  auto reason = deriveAccessRoles(
      func, layout,
      loop ? AccessSchedule::ProgramLoop : AccessSchedule::Program, selected,
      inventory.stores.back(), {}, {}, {}, tile, roles, inputTiles);
  if (!reason.empty())
    return reason;
  llvm::SmallPtrSet<Operation *, 16> accounted;
  SmallVector<Operation *> padding;
  SmallVector<memref::CopyOp> preservePadding;
  AddressEquivalence equivalence;
  if (loop)
    for (scf::ForOp retained : inventory.loops)
      accounted.insert(retained); // The effects walk still visits every body.
  for (auto [id, copy] : llvm::enumerate(selected)) {
    // Per-input geometry: every selected copy is proved against its own
    // allocation type, never against the first selected tile type.
    MemRefType tile = inputTiles[id];
    auto src = copy.getSource().getDefiningOp<memref::SubViewOp>();
    auto dst = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    auto base = accessView(copy.getSource());
    auto alloc = (dst ? Value(dst.getSource()) : Value(copy.getTarget()))
                     .getDefiningOp<memref::AllocOp>();
    if (!base || !inPayload(copy) || base.getStaticSizes() != tile.getShape() ||
        base.getMixedOffsets().size() != 1 ||
        cast<MemRefType>(base.getType()).getElementType() !=
            tile.getElementType())
      return "program_unmodelled_access_dependency";
    // A literal descriptor offset needs no SSA reproduction. Dynamic offsets
    // retain the same execution-domain/address proof; neither spelling implies
    // ownership or allows moving a read across a conflicting write.
    if (auto offset = dyn_cast<Value>(base.getMixedOffsets().front());
        offset && !address(offset))
      return "program_unmodelled_access_dependency";
    auto strides = base.getMixedStrides();
    // Every leading stride participates in the reproduced source descriptor,
    // even though only the penultimate stride is a 2D DMA runtime role.
    for (OpFoldResult stride : strides)
      if (auto value = dyn_cast<Value>(stride); value && !address(value))
        return "program_unmodelled_access_dependency";
    SmallVector<OpFoldResult> sizes;
    bool fullOverwrite = !src && !dst;
    if (fullOverwrite) {
      // Canonicalization removes identity views and redundant initialization.
      // The copy itself initializes every allocated element before the read.
      if (cast<MemRefType>(copy.getSource().getType()).getShape() !=
          tile.getShape())
        return "program_unproved_live_rectangle";
      for (int64_t dim : tile.getShape())
        sizes.push_back(
            IntegerAttr::get(IndexType::get(func.getContext()), dim));
    } else {
      if (!src || !dst)
        return "program_unproved_live_rectangle";
      sizes = src.getMixedSizes();
    }
    SmallVector<int64_t> zeroOffsets(tile.getRank(), 0);
    SmallVector<int64_t> unitStrides(tile.getRank(), 1);
    if (!fullOverwrite &&
        (sizes.size() != unsigned(tile.getRank()) ||
         sizes != dst.getMixedSizes() ||
         src.getStaticOffsets() != ArrayRef<int64_t>(zeroOffsets) ||
         src.getStaticStrides() != ArrayRef<int64_t>(unitStrides) ||
         dst.getStaticStrides() != ArrayRef<int64_t>(unitStrides)))
      return "program_unproved_live_rectangle";
    bool interiorDestination = false;
    for (unsigned dim = 0; dim < sizes.size(); ++dim) {
      OpFoldResult offset = fullOverwrite
                                ? OpFoldResult(IntegerAttr::get(
                                      IndexType::get(func.getContext()), 0))
                                : dst.getMixedOffsets()[dim];
      if (!boundedProgramDestination(sizes[dim], offset, tile.getDimSize(dim),
                                     equivalence))
        return "program_unproved_live_rectangle";
      interiorDestination |= !zeroProgramOffset(offset);
      if (auto value = dyn_cast<Value>(offset); value && !address(value))
        return "program_unmodelled_access_dependency";
    }
    Value live = dyn_cast<Value>(sizes[0]);
    for (OpFoldResult size : sizes)
      if (auto value = dyn_cast<Value>(size))
        if (!address(value))
          return "program_unproved_live_rectangle";
    if (llvm::is_contained(outputs, base.getSource()))
      return "unproved_pointer_overlap";
    bufferization::ToTensorOp tensor;
    scf::IfOp fillGuard;
    linalg::FillOp paddingFill;
    Operation *initialization = nullptr;
    for (Operation *user : alloc->getUsers()) {
      if (auto t = dyn_cast<bufferization::ToTensorOp>(user)) {
        if (tensor)
          return "program_escaping_selected_storage";
        tensor = t;
      } else if (auto fill = dyn_cast<linalg::FillOp>(user)) {
        paddingFill = fill;
        auto guard = dyn_cast<scf::IfOp>(fill->getParentOp());
        if (initialization || fill.getInputs().size() != 1 ||
            fill.getOutputs().size() != 1 || fill.getOutputs().front() != alloc)
          return "program_unproved_padding";
        if (guard) {
          if (!inPayload(guard) || guard.getNumResults() ||
              !guard.getElseRegion().empty() ||
              std::distance(guard.getThenRegion().front().begin(),
                            guard.getThenRegion().front().end()) != 2 ||
              !address(guard.getCondition()))
            return "program_unproved_padding";
          fillGuard = guard;
          initialization = guard;
          accounted.insert(guard);
          accounted.insert(guard.getThenRegion().front().getTerminator());
        } else {
          // A static partial rectangle has an unconditional initialization.
          // Preserve it in the same AIV buffer; no padding value is assumed.
          if (!inPayload(fill))
            return "program_unproved_padding";
          initialization = fill;
        }
        accounted.insert(fill);
      } else if (user != (dst ? dst.getOperation() : copy.getOperation()))
        return "program_escaping_selected_storage";
    }
    if (!tensor || (!initialization && !fullOverwrite))
      return "program_observable_or_unproved_padding";
    if (!inPayload(tensor) || !copy->isBeforeInBlock(tensor))
      return "program_unproved_initialization_order";
    // Removing initialization is safe only when the copy overwrites its live
    // rows before tensor computation reads them. A later fill would also change
    // live values; a tensor read before the copy observes the initialization.
    if (initialization &&
        !initializationPrecedesRead(initialization, copy, tensor))
      return "program_unproved_initialization_order";
    // Preserve initialization when reductions or other users can observe it.
    // Retain the original initialization and valid rectangle. Delivery must
    // preserve its padding; no runtime divisibility premise or assumed pad
    // value replaces that obligation.
    if (!fullOverwrite &&
        (loop || interiorDestination || tile.getRank() > 2 ||
         getConstantIntValue(sizes.back()) !=
             tile.getDimSize(tile.getRank() - 1) ||
         !live || !hasUnobservableRowPadding(tensor, live, func))) {
      if (fillGuard && !initializesPartialRectangle(fillGuard.getCondition(),
                                                    sizes, tile, equivalence))
        return "program_unproved_padding";
      // Computed padding is reconstructed after delivery, using a zero-origin
      // temporary and the original live extent. That path does not transport
      // destination offsets, and without a same-buffer fill materialization
      // may deliver full columns. Do not publish an interior plan it cannot
      // realize; constants and entry padding arguments use the original buffer.
      if (!canInitializePaddingBeforeDelivery(
              paddingFill.getInputs().front()) &&
          llvm::any_of(dst.getMixedOffsets(), [](OpFoldResult offset) {
            return getConstantIntValue(offset) != std::optional<int64_t>(0);
          }))
        return "program_computed_padding_offset_reconstruction_unsupported";
      preservePadding.push_back(copy);
    }
    if (initialization)
      padding.push_back(initialization);
    for (Operation *op :
         {copy.getOperation(), alloc.getOperation(), tensor.getOperation()})
      accounted.insert(op);
  }
  // Unselected readonly copies stay on the vector side. No-alias and distinct
  // output roots prevent prefetch from crossing a write to their GM sources.
  // Their local initialization, copy and tensor view remain in original order.
  for (auto copy : inventory.copies) {
    if (llvm::is_contained(selected, copy))
      continue;
    auto src = accessView(copy.getSource());
    auto dst = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    Value target = dst ? Value(dst.getSource()) : copy.getTarget();
    auto alloc = target.getDefiningOp<memref::AllocOp>();
    auto inProgram = retainedPayload;
    if (!src || !layout.isPublic(src.getSource()) ||
        (!loop && llvm::is_contained(outputs, src.getSource())) || !alloc ||
        (loop ? !inProgram(copy) : copy->getParentOp() != func) ||
        (loop ? !inProgram(alloc) : alloc->getParentOp() != func) ||
        alloc->getBlock() != copy->getBlock())
      return "program_unmodelled_side_input";
    for (Operation *user : alloc->getUsers()) {
      if (user == (dst ? dst.getOperation() : copy.getOperation()))
        continue;
      if (auto tensor = dyn_cast<bufferization::ToTensorOp>(user)) {
        if ((loop ? !inProgram(tensor) : tensor->getParentOp() != func) ||
            tensor->getBlock() != copy->getBlock() ||
            !copy->isBeforeInBlock(tensor))
          return "program_unmodelled_side_input";
        accounted.insert(tensor);
      } else if (auto fill = dyn_cast<linalg::FillOp>(user)) {
        auto guard = dyn_cast<scf::IfOp>(fill->getParentOp());
        if (guard) {
          if ((loop ? !inProgram(guard) : guard->getParentOp() != func) ||
              guard->getBlock() != copy->getBlock() || guard.getNumResults() ||
              !guard.getElseRegion().empty() ||
              std::distance(guard.getThenRegion().front().begin(),
                            guard.getThenRegion().front().end()) != 2 ||
              !guard->isBeforeInBlock(copy))
            return "program_unmodelled_side_input";
          accounted.insert(guard);
        } else if (fill->getBlock() != copy->getBlock() ||
                   !fill->isBeforeInBlock(copy)) {
          return "program_unmodelled_side_input";
        }
        accounted.insert(fill);
      } else
        return "program_unmodelled_side_input";
    }
    accounted.insert(copy);
    accounted.insert(alloc);
  }
  for (auto store : inventory.stores)
    accounted.insert(store);
  if (loop)
    func.walk([&](Operation *op) {
      // Conditional containers stay in their original AIV control flow; the
      // effects walk still checks every operation in both branches.
      if (isa<scf::IfOp>(op))
        accounted.insert(op);
      // Both barrier spellings lower to PIPE_ALL on this original AIV stream:
      // GPUToHFusion -> HFusionToHIVM. This is a local pipeline fence, not
      // a grid synchronization premise. Keep its exact position and execution.
      if (isa<gpu::BarrierOp, hfusion::BarrierOp>(op))
        accounted.insert(op);
    });
  func.walk([&](Operation *op) {
    // AllocTensorOp's contract guarantees a new, nonaliasing local buffer;
    // its optional copy reads a tensor value. Whole-program and loop staging
    // both retain this allocation in the original AIV computation; it is not
    // an early-address root and grants no permission to move tensor work.
    if (isa<bufferization::AllocTensorOp>(op) ||
        (loop && isRetainedReadOnlyTensorInput(op, [&](Value value) {
           Value root = storageRoot(value);
           return layout.isPublic(root) && !llvm::is_contained(outputs, root);
         })))
      accounted.insert(op);
  });
  if (auto reason = accountedEffectsFailure(func, layout, inventory, accounted);
      !reason.empty())
    return ("program_" + reason).str();
  OpBuilder builder(func.getContext());
  AccessSchedule schedule =
      loop ? AccessSchedule::ProgramLoop : AccessSchedule::Program;
  Value loopStep;
  if (loop) {
    if (!loop.getInductionVar().getType().isInteger(32))
      return "program_loop_unsupported_induction_width";
    loopStep = loop.getStep();
    if (!getConstantIntValue(loopStep) || *getConstantIntValue(loopStep) <= 0)
      return "program_loop_unsupported_step";
    std::string domainReason;
    if (failed(
            proveProgramLoopTripSpan(loop, layout, domainReason, stableReads)))
      return domainReason;
  }
  if (failed(publishAcceptedFacts(
          func,
          {schedule,
           roles,
           {},
           {},
           {},
           loopStep,
           loop ? ordinaryStride : IntegerAttr(),
           loop ? builder.getBoolAttr(
                      dependsOnProgramSchedule(loop.getLowerBound(), layout) ||
                      dependsOnProgramSchedule(loop.getUpperBound(), layout))
                : BoolAttr(),
           loop ? builder.getBoolAttr(bool(ancestor)) : BoolAttr()})))
    return "inconsistent_accepted_facts";
  func->setAttr("l1_prefetch_ps.program", builder.getUnitAttr());
  if (loop) {
    func->setAttr("l1_prefetch_ps.program_loop", builder.getUnitAttr());
    loop->setAttr("l1_prefetch_ps.program_loop_loop", builder.getUnitAttr());
    if (ancestor)
      ancestor->setAttr("l1_prefetch_ps.program_loop_ancestor",
                        builder.getUnitAttr());
  }
  for (Operation *load : stableReads)
    load->setAttr("l1_prefetch_ps.stable_read", builder.getUnitAttr());
  for (auto copy : selected) {
    copy->setAttr("l1_prefetch_ps.load", builder.getUnitAttr());
    if (llvm::is_contained(preservePadding, copy))
      copy->setAttr("l1_prefetch_ps.preserve_padding", builder.getUnitAttr());
    auto target = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    Value alloc = target ? Value(target.getSource()) : Value(copy.getTarget());
    auto pointer = accessView(copy.getSource()).getSource();
    unsigned id = llvm::find(roles.inputs, pointer) - roles.inputs.begin();
    builder.setInsertionPointAfter(alloc.getDefiningOp());
    auto mark = builder.create<annotation::MarkOp>(func.getLoc(), alloc);
    mark->setAttr("program_split.selected_input",
                  builder.getI32IntegerAttr(id));
  }
  for (auto guard : padding)
    guard->setAttr("l1_prefetch_ps.padding", builder.getUnitAttr());
  return "";
}
} // namespace mlir::hivm::l1prefetch
#endif
