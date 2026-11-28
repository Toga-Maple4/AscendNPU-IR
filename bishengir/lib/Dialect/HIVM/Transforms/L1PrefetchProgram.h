// Whole-program staging proofs. Computation and output addressing stay intact.
#ifndef BISHENGIR_L1PREFETCH_PROGRAM_H
#define BISHENGIR_L1PREFETCH_PROGRAM_H

#include "L1PrefetchAddress.h"
#include "L1PrefetchDependencies.h"
#include "L1PrefetchFacts.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

namespace mlir::hivm::l1prefetch {

// The AIC may reproduce scalar address calculations, but never tensor
// computation or a value read from memory. Original arithmetic is unchanged.
inline bool programAddress(Value value, func::FuncOp func,
                           KernelLayout &layout) {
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
  DependencyProof proof(func, roots, {&func.getBody().front()});
  return proof.check(value);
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

// Transfers retain the original rectangle. Only its descriptor bounds need
// proving; the original scalar address expressions are cloned unchanged.
inline bool boundedProgramExtent(OpFoldResult extent, int64_t limit) {
  if (auto value = getConstantIntValue(extent))
    return *value >= 0 && *value <= limit;
  Value value = cast<Value>(extent);
  if (auto clamp = value.getDefiningOp<arith::MaxSIOp>()) {
    if (!isInt(clamp.getRhs(), 0))
      return false;
    auto upper = clamp.getLhs().getDefiningOp<arith::MinSIOp>();
    if (upper && integer(upper.getRhs()) && *integer(upper.getRhs()) <= limit &&
        *integer(upper.getRhs()) >= 0)
      return true;
  }
  auto sub = value.getDefiningOp<arith::SubIOp>();
  Value bound = tileExtentBound(value);
  return sub && bound && boundedTileExtent(value, sub.getRhs(), bound, limit);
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
                                        EffectInventory &inventory) {
  if (!inventory.loops.empty() || !inventory.metadataLoads.empty())
    return "program_unmodelled_memory_dependency";
  if (inventory.stores.empty())
    return "program_missing_completion_store";
  SmallVector<Value> outputs;
  for (auto store : inventory.stores) {
    auto view = accessView(store.getDest());
    if (!view || store->getParentOp() != func ||
        !layout.isPublic(view.getSource()))
      return "program_unmodelled_output_access";
    outputs.push_back(view.getSource());
  }
  SmallVector<memref::CopyOp> selected;
  MemRefType tile;
  for (auto copy : inventory.copies) {
    auto dst = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    auto alloc = (dst ? Value(dst.getSource()) : Value(copy.getTarget()))
                     .getDefiningOp<memref::AllocOp>();
    if (!alloc || alloc.getType().getRank() != 2)
      continue;
    if (!tile)
      tile = alloc.getType();
    if (alloc.getType() == tile)
      selected.push_back(copy);
  }
  if (!validTile(tile, selected.size()))
    return "program_unsupported_selected_tile";
  AccessRoles roles;
  // The singular contract output is representative: collectSelection also
  // chooses the last store. Aliasing and completion account for ALL stores.
  auto reason =
      deriveAccessRoles(func, layout, AccessSchedule::Program, selected,
                        inventory.stores.back(), {}, {}, {}, tile, roles);
  if (!reason.empty())
    return reason;
  llvm::SmallPtrSet<Operation *, 16> accounted;
  SmallVector<Operation *> padding;
  SmallVector<memref::CopyOp> preservePadding;
  AddressEquivalence equivalence;
  for (auto copy : selected) {
    auto src = copy.getSource().getDefiningOp<memref::SubViewOp>();
    auto dst = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    auto base = accessView(copy.getSource());
    auto alloc = (dst ? Value(dst.getSource()) : Value(copy.getTarget()))
                     .getDefiningOp<memref::AllocOp>();
    if (!base || copy->getParentOp() != func ||
        base.getStaticSizes() != tile.getShape() ||
        base.getOffsets().size() != 1 ||
        !programAddress(base.getOffsets().front(), func, layout) ||
        cast<MemRefType>(base.getType()).getElementType() !=
            tile.getElementType())
      return "program_unmodelled_access_dependency";
    auto strides = base.getMixedStrides();
    if (strides.size() != 2 || getConstantIntValue(strides[1]) != 1)
      return "program_unsupported_transfer_layout";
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
    if (!fullOverwrite &&
        (sizes.size() != 2 || sizes != dst.getMixedSizes() ||
         !boundedProgramExtent(sizes[0], tile.getDimSize(0)) ||
         !boundedProgramExtent(sizes[1], tile.getDimSize(1)) ||
         src.getStaticOffsets() != ArrayRef<int64_t>{0, 0} ||
         dst.getStaticOffsets() != ArrayRef<int64_t>{0, 0} ||
         src.getStaticStrides() != ArrayRef<int64_t>{1, 1} ||
         dst.getStaticStrides() != ArrayRef<int64_t>{1, 1}))
      return "program_unproved_live_rectangle";
    Value live = dyn_cast<Value>(sizes[0]);
    for (OpFoldResult size : sizes)
      if (auto value = dyn_cast<Value>(size))
        if (!programAddress(value, func, layout))
          return "program_unproved_live_rectangle";
    if (llvm::is_contained(outputs, base.getSource()))
      return "unproved_pointer_overlap";
    bufferization::ToTensorOp tensor;
    scf::IfOp fillGuard;
    Operation *initialization = nullptr;
    for (Operation *user : alloc->getUsers()) {
      if (auto t = dyn_cast<bufferization::ToTensorOp>(user)) {
        if (tensor)
          return "program_escaping_selected_storage";
        tensor = t;
      } else if (auto fill = dyn_cast<linalg::FillOp>(user)) {
        auto guard = dyn_cast<scf::IfOp>(fill->getParentOp());
        if (initialization || fill.getInputs().size() != 1 ||
            fill.getOutputs().size() != 1 || fill.getOutputs().front() != alloc)
          return "program_unproved_padding";
        if (guard) {
          if (guard->getParentOp() != func || guard.getNumResults() ||
              !guard.getElseRegion().empty() ||
              std::distance(guard.getThenRegion().front().begin(),
                            guard.getThenRegion().front().end()) != 2 ||
              !programAddress(guard.getCondition(), func, layout))
            return "program_unproved_padding";
          fillGuard = guard;
          initialization = guard;
          accounted.insert(guard);
          accounted.insert(guard.getThenRegion().front().getTerminator());
        } else {
          // A static partial rectangle has an unconditional initialization.
          // Preserve it in the same AIV buffer; no padding value is assumed.
          if (fill->getParentOp() != func)
            return "program_unproved_padding";
          initialization = fill;
        }
        accounted.insert(fill);
      } else if (user != (dst ? dst.getOperation() : copy.getOperation()))
        return "program_escaping_selected_storage";
    }
    if (!tensor || (!initialization && !fullOverwrite))
      return "program_observable_or_unproved_padding";
    if (tensor->getParentOp() != func || !copy->isBeforeInBlock(tensor))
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
        (getConstantIntValue(sizes[1]) != tile.getDimSize(1) || !live ||
         !hasUnobservableRowPadding(tensor, live, func))) {
      if (fillGuard && !initializesPartialRectangle(fillGuard.getCondition(),
                                                    sizes, tile, equivalence))
        return "program_unproved_padding";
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
    auto alloc = dst ? dst.getSource().getDefiningOp<memref::AllocOp>()
                     : memref::AllocOp();
    if (!src || !layout.isPublic(src.getSource()) ||
        llvm::is_contained(outputs, src.getSource()) || !alloc ||
        copy->getParentOp() != func || alloc->getParentOp() != func)
      return "program_unmodelled_side_input";
    for (Operation *user : alloc->getUsers()) {
      if (user == dst.getOperation())
        continue;
      if (auto tensor = dyn_cast<bufferization::ToTensorOp>(user)) {
        if (tensor->getParentOp() != func || !copy->isBeforeInBlock(tensor))
          return "program_unmodelled_side_input";
        accounted.insert(tensor);
      } else if (auto fill = dyn_cast<linalg::FillOp>(user)) {
        auto guard = dyn_cast<scf::IfOp>(fill->getParentOp());
        if (!guard || guard->getParentOp() != func || guard.getNumResults() ||
            !guard.getElseRegion().empty() ||
            std::distance(guard.getThenRegion().front().begin(),
                          guard.getThenRegion().front().end()) != 2 ||
            !guard->isBeforeInBlock(copy))
          return "program_unmodelled_side_input";
        accounted.insert(fill);
        accounted.insert(guard);
      } else
        return "program_unmodelled_side_input";
    }
    accounted.insert(copy);
    accounted.insert(alloc);
  }
  for (auto store : inventory.stores)
    accounted.insert(store);
  if (!hasOnlyAccountedEffects(func, accounted))
    return "program_unmodelled_memory_dependency";
  OpBuilder builder(func.getContext());
  if (failed(publishAcceptedFacts(
          func, {AccessSchedule::Program, roles, {}, {}, {}})))
    return "inconsistent_accepted_facts";
  func->setAttr("l1_prefetch_ps.program", builder.getUnitAttr());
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
