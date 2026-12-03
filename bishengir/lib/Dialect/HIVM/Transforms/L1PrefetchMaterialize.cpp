//===- L1PrefetchMaterialize.cpp - Ping/pong L1 data path ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "L1PrefetchAnalysisUtils.h"
#include "L1PrefetchDependencies.h"
#include "L1PrefetchLoopDomain.h"
#include "L1PrefetchReservation.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <functional>
#include <limits>

namespace mlir {
#define GEN_PASS_DEF_L1PREFETCHMATERIALIZE
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {
constexpr llvm::StringLiteral kSelectedInput = "program_split.selected_input";
constexpr llvm::StringLiteral kVectorProgram =
    "program_split.whole_program_vector";
constexpr llvm::StringLiteral kPhysicalId = "program_split.physical_id";
constexpr llvm::StringLiteral kLogicalId = "program_split.logical_id";

bool isInside(Operation *ancestor, Operation *op) {
  return ancestor == op || ancestor->isAncestor(op);
}

// Regions capture SSA values without exposing them as operation operands.
// Alias discovery and cloning must follow exactly the same dependency relation.
SmallVector<Value> dependencyInputs(Operation *op) {
  llvm::SetVector<Value> inputs;
  inputs.insert(op->operand_begin(), op->operand_end());
  if (op->getNumRegions())
    getUsedValuesDefinedAbove(op->getRegions(), inputs);
  return SmallVector<Value>(inputs.begin(), inputs.end());
}

FailureOr<Value> cloneDependency(Value value, Operation *vectorScope,
                                 IRMapping &mapping, OpBuilder &builder) {
  if (Value mapped = mapping.lookupOrNull(value))
    return mapped;
  if (isa<BlockArgument>(value))
    return value;
  Operation *def = value.getDefiningOp();
  if (!def || !isInside(vectorScope, def))
    return value;
  // Clone captures before cloning a proven conditional, retaining its regions.
  for (Value operand : dependencyInputs(def)) {
    FailureOr<Value> cloned =
        cloneDependency(operand, vectorScope, mapping, builder);
    if (failed(cloned))
      return failure();
    mapping.map(operand, *cloned);
  }
  Operation *clone = builder.clone(*def, mapping);
  for (auto [oldResult, newResult] :
       llvm::zip(def->getResults(), clone->getResults()))
    mapping.map(oldResult, newResult);
  Value mapped = mapping.lookupOrNull(value);
  if (!mapped)
    return failure();
  return mapped;
}

void markBufferEffects(OpBuilder &builder, Location loc, Value allocation) {
  auto mark = builder.create<annotation::MarkOp>(loc, allocation);
  // These marks reserve the cube-owned L1 banks. Do not retain them in
  // the vector half after SplitMixKernel removes all accesses to those banks.
  mark->setAttr(TCoreTypeAttr::name,
                TCoreTypeAttr::get(builder.getContext(), TCoreType::CUBE));
  mark->setAttr("effects",
                builder.getArrayAttr({builder.getStringAttr("write"),
                                      builder.getStringAttr("read")}));
}

void bindBuffer(OpBuilder &builder, Location loc, Value tensor, Value l1) {
  builder.create<annotation::MarkOp>(
      loc, tensor, ValueRange{l1},
      builder.getArrayAttr(builder.getStringAttr("bind_buffer")));
}

struct L1PrefetchMaterializePass
    : impl::L1PrefetchMaterializeBase<L1PrefetchMaterializePass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (!hacc::utils::isDeviceEntry(func) ||
        !func->hasAttr("program_split.transformed"))
      return;
    auto launch = func->getAttrOfType<DictionaryAttr>("program_split.launch");
    if (!launch) {
      func.emitError("L1 pipeline error: missing transformed launch metadata");
      return signalPassFailure();
    }
    if (failed(verifyL1PrefetchPSRealizationRoles(func, launch)))
      return signalPassFailure();
    unsigned inputs = launch.getAs<DenseI32ArrayAttr>("input_args").size();
    bool independentConsumers = launch.contains("pair_stride");
    bool programLoop = launch.contains("program_loop");
    bool pairedDomains = programLoop && launch.contains("paired_loop_domains");
    bool ancestorDomain = programLoop && launch.contains("ancestor_loop");
    scf::ForOp ancestor;
    Value ancestorLower, ancestorUpper, ancestorStep, ancestorIV;
    SmallVector<annotation::MarkOp> ancestorMarks;
    llvm::DenseMap<int64_t, Value> aliasSources, aliasTargets;
    llvm::DenseMap<Value, Value> prefixAliases;
    scope::ScopeOp vectorScope;
    SmallVector<annotation::MarkOp> selectedMark(inputs);
    SmallVector<memref::AllocOp> selectedAlloc(inputs);
    SmallVector<LoadOp> selectedLoads(inputs);
    SmallVector<memref::SubViewOp> selectedTargets(inputs);
    SmallVector<bufferization::ToTensorOp> selectedTensor(inputs);
    SmallVector<VBrcOp> selectedFill(inputs);
    SmallVector<scf::IfOp> selectedInit(inputs);
    bool invalidSelection = false;
    SmallVector<StoreOp> vectorStores;
    Operation *physicalIdOp = nullptr;
    Operation *logicalIdOp = nullptr;
    Value runtimeHalfGrid;

    func.walk([&](Operation *op) {
      if (auto scope = dyn_cast<scope::ScopeOp>(op);
          scope && scope->hasAttr(kVectorProgram))
        vectorScope = scope;
      if (op->hasAttr("program_split.physical_count") &&
          op->getNumResults() == 1)
        runtimeHalfGrid = op->getResult(0);
      if (op->hasAttr(kPhysicalId))
        physicalIdOp = op;
      if (op->hasAttr(kLogicalId))
        logicalIdOp = op;
      if (ancestorDomain) {
        if (op->hasAttr("program_split.ancestor_loop"))
          ancestor = dyn_cast<scf::ForOp>(op);
        if (auto mark = dyn_cast<annotation::MarkOp>(op)) {
          bool isAnchor = false;
          for (auto [key, slot] :
               llvm::zip(ArrayRef<StringRef>{"program_split.ancestor_lower",
                                             "program_split.ancestor_upper",
                                             "program_split.ancestor_step",
                                             "program_split.ancestor_iv"},
                         ArrayRef<Value *>{&ancestorLower, &ancestorUpper,
                                           &ancestorStep, &ancestorIV})) {
            if (mark->hasAttr(key)) {
              invalidSelection |= bool(*slot);
              *slot = mark.getSrc();
              isAnchor = true;
            }
          }
          for (auto [key, slots] : llvm::zip(
                   ArrayRef<StringRef>{"program_split.ancestor_alias_source",
                                       "program_split.ancestor_alias_target"},
                   ArrayRef<llvm::DenseMap<int64_t, Value> *>{&aliasSources,
                                                              &aliasTargets}))
            if (auto id = mark->getAttrOfType<IntegerAttr>(key)) {
              invalidSelection |= slots->count(id.getInt()) != 0;
              (*slots)[id.getInt()] = mark.getSrc();
              isAnchor = true;
            }
          if (isAnchor)
            ancestorMarks.push_back(mark);
        }
      }
      if (auto mark = dyn_cast<annotation::MarkOp>(op)) {
        if (auto id = mark->getAttrOfType<IntegerAttr>(kSelectedInput)) {
          if (!id.getType().isInteger(32) || id.getInt() < 0 ||
              id.getInt() >= inputs || selectedMark[id.getInt()])
            invalidSelection = true;
          else
            selectedMark[id.getInt()] = mark;
        }
      }
    });

    if (!runtimeHalfGrid || !vectorScope || invalidSelection ||
        llvm::any_of(selectedMark, [](auto mark) { return !mark; }) ||
        !physicalIdOp || !logicalIdOp || physicalIdOp->getNumResults() != 1 ||
        logicalIdOp->getNumResults() != 1) {
      func.emitError("L1 pipeline error: L1 materialization lost the "
                     "whole-program selection");
      return signalPassFailure();
    }

    if (ancestorDomain) {
      if (!ancestor || !ancestorLower || !ancestorUpper || !ancestorStep ||
          !ancestorIV || aliasSources.size() != aliasTargets.size() ||
          pairedDomains ||
          !ancestor.getInductionVar().getType().isInteger(64)) {
        func.emitError(
            "L1 pipeline error: ancestor domain provenance was lost");
        return signalPassFailure();
      }
      for (auto [id, target] : aliasTargets) {
        Value source = aliasSources.lookup(id);
        if (!source || source.getType() != target.getType()) {
          func.emitError("L1 pipeline error: ancestor address alias was lost");
          return signalPassFailure();
        }
        prefixAliases[target] = source;
      }
    }

    for (unsigned id = 0; id < inputs; ++id) {
      selectedAlloc[id] =
          selectedMark[id]
              ? selectedMark[id].getSrc().getDefiningOp<memref::AllocOp>()
              : memref::AllocOp();
      if (!selectedAlloc[id]) {
        func.emitError(
            "L1 pipeline error: selected input is not an allocation");
        return signalPassFailure();
      }
      func.walk([&](LoadOp load) {
        if (l1prefetch::storageRoot(load.getDst()) !=
            selectedAlloc[id].getResult())
          return;
        auto sub = load.getDst().getDefiningOp<memref::SubViewOp>();
        if (sub)
          selectedTargets[id] = sub;
        if (selectedLoads[id]) {
          invalidSelection = true;
          return;
        }
        selectedLoads[id] = load;
      });
      if (invalidSelection || !selectedLoads[id]) {
        func.emitError("program-split selected input has duplicate or "
                       "unsupported loads");
        return signalPassFailure();
      }
      for (Operation *user : selectedAlloc[id].getResult().getUsers()) {
        if (user == selectedLoads[id].getOperation() ||
            (selectedTargets[id] &&
             user == selectedTargets[id].getOperation() &&
             llvm::all_of(selectedTargets[id]->getUsers(), [&](Operation *use) {
               return use == selectedLoads[id].getOperation();
             }))) {
          continue;
        }
        if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(user)) {
          if (selectedTensor[id]) {
            func.emitError(
                "program-split selected input has duplicate tensor views");
            return signalPassFailure();
          }
          selectedTensor[id] = toTensor;
        } else if (auto fill = dyn_cast<VBrcOp>(user)) {
          if (selectedFill[id] || isa<ShapedType>(fill.getSrc().getType()) ||
              fill.getDst() != selectedAlloc[id].getResult()) {
            func.emitError(
                "L1 pipeline error: invalid selected initialization");
            return signalPassFailure();
          }
          selectedFill[id] = fill;
          selectedInit[id] = dyn_cast<scf::IfOp>(fill->getParentOp());
        } else if (user != selectedMark[id].getOperation()) {
          func.emitError("L1 pipeline error: selected input has an unsupported "
                         "direct use");
          return signalPassFailure();
        }
      }
      // An unconditional fill shares the payload guard with the load; that
      // guard is not a separate initialization condition.
      if (selectedFill[id] && selectedLoads[id] &&
          selectedInit[id] == selectedLoads[id]->getParentOp())
        selectedInit[id] = {};
      if (selectedFill[id] &&
          (!selectedLoads[id] ||
           !selectedLoads[id]->hasAttr(kL1PrefetchPreservePadding) ||
           (selectedInit[id] && (selectedInit[id].getNumResults() ||
                                 !selectedInit[id].getElseRegion().empty())))) {
        func.emitError(
            "L1 pipeline error: lost selected padding initialization");
        return signalPassFailure();
      }
      if (!selectedLoads[id] || !selectedTensor[id] ||
          selectedLoads[id]->getParentOfType<scope::ScopeOp>() != vectorScope) {
        func.emitError(
            "L1 pipeline error: selected load or tensor view is missing");
        return signalPassFailure();
      }
    }
    LoadOp selectedLoad = selectedLoads[0];

    auto loop = selectedLoad->getParentOfType<scf::ForOp>();
    auto condition = selectedLoad->getParentOfType<scf::IfOp>();
    Value logicalId = logicalIdOp->getResult(0);
    Value physicalId = physicalIdOp->getResult(0);
    Value programLower, programUpper, programStep, originalIV;
    SmallVector<l1prefetch::ScalarInduction> inductions;
    if (programLoop && loop) {
      programLower = loop.getLowerBound();
      programUpper = loop.getUpperBound();
      programStep = loop.getStep();
      auto invariantProof = l1prefetch::stagingDependencies(
          func, vectorScope, ValueRange{logicalId}, loop,
          {&vectorScope.getRegion().front(), loop.getBody()});
      invariantProof.allowScalarConditionals();
      // Joined prefix scalars are available invariants here. Their original
      // slices are re-proved below before any producer cloning uses the
      // aliases.
      for (auto [alias, source] : prefixAliases)
        invariantProof.reuseDominating(alias);
      inductions = l1prefetch::scalarInductions(loop, invariantProof);
    }
    if (ancestorDomain) {
      if (!loop || loop->getParentOfType<scf::ForOp>() != ancestor) {
        func.emitError(
            "L1 pipeline error: selected loop lost its ancestor domain");
        return signalPassFailure();
      }
      OpBuilder domainBuilder(ancestor);
      Location domainLoc = ancestor.getLoc();
      Value counts[2];
      for (int peer = 0; peer < 2; ++peer) {
        IRMapping mapping;
        Value two =
            domainBuilder.create<arith::ConstantIntOp>(domainLoc, 2, 32);
        Value id =
            domainBuilder.create<arith::MulIOp>(domainLoc, physicalId, two);
        if (peer) {
          Value one =
              domainBuilder.create<arith::ConstantIntOp>(domainLoc, 1, 32);
          id = domainBuilder.create<arith::AddIOp>(domainLoc, id, one);
        }
        Value wideId = domainBuilder.create<arith::ExtSIOp>(
            domainLoc, logicalId.getType(), id);
        mapping.map(logicalId, wideId);
        auto lo =
            cloneDependency(ancestorLower, vectorScope, mapping, domainBuilder);
        auto hi =
            cloneDependency(ancestorUpper, vectorScope, mapping, domainBuilder);
        auto st =
            cloneDependency(ancestorStep, vectorScope, mapping, domainBuilder);
        if (failed(lo) || failed(hi) || failed(st))
          return signalPassFailure();
        auto wide = [&](Value value) -> Value {
          return domainBuilder.create<arith::ExtSIOp>(
              domainLoc, domainBuilder.getI64Type(), value);
        };
        Value span = domainBuilder.create<arith::SubIOp>(domainLoc, wide(*hi),
                                                         wide(*lo));
        Value zero =
            domainBuilder.create<arith::ConstantIntOp>(domainLoc, 0, 64);
        Value positive =
            domainBuilder.create<arith::MaxSIOp>(domainLoc, span, zero);
        counts[peer] = domainBuilder.create<arith::CeilDivSIOp>(
            domainLoc, positive, wide(*st));
      }
      Value common =
          domainBuilder.create<arith::MaxSIOp>(domainLoc, counts[0], counts[1]);
      ancestor.getUpperBoundMutable().assign(common);
    }
    if (pairedDomains) {
      if (!loop) {
        func.emitError("L1 pipeline error: missing paired Program loop");
        return signalPassFailure();
      }
      // All resident peers here are valid logical programs (the launch checks
      // an even grid). Reproduce only proved entry-bound arithmetic. Widen the
      // already evaluated i32 bounds; negative and empty spans remain empty.
      IRRewriter domainBuilder(func.getContext());
      domainBuilder.setInsertionPoint(loop);
      Location domainLoc = loop.getLoc();
      auto tripCount = [&](Value lower, Value upper, Value step) -> Value {
        Value lo = domainBuilder.create<arith::ExtSIOp>(
            domainLoc, domainBuilder.getI64Type(), lower);
        Value hi = domainBuilder.create<arith::ExtSIOp>(
            domainLoc, domainBuilder.getI64Type(), upper);
        Value st = domainBuilder.create<arith::ExtSIOp>(
            domainLoc, domainBuilder.getI64Type(), step);
        Value span = domainBuilder.create<arith::SubIOp>(domainLoc, hi, lo);
        Value zero =
            domainBuilder.create<arith::ConstantIntOp>(domainLoc, 0, 64);
        Value positive =
            domainBuilder.create<arith::MaxSIOp>(domainLoc, span, zero);
        return domainBuilder.create<arith::CeilDivSIOp>(domainLoc, positive,
                                                        st);
      };
      Value counts[2];
      for (int peer = 0; peer < 2; ++peer) {
        IRMapping mapping;
        Value two =
            domainBuilder.create<arith::ConstantIntOp>(domainLoc, 2, 32);
        Value id =
            domainBuilder.create<arith::MulIOp>(domainLoc, physicalId, two);
        if (peer) {
          Value one =
              domainBuilder.create<arith::ConstantIntOp>(domainLoc, 1, 32);
          id = domainBuilder.create<arith::AddIOp>(domainLoc, id, one);
        }
        Value wideId = domainBuilder.create<arith::ExtSIOp>(
            domainLoc, logicalId.getType(), id);
        mapping.map(logicalId, wideId);
        auto lower =
            cloneDependency(programLower, vectorScope, mapping, domainBuilder);
        auto upper =
            cloneDependency(programUpper, vectorScope, mapping, domainBuilder);
        auto step =
            cloneDependency(programStep, vectorScope, mapping, domainBuilder);
        if (failed(lower) || failed(upper) || failed(step)) {
          func.emitError(
              "L1 pipeline error: paired Program bound proof was lost");
          return signalPassFailure();
        }
        counts[peer] = tripCount(*lower, *upper, *step);
      }
      Value common =
          domainBuilder.create<arith::MaxSIOp>(domainLoc, counts[0], counts[1]);
      Value own = tripCount(programLower, programUpper, programStep);
      auto balanced = l1prefetch::balanceProgramLoop(loop, common, own, {},
                                                     inductions, domainBuilder);
      if (failed(balanced)) {
        func.emitError(
            "L1 pipeline error: cannot balance original Program state");
        return signalPassFailure();
      }
      loop = balanced->loop;
      condition = balanced->active;
      originalIV = balanced->originalIV;
      inductions = balanced->scalarInductions;
    }
    Value activeCondition;
    if (condition) {
      activeCondition = condition.getCondition();
    } else if (programLoop && loop) {
      OpBuilder constants(func.getContext());
      constants.setInsertionPointToStart(loop.getBody());
      activeCondition =
          constants.create<arith::ConstantIntOp>(loop.getLoc(), 1, 1);
    }
    Value loopOrdinal;
    if (pairedDomains) {
      loopOrdinal = loop.getInductionVar();
    } else if (programLoop) {
      if (!loop) {
        func.emitError("L1 pipeline error: Program loop lost its row loop");
        return signalPassFailure();
      }
      OpBuilder builder(func.getContext());
      builder.setInsertionPointToStart(loop.getBody());
      Value wideLower = builder.create<arith::ExtSIOp>(
          loop.getLoc(), builder.getI64Type(), loop.getLowerBound());
      Value wideIV = builder.create<arith::ExtSIOp>(
          loop.getLoc(), builder.getI64Type(), loop.getInductionVar());
      Value wideStep = builder.create<arith::ExtSIOp>(
          loop.getLoc(), builder.getI64Type(), loop.getStep());
      Value delta =
          builder.create<arith::SubIOp>(loop.getLoc(), wideIV, wideLower);
      loopOrdinal =
          builder.create<arith::DivSIOp>(loop.getLoc(), delta, wideStep);
    }
    for (unsigned id = 0; id < inputs; ++id) {
      if (!selectedFill[id])
        continue;
      Value pad = selectedFill[id].getSrc();
      auto argument = dyn_cast<BlockArgument>(pad);
      bool entryValue = pad.getDefiningOp<arith::ConstantOp>() ||
                        (argument && argument.getOwner() == &func.front());
      Operation *expectedInitParent =
          condition ? condition.getOperation() : loop.getOperation();
      if (!independentConsumers || !entryValue ||
          (selectedInit[id] &&
           (selectedInit[id]->getParentOp() != expectedInitParent ||
            !selectedInit[id]->isBeforeInBlock(selectedLoads[id]) ||
            std::distance(selectedInit[id].getThenRegion().front().begin(),
                          selectedInit[id].getThenRegion().front().end()) !=
                2)) ||
          (!selectedInit[id] &&
           (selectedFill[id]->getBlock() != selectedLoads[id]->getBlock() ||
            !selectedFill[id]->isBeforeInBlock(selectedLoads[id])))) {
        func.emitError("L1 pipeline error: lost original padding placement");
        return signalPassFailure();
      }
    }
    unsigned stores = 0;
    if (programLoop) {
      vectorScope.walk([&](StoreOp store) {
        vectorStores.push_back(store);
        ++stores;
      });
    } else if (condition) {
      condition.walk([&](StoreOp store) {
        vectorStores.push_back(store);
        ++stores;
      });
    }
    if (!loop || !activeCondition || !stores) {
      func.emitError(
          "L1 pipeline error: requires matched static selected UB tiles");
      return signalPassFailure();
    }

    auto target =
        hacc::utils::getNPUTargetSpec(func->getParentOfType<ModuleOp>());
    // Selected inputs keep their own geometry. Rank-1 vectors travel as a
    // single-row 2D transfer; rank-2 tiles keep their original rows/columns.
    SmallVector<MemRefType> selectedTypes(inputs);
    SmallVector<MemRefType> transferTypes(inputs);
    SmallVector<SmallVector<int64_t>> transferShapes(inputs);
    SmallVector<bool> flat(inputs, false);
    for (unsigned id = 0; id < inputs; ++id) {
      selectedTypes[id] = dyn_cast<MemRefType>(selectedAlloc[id].getType());
      if (!selectedTypes[id] || selectedTypes[id].getRank() < 1 ||
          !selectedTypes[id].hasStaticShape() ||
          selectedTypes[id].getMemorySpace()) {
        func.emitError(
            "L1 pipeline error: requires matched static selected UB tiles");
        return signalPassFailure();
      }
      flat[id] = selectedTypes[id].getRank() == 1;
      transferShapes[id] = SmallVector<int64_t>(selectedTypes[id].getShape());
      if (flat[id])
        transferShapes[id].insert(transferShapes[id].begin(), 1);
      transferTypes[id] = MemRefType::get(transferShapes[id],
                                          selectedTypes[id].getElementType());
      if (!l1prefetch::validTile(transferTypes[id], inputs)) {
        func.emitError(
            "L1 pipeline error: tile violates ND transfer descriptor "
            "bounds or row alignment");
        return signalPassFailure();
      }
    }
    auto reservation = l1prefetch::checkL1Reservation(
        selectedTypes,
        target ? *target : hacc::HACCTargetDeviceSpecInterface());
    if (!reservation.succeeded()) {
      func.emitError("L1 pipeline error: ") << reservation.message;
      return signalPassFailure();
    }
    auto asTransferView = [&](OpBuilder &builder, Value value,
                              unsigned id) -> FailureOr<Value> {
      if (!flat[id])
        return value;
      auto type = cast<MemRefType>(value.getType());
      SmallVector<int64_t> shape{1, type.getDimSize(0)};
      return Value(builder.create<memref::ExpandShapeOp>(
          value.getLoc(), shape, value,
          SmallVector<ReassociationIndices>{{0, 1}}));
    };

    SmallVector<Value> mappedRoots{logicalId, loop.getInductionVar()};
    if (originalIV)
      mappedRoots.push_back(originalIV);
    for (auto induction : inductions)
      mappedRoots.push_back(induction.argument);
    if (loopOrdinal)
      mappedRoots.push_back(loopOrdinal);
    if (ancestorDomain) {
      mappedRoots.push_back(ancestor.getInductionVar());
      mappedRoots.push_back(ancestorIV);
    }
    SmallVector<Value> requiredAliases;
    llvm::SmallDenseSet<Value> visitedAliases;
    std::function<void(Value)> collectAliases = [&](Value value) {
      if (!visitedAliases.insert(value).second)
        return;
      if (Value original = prefixAliases.lookup(value)) {
        collectAliases(original);
        requiredAliases.push_back(value);
        return;
      }
      if (Operation *def = value.getDefiningOp())
        if (isInside(vectorScope, def))
          for (Value operand : dependencyInputs(def))
            collectAliases(operand);
    };
    if (ancestorDomain) {
      for (auto induction : inductions) {
        collectAliases(induction.initial);
        collectAliases(induction.increment);
      }
      for (unsigned id = 0; id < inputs; ++id) {
        collectAliases(selectedLoads[id].getSrc());
        if (selectedTargets[id])
          for (Value operand : selectedTargets[id]->getOperands())
            collectAliases(operand);
        if (selectedInit[id])
          collectAliases(selectedInit[id].getCondition());
      }
      // A prefix join is only a binding. Re-prove its original address slice;
      // the complete prefix (including scalar reads and tensor fills) is never
      // reproduced on AIC. Cloning takes place under the original active row.
      SmallVector<Block *> prefixBlocks{&vectorScope.getRegion().front(),
                                        ancestor.getBody()};
      for (Value alias : requiredAliases) {
        Value source = prefixAliases.lookup(alias);
        if (source.getDefiningOp())
          prefixBlocks.push_back(source.getDefiningOp()->getBlock());
        auto proof = l1prefetch::stagingDependencies(
            func, vectorScope, mappedRoots, loop, prefixBlocks);
        proof.allowScalarConditionals();
        if (!proof.check(source)) {
          func.emitError(
              "L1 pipeline error: ancestor prefix address proof was lost");
          return signalPassFailure();
        }
        mappedRoots.push_back(alias);
      }
    }
    auto dependencies = l1prefetch::stagingDependencies(
        func, vectorScope, mappedRoots, loop,
        {&vectorScope.getRegion().front(), loop.getBody()});
    if (programLoop)
      dependencies.allowScalarConditionals();
    if (!dependencies.check(activeCondition)) {
      func.emitError(
          "L1 pipeline error: cannot clone the selected load address slice");
      return signalPassFailure();
    }
    // A source is cloned only inside the copied payload condition. The loop
    // execution condition is preserved in the prologue and lookahead below.
    SmallVector<Block *> sourceBlocks{&vectorScope.getRegion().front(),
                                      loop.getBody()};
    if (condition)
      sourceBlocks.push_back(&condition.getThenRegion().front());
    if (ancestorDomain)
      sourceBlocks.push_back(ancestor.getBody());
    auto sourceDependencies = l1prefetch::stagingDependencies(
        func, vectorScope, mappedRoots, loop, sourceBlocks);
    if (programLoop)
      sourceDependencies.allowScalarConditionals();
    for (unsigned id = 0; id < inputs; ++id)
      if (selectedLoads[id]->getParentOfType<scf::ForOp>() != loop ||
          selectedLoads[id]->getParentOfType<scf::IfOp>() != condition ||
          selectedLoads[id]->getParentOfType<scf::ForOp>() != loop ||
          !sourceDependencies.check(selectedLoads[id].getSrc())) {
        func.emitError("program-split selected inputs lost their matched "
                       "tile/address contract");
        return signalPassFailure();
      }

    // Selection IDs follow the public ABI, which need not match source order.
    // Insert replacement allocations and delivery before every selected use.
    Operation *firstAllocation = selectedAlloc[0].getOperation();
    Operation *firstLoad = selectedLoads[0].getOperation();
    for (unsigned id = 1; id < inputs; ++id) {
      if (selectedAlloc[id]->getBlock() != firstAllocation->getBlock() ||
          selectedLoads[id]->getBlock() != firstLoad->getBlock()) {
        func.emitError("L1 pipeline error: selected inputs lost their common "
                       "allocation/load block");
        return signalPassFailure();
      }
      if (selectedAlloc[id]->isBeforeInBlock(firstAllocation))
        firstAllocation = selectedAlloc[id].getOperation();
      if (selectedLoads[id]->isBeforeInBlock(firstLoad))
        firstLoad = selectedLoads[id].getOperation();
    }

    IRRewriter rewriter(func.getContext());
    Location loc = selectedLoad.getLoc();
    // The selected load already carries the live input rectangle proved by
    // analysis. Keep the physical allocation. Unobserved columns need no
    // initialization; observable padding instead retains the original fill and
    // bounds delivery to the live rectangle, rounded to a DMA block below.
    SmallVector<SmallVector<OpFoldResult>> liveSizes;
    bool boundedRows = false;
    for (unsigned id = 0; id < inputs; ++id) {
      rewriter.setInsertionPoint(selectedLoads[id]);
      // Padding-producing loads initialize the rest of the destination too;
      // retain those rows. PadNull is the normalized no-padding contract.
      auto padMode = selectedLoads[id].getPadMode();
      SmallVector<OpFoldResult> sizes;
      for (unsigned dim = 0; dim < transferShapes[id].size(); ++dim) {
        OpFoldResult size = rewriter.getIndexAttr(transferShapes[id][dim]);
        bool column = dim + 1 == transferShapes[id].size();
        if ((!flat[id] && !column && padMode &&
             padMode->getPadmode() == PadMode::PadNull) ||
            (column && selectedFill[id]))
          size = memref::getMixedSize(rewriter, loc, selectedLoads[id].getSrc(),
                                      flat[id] ? 0 : dim);
        boundedRows |=
            !column && getConstantIntValue(size) != transferShapes[id][dim];
        sizes.push_back(size);
      }
      liveSizes.push_back(std::move(sizes));
    }

    auto l1Space = AddressSpaceAttr::get(func.getContext(), AddressSpace::L1);
    auto ubSpace = AddressSpaceAttr::get(func.getContext(), AddressSpace::UB);
    SmallVector<MemRefType> l1Types(inputs), ubTypes(inputs);
    for (unsigned id = 0; id < inputs; ++id) {
      l1Types[id] = MemRefType::get(transferShapes[id],
                                    selectedTypes[id].getElementType(),
                                    transferTypes[id].getLayout(), l1Space);
      ubTypes[id] = MemRefType::get(selectedTypes[id].getShape(),
                                    selectedTypes[id].getElementType(),
                                    selectedTypes[id].getLayout(), ubSpace);
    }

    rewriter.setInsertionPoint(vectorScope);
    SmallVector<SmallVector<SmallVector<Value, 2>, 2>, 2> l1Tiles(inputs);
    for (unsigned id = 0; id < inputs; ++id) {
      l1Tiles[id].resize(2);
      for (int stream = 0; stream < 2; ++stream) {
        for (int bank = 0; bank < 2; ++bank) {
          Value tile = rewriter.create<memref::AllocOp>(loc, l1Types[id]);
          markBufferEffects(rewriter, loc, tile);
          l1Tiles[id][stream].push_back(tile);
        }
      }
    }

    rewriter.setInsertionPoint(independentConsumers && condition
                                   ? condition.getOperation()
                                   : firstAllocation);
    SmallVector<memref::AllocOp> ubAlloc(inputs);
    SmallVector<Value> ubCasts(inputs);
    SmallVector<annotation::MarkOp> replacementMark(inputs);
    for (unsigned id = 0; id < inputs; ++id) {
      ubAlloc[id] = rewriter.create<memref::AllocOp>(loc, ubTypes[id]);
      ubAlloc[id]->setAttrs(selectedAlloc[id]->getAttrs());
      replacementMark[id] =
          rewriter.create<annotation::MarkOp>(loc, ubAlloc[id]);
      replacementMark[id]->setAttrs(selectedMark[id]->getAttrs());
      Value ubCast = rewriter.create<memref::MemorySpaceCastOp>(
          loc, selectedTypes[id], ubAlloc[id]);
      ubCasts[id] = ubCast;
      selectedTensor[id]->setOperand(0, ubCast);
    }

    auto mapConsumerIteration = [&](OpBuilder &builder, Value iteration,
                                    Value ordinal, bool stream,
                                    IRMapping &mapping) -> FailureOr<Value> {
      Value logical = physicalId;
      if (programLoop) {
        Value two = builder.create<arith::ConstantIntOp>(loc, 2, 32);
        logical = builder.create<arith::MulIOp>(loc, physicalId, two);
        if (stream) {
          Value one = builder.create<arith::ConstantIntOp>(loc, 1, 32);
          logical = builder.create<arith::AddIOp>(loc, logical, one);
        }
      } else if (stream) {
        logical =
            builder.create<arith::AddIOp>(loc, physicalId, runtimeHalfGrid);
      }
      if (logical.getType() != logicalId.getType())
        logical =
            builder.create<arith::ExtSIOp>(loc, logicalId.getType(), logical);
      mapping.map(logicalId, logical);
      if (!programLoop) {
        mapping.map(loop.getInductionVar(), iteration);
        return iteration;
      }

      if (ancestorDomain) {
        mapping.map(ancestor.getInductionVar(), ancestor.getInductionVar());
        auto lower =
            cloneDependency(ancestorLower, vectorScope, mapping, builder);
        auto step =
            cloneDependency(ancestorStep, vectorScope, mapping, builder);
        if (failed(lower) || failed(step))
          return failure();
        Value lo =
            builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), *lower);
        Value st =
            builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), *step);
        Value offset =
            builder.create<arith::MulIOp>(loc, ancestor.getInductionVar(), st);
        Value iv = builder.create<arith::AddIOp>(loc, lo, offset);
        Value original =
            builder.create<arith::TruncIOp>(loc, ancestorIV.getType(), iv);
        mapping.map(ancestorIV, original);
      }
      FailureOr<Value> lower =
          cloneDependency(programLower, vectorScope, mapping, builder);
      FailureOr<Value> step =
          cloneDependency(programStep, vectorScope, mapping, builder);
      if (!ordinal || failed(lower) || failed(step))
        return failure();
      auto widen = [&](Value value) -> Value {
        if (value.getType().isInteger(64))
          return value;
        return builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), value);
      };
      Value wideOffset =
          builder.create<arith::MulIOp>(loc, ordinal, widen(*step));
      Value wideIteration =
          builder.create<arith::AddIOp>(loc, widen(*lower), wideOffset);
      Value consumerIteration = wideIteration;
      Type originalIVType = pairedDomains ? originalIV.getType()
                                          : loop.getInductionVar().getType();
      if (consumerIteration.getType() != originalIVType)
        consumerIteration =
            builder.create<arith::TruncIOp>(loc, originalIVType, wideIteration);
      if (pairedDomains) {
        mapping.map(loop.getInductionVar(), ordinal);
        mapping.map(originalIV, consumerIteration);
      } else {
        mapping.map(loop.getInductionVar(), consumerIteration);
      }
      return consumerIteration;
    };

    auto mapPrefixAliases = [&](OpBuilder &builder,
                                IRMapping &mapping) -> LogicalResult {
      for (Value alias : requiredAliases) {
        auto original = cloneDependency(prefixAliases.lookup(alias),
                                        vectorScope, mapping, builder);
        if (failed(original))
          return failure();
        mapping.map(alias, *original);
      }
      return success();
    };

    // mapConsumerIteration establishes IDs/IVs needed to decide participation.
    // Recurrence operands may originally execute only in the loop body (e.g.
    // a guarded runtime division). Every caller reconstructs them below its
    // peer's active/domain guard, including prologue and lookahead.
    auto mapScalarInductions = [&](OpBuilder &builder, Value ordinal,
                                   IRMapping &mapping) -> LogicalResult {
      for (auto induction : inductions) {
        auto initial =
            cloneDependency(induction.initial, vectorScope, mapping, builder);
        auto increment =
            cloneDependency(induction.increment, vectorScope, mapping, builder);
        if (failed(initial) || failed(increment))
          return failure();
        Type type = induction.argument.getType();
        unsigned width = cast<IntegerType>(type).getWidth();
        Value count = ordinal;
        if (width < 64)
          count = builder.create<arith::TruncIOp>(loc, type, ordinal);
        else if (width > 64)
          count = builder.create<arith::ExtUIOp>(loc, type, ordinal);
        Value delta = builder.create<arith::MulIOp>(loc, count, *increment);
        Value current =
            induction.subtract
                ? Value(builder.create<arith::SubIOp>(loc, *initial, delta))
                : Value(builder.create<arith::AddIOp>(loc, *initial, delta));
        mapping.map(induction.argument, current);
      }
      return success();
    };

    auto emitPrefetchPair = [&](OpBuilder &builder, Value iteration,
                                Value ordinal, int bank) -> LogicalResult {
      for (int stream = 0; stream < 2; ++stream) {
        IRMapping mapping;
        FailureOr<Value> consumerIteration =
            mapConsumerIteration(builder, iteration, ordinal, stream, mapping);
        if (failed(consumerIteration))
          return failure();

        FailureOr<Value> clonedCondition =
            cloneDependency(activeCondition, vectorScope, mapping, builder);
        if (failed(clonedCondition))
          return failure();
        auto cubeIf = builder.create<scf::IfOp>(loc, *clonedCondition,
                                                /*withElseRegion=*/false);
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(&cubeIf.getThenRegion().front());
        if (programLoop) {
          auto lower =
              cloneDependency(programLower, vectorScope, mapping, builder);
          auto upper =
              cloneDependency(programUpper, vectorScope, mapping, builder);
          auto step =
              cloneDependency(programStep, vectorScope, mapping, builder);
          if (failed(lower) || failed(upper) || failed(step))
            return failure();
          auto wide = [&](Value value) -> Value {
            return builder.create<arith::ExtSIOp>(loc, builder.getI64Type(),
                                                  value);
          };
          Value span =
              builder.create<arith::SubIOp>(loc, wide(*upper), wide(*lower));
          Value offset =
              builder.create<arith::MulIOp>(loc, ordinal, wide(*step));
          Value inDomain = builder.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::slt, offset, span);
          auto inDomainIf = builder.create<scf::IfOp>(loc, inDomain, false);
          builder.setInsertionPointToStart(&inDomainIf.getThenRegion().front());
        }
        if (failed(mapPrefixAliases(builder, mapping)) ||
            failed(mapScalarInductions(builder, ordinal, mapping)))
          return failure();
        for (unsigned id = 0; id < inputs; ++id) {
          FailureOr<Value> source = cloneDependency(
              selectedLoads[id].getSrc(), vectorScope, mapping, builder);
          if (failed(source))
            return failure();
          Value staging =
              builder.create<memref::AllocOp>(loc, transferTypes[id]);
          FailureOr<Value> transferSource =
              asTransferView(builder, *source, id);
          if (failed(transferSource))
            return failure();
          mapping.map(selectedLoads[id].getSrc(), *transferSource);
          mapping.map(selectedAlloc[id].getResult(), staging);
          if (selectedTargets[id]) {
            SmallVector<OpFoldResult> offsets(transferShapes[id].size(),
                                              builder.getIndexAttr(0));
            SmallVector<OpFoldResult> strides(transferShapes[id].size(),
                                              builder.getIndexAttr(1));
            SmallVector<OpFoldResult> sizes;
            for (unsigned dim = 0; dim < transferShapes[id].size(); ++dim)
              sizes.push_back(memref::getMixedSize(builder, loc, staging, dim));
            Value liveStaging = builder.create<memref::SubViewOp>(
                loc, staging, offsets, sizes, strides);
            mapping.map(selectedLoads[id].getDst(), liveStaging);
          }
          auto stagingLoad =
              cast<LoadOp>(builder.clone(*selectedLoads[id], mapping));
          stagingLoad->removeAttr(kL1PrefetchPreservePadding);
          // PadNull copies only the live source rectangle. Keep the full bank
          // allocation/binding, but give the load an equal-shaped destination;
          // canonicalization may make a partial row count statically known.
          auto padMode = stagingLoad.getPadMode();
          if (!flat[id] && padMode &&
              padMode->getPadmode() == PadMode::PadNull) {
            OpBuilder::InsertionGuard insertionGuard(builder);
            builder.setInsertionPoint(stagingLoad);
            SmallVector<OpFoldResult> offsets(transferShapes[id].size(),
                                              builder.getIndexAttr(0));
            SmallVector<OpFoldResult> strides(transferShapes[id].size(),
                                              builder.getIndexAttr(1));
            SmallVector<OpFoldResult> sizes;
            for (unsigned dim = 0; dim < transferShapes[id].size(); ++dim)
              sizes.push_back(memref::getMixedSize(builder, loc,
                                                   stagingLoad.getSrc(), dim));
            Value liveDestination = builder.create<memref::SubViewOp>(
                loc, staging, offsets, sizes, strides);
            stagingLoad.getDstMutable().assign(liveDestination);
          }
          stagingLoad->setAttr(kGroupedL1LoadAttrName, builder.getUnitAttr());
          stagingLoad.setTcoretypeAttr(
              TCoreTypeAttr::get(func.getContext(), TCoreType::CUBE));
          auto tensorType = RankedTensorType::get(
              transferShapes[id], selectedTypes[id].getElementType());
          Value tensor = builder.create<bufferization::ToTensorOp>(
              loc, tensorType, staging, /*restrict=*/true, /*writable=*/true);
          bindBuffer(builder, loc, tensor, l1Tiles[id][stream][bank]);
        }
      }
      return success();
    };

    // Prologue: bank 0 holds iteration zero before either vector subcore
    // enters the persistent loop.
    rewriter.setInsertionPoint(loop);
    auto prologueScope = rewriter.create<scope::ScopeOp>(loc, TypeRange{});
    prologueScope.setNoInline(true);
    prologueScope->setAttr(
        TCoreTypeAttr::name,
        TCoreTypeAttr::get(func.getContext(), TCoreType::CUBE));
    prologueScope->setAttr("program_split.l1_prologue", rewriter.getUnitAttr());
    Block *prologueBody = rewriter.createBlock(&prologueScope.getRegion());
    rewriter.setInsertionPointToStart(prologueBody);
    // Loop-body arithmetic is not executed on a zero-trip source loop. Only
    // a normalization proof (or constant bounds) permits omitting this guard.
    // hasNext already supplies this execution condition for lookahead.
    if (!l1prefetch::isNonemptyTileStream(loop)) {
      Value enters = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::slt, loop.getLowerBound(),
          loop.getUpperBound());
      auto entered = rewriter.create<scf::IfOp>(loc, enters, false);
      rewriter.setInsertionPointToStart(&entered.getThenRegion().front());
    }
    Value prologueOrdinal =
        programLoop ? rewriter.create<arith::ConstantIntOp>(loc, 0, 64)
                    : Value{};
    if (failed(emitPrefetchPair(rewriter, loop.getLowerBound(), prologueOrdinal,
                                0))) {
      func.emitError("L1 pipeline error: failed to clone the L1 prologue");
      return signalPassFailure();
    }
    rewriter.setInsertionPointToEnd(prologueBody);
    rewriter.create<scope::ReturnOp>(loc);

    // The parity calculation is loop-uniform and dominates both the guarded
    // current delivery and the next-iteration prefetch.
    rewriter.setInsertionPoint(condition ? condition.getOperation()
                                         : firstLoad);
    unsigned ordinalWidth = programLoop ? 64 : 32;
    Value two = rewriter.create<arith::ConstantIntOp>(loc, 2, ordinalWidth);
    Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, ordinalWidth);
    Value parity = rewriter.create<arith::RemSIOp>(
        loc, programLoop ? loopOrdinal : loop.getInductionVar(), two);
    Value useBankZero = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq, parity, zero);

    // Keep delivery and opposite-bank prefetch in the same parity branch.
    // Separate parity checks hide their mutual exclusion from GraphSyncSolver
    // and introduce a false same-iteration MTE1 -> MTE2 dependency.
    rewriter.setInsertionPoint(independentConsumers && condition
                                   ? condition.getOperation()
                                   : firstLoad);
    Value nextIteration = loop.getInductionVar();
    if (!programLoop)
      nextIteration = rewriter.create<arith::AddIOp>(
          loc, loop.getInductionVar(), loop.getStep());
    Value hasNext;
    if (!programLoop)
      hasNext = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::slt, nextIteration, loop.getUpperBound());
    Value nextOrdinal;
    if (programLoop) {
      Value step = rewriter.create<arith::ConstantIntOp>(loc, 1, 64);
      nextOrdinal = rewriter.create<arith::AddIOp>(loc, loopOrdinal, step);
    }
    // The original vector fill must complete before the AIC overwrites the live
    // rectangle. Keep its original condition and value; the shared solver sees
    // this write to the very same UB allocation and owns the cross-core fence.
    if (llvm::any_of(selectedFill, [](auto fill) { return bool(fill); })) {
      // The initialization event is pair-wide. Compute the same predicate on
      // AIC and both AIVs, never one consumer's padding predicate on behalf of
      // its peer. Keep each predicate in its original active execution domain.
      Value needsInitialization =
          rewriter.create<arith::ConstantIntOp>(loc, 0, 1);
      for (unsigned stream = 0; stream < 2; ++stream) {
        IRMapping mapping;
        FailureOr<Value> consumerIteration = mapConsumerIteration(
            rewriter, loop.getInductionVar(), loopOrdinal, stream, mapping);
        if (failed(consumerIteration))
          return signalPassFailure();
        auto active =
            cloneDependency(activeCondition, vectorScope, mapping, rewriter);
        if (failed(active))
          return signalPassFailure();
        auto needs = rewriter.create<scf::IfOp>(loc, rewriter.getI1Type(),
                                                *active, true);
        {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(&needs.getThenRegion().front());
          if (failed(mapPrefixAliases(rewriter, mapping)) ||
              failed(mapScalarInductions(rewriter, loopOrdinal, mapping)))
            return signalPassFailure();
          Value partial = rewriter.create<arith::ConstantIntOp>(loc, 0, 1);
          for (unsigned id = 0; id < inputs; ++id) {
            if (!selectedFill[id])
              continue;
            Value predicate;
            if (selectedInit[id]) {
              auto cloned = cloneDependency(selectedInit[id].getCondition(),
                                            vectorScope, mapping, rewriter);
              if (failed(cloned))
                return signalPassFailure();
              predicate = *cloned;
            } else {
              predicate = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
            }
            partial = rewriter.create<arith::OrIOp>(loc, partial, predicate);
          }
          rewriter.create<scf::YieldOp>(loc, partial);
          rewriter.setInsertionPointToStart(&needs.getElseRegion().front());
          Value no = rewriter.create<arith::ConstantIntOp>(loc, 0, 1);
          rewriter.create<scf::YieldOp>(loc, no);
        }
        needsInitialization = rewriter.create<arith::OrIOp>(
            loc, needsInitialization, needs.getResult(0));
      }
      // Carry the common predicate on the existing selected-storage mark.
      // An early nested scf.if would be merged with the per-worker payload by
      // canonicalization, losing the pair-wide execution domain before GSS.
      auto mark = replacementMark.front();
      mark.getValuesMutable().append(needsInitialization);
      SmallVector<Attribute> keys;
      if (auto oldKeys = mark.getKeysAttr())
        llvm::append_range(keys, oldKeys.getValue());
      keys.push_back(rewriter.getStringAttr(kL1PrefetchInitPair));
      mark.setKeysAttr(rewriter.getArrayAttr(keys));
      mark->moveBefore(condition ? condition.getOperation()
                                 : selectedLoad.getOperation());
      // A true wrapper is folded before balancing and would lose its init
      // provenance. In that case annotate the surviving original fill guard.
      scf::IfOp initialize;
      if (!getConstantIntValue(activeCondition).value_or(0)) {
        initialize = rewriter.create<scf::IfOp>(loc, activeCondition, false);
        initialize->setAttr(kL1PrefetchInitGuard, rewriter.getUnitAttr());
      }
      OpBuilder::InsertionGuard insertionGuard(rewriter);
      if (initialize)
        rewriter.setInsertionPointToStart(&initialize.getThenRegion().front());
      IRMapping mapping;
      for (unsigned id = 0; id < inputs; ++id) {
        if (!selectedFill[id])
          continue;
        mapping.map(selectedAlloc[id].getResult(), ubCasts[id]);
        SmallVector<Value, 2> operands{selectedFill[id].getSrc()};
        if (selectedInit[id])
          operands.push_back(selectedInit[id].getCondition());
        for (Value operand : operands) {
          auto cloned =
              cloneDependency(operand, vectorScope, mapping, rewriter);
          if (failed(cloned))
            return signalPassFailure();
          mapping.map(operand, *cloned);
        }
        Operation *initialization = selectedInit[id]
                                        ? selectedInit[id].getOperation()
                                        : selectedFill[id].getOperation();
        Operation *cloned = rewriter.clone(*initialization, mapping);
        if (!initialize && isa<scf::IfOp>(cloned))
          cloned->setAttr(kL1PrefetchInitGuard, rewriter.getUnitAttr());
      }
    }
    auto selectCurrentBank =
        rewriter.create<scf::IfOp>(loc, useBankZero, /*withElseRegion=*/true);
    for (unsigned bank = 0; bank < 2; ++bank) {
      Region &branch = bank == 0 ? selectCurrentBank.getThenRegion()
                                 : selectCurrentBank.getElseRegion();
      rewriter.setInsertionPointToStart(&branch.front());
      {
        // Persistent activation schedules advance monotonically through row
        // tasks. Jagged parity is outside the per-vector active condition, so
        // either consumer can independently require the next tile. Prefetch can
        // share the current-work guard; each stream still checks its next tile.
        // Issue the next input before current UB handoff waits. Only reuse the
        // opposite L1 bank; GraphSync owns its previous-reader dependency.
        // Restore the insertion point so delivery remains after this prefetch.
        OpBuilder::InsertionGuard prefetchGuard(rewriter);
        if (!programLoop) {
          auto prefetchNext = rewriter.create<scf::IfOp>(loc, hasNext, false);
          rewriter.setInsertionPointToStart(
              &prefetchNext.getThenRegion().front());
        }
        if (failed(emitPrefetchPair(rewriter, nextIteration, nextOrdinal,
                                    1 - bank))) {
          func.emitError(
              "L1 pipeline error: failed to clone the next prefetch");
          return signalPassFailure();
        }
      }

      // Keep every input of one consumer together for its UB handoff.
      for (int stream = 0; stream < 2; ++stream) {
        OpBuilder::InsertionGuard deliveryGuard(rewriter);
        // A bounded source has positive row extent only while its original
        // load is active. Guard the payload per consumer; ConsumerSync places
        // handback/readiness outside this guard, including for empty consumers.
        IRMapping mapping;
        if (programLoop || independentConsumers || boundedRows) {
          FailureOr<Value> consumerIteration = mapConsumerIteration(
              rewriter, loop.getInductionVar(), loopOrdinal, stream, mapping);
          if (failed(consumerIteration))
            return signalPassFailure();
        }
        if (independentConsumers || boundedRows) {
          auto active =
              cloneDependency(activeCondition, vectorScope, mapping, rewriter);
          if (failed(active))
            return signalPassFailure();
          auto delivery = rewriter.create<scf::IfOp>(loc, *active, false);
          rewriter.setInsertionPointToStart(&delivery.getThenRegion().front());
        }
        if (failed(mapPrefixAliases(rewriter, mapping)) ||
            failed(mapScalarInductions(rewriter, loopOrdinal, mapping)))
          return signalPassFailure();
        for (unsigned id = 0; id < inputs; ++id) {
          Value source = l1Tiles[id][stream][bank];
          auto transferTarget =
              asTransferView(rewriter, ubAlloc[id].getResult(), id);
          if (failed(transferTarget))
            return signalPassFailure();
          Value target = *transferTarget;
          SmallVector<OpFoldResult> targetOffsets;
          if (auto originalTarget = selectedTargets[id]) {
            for (OpFoldResult offset : originalTarget.getMixedOffsets()) {
              if (auto value = dyn_cast<Value>(offset)) {
                auto cloned =
                    cloneDependency(value, vectorScope, mapping, rewriter);
                if (failed(cloned))
                  return signalPassFailure();
                offset = *cloned;
              }
              targetOffsets.push_back(offset);
            }
          }
          if (flat[id] && !targetOffsets.empty())
            targetOffsets.insert(targetOffsets.begin(),
                                 rewriter.getIndexAttr(0));
          SmallVector<OpFoldResult> sizes(liveSizes[id]);
          bool bounded = llvm::any_of(llvm::enumerate(sizes), [&](auto entry) {
            return getConstantIntValue(entry.value()) !=
                   transferShapes[id][entry.index()];
          });
          if (bounded || selectedTargets[id]) {
            for (OpFoldResult &size : sizes) {
              if (auto value = dyn_cast<Value>(size)) {
                auto cloned =
                    cloneDependency(value, vectorScope, mapping, rewriter);
                if (failed(cloned))
                  return signalPassFailure();
                size = *cloned;
              }
            }
            if (selectedFill[id]) {
              // The ND helper encodes length and gaps in 32-byte units. Round
              // only the final contiguous dimension. Leading dimensions keep
              // their original live extents and physical allocation strides.
              Value width =
                  getValueOrCreateConstantIndexOp(rewriter, loc, sizes.back());
              Value unit = rewriter.create<arith::ConstantIndexOp>(
                  loc, 256 / selectedTypes[id].getElementTypeBitWidth());
              sizes.back() =
                  rewriter
                      .create<arith::MulIOp>(
                          loc,
                          rewriter.create<arith::CeilDivUIOp>(loc, width, unit),
                          unit)
                      .getResult();
            }
            SmallVector<OpFoldResult> offsets(sizes.size(),
                                              rewriter.getIndexAttr(0));
            SmallVector<OpFoldResult> strides(sizes.size(),
                                              rewriter.getIndexAttr(1));
            source = rewriter.create<memref::SubViewOp>(loc, source, offsets,
                                                        sizes, strides);
            if (targetOffsets.empty())
              targetOffsets = offsets;
            target = rewriter.create<memref::SubViewOp>(
                loc, target, targetOffsets, sizes, strides);
          }
          auto copy =
              rewriter.create<L12UBOp>(loc, TypeRange{}, source, target);
          copy.setSubBlockidAttr(rewriter.getBoolAttr(stream != 0));
        }
      }
    }

    // ND DMA writes whole 32-byte blocks. Repair only a rounded-up tail when
    // the original live width is unaligned; aligned widths execute no repair.
    // The original full initialization already supplies all untouched padding.
    for (unsigned id = 0; id < inputs; ++id) {
      if (!selectedFill[id])
        continue;
      rewriter.setInsertionPoint(selectedLoads[id]);
      Value cols =
          getValueOrCreateConstantIndexOp(rewriter, loc, liveSizes[id].back());
      Value unit = rewriter.create<arith::ConstantIndexOp>(
          loc, 256 / selectedTypes[id].getElementTypeBitWidth());
      Value rounded = rewriter.create<arith::MulIOp>(
          loc, rewriter.create<arith::CeilDivUIOp>(loc, cols, unit), unit);
      Value tail = rewriter.create<arith::SubIOp>(loc, rounded, cols);
      Value zeroIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value needsRepair = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ne, tail, zeroIndex);
      auto repair = rewriter.create<scf::IfOp>(loc, needsRepair, false);
      rewriter.setInsertionPointToStart(&repair.getThenRegion().front());
      SmallVector<OpFoldResult> offsets;
      if (auto originalTarget = selectedTargets[id])
        llvm::append_range(offsets, originalTarget.getMixedOffsets());
      else
        offsets.assign(selectedTypes[id].getRank(), rewriter.getIndexAttr(0));
      Value targetColumn =
          getValueOrCreateConstantIndexOp(rewriter, loc, offsets.back());
      offsets.back() =
          rewriter.create<arith::AddIOp>(loc, targetColumn, cols).getResult();
      SmallVector<OpFoldResult> sizes(liveSizes[id]);
      if (flat[id])
        sizes.erase(sizes.begin());
      SmallVector<OpFoldResult> strides(selectedTypes[id].getRank(),
                                        rewriter.getIndexAttr(1));
      sizes.back() = tail;
      Value dst = rewriter.create<memref::SubViewOp>(loc, ubCasts[id], offsets,
                                                     sizes, strides);
      rewriter.create<VBrcOp>(loc, TypeRange{}, selectedFill[id].getSrc(), dst);
      rewriter.eraseOp(selectedInit[id] ? selectedInit[id].getOperation()
                                        : selectedFill[id].getOperation());
    }

    // Nested analysis proves for each input that only the valid output
    // rectangle observes its tensor, through same-shape floating-point
    // elementwise math. Unused L1/UB lanes therefore need no zero fill or
    // vector mask. Keep the original arithmetic untouched, including on
    // full-tile launches.

    // Keep the existing final-reader lifetime facts. The shared solver resolves
    // the physical readers (including output reuse) before the next overwrite;
    // the current-iteration initialization dependency is additional to this.
    for (unsigned id = 0; id < inputs; ++id)
      replacementMark[id]->setAttr(kSyncMemoryReadId,
                                   rewriter.getI32IntegerAttr(id));
    SmallVector<int32_t> readIds;
    for (unsigned id = 0; id < inputs; ++id)
      readIds.push_back(id);
    for (auto store : vectorStores)
      store->setAttr(kSyncMemoryReadIds,
                     rewriter.getDenseI32ArrayAttr(readIds));

    for (unsigned id = 0; id < inputs; ++id) {
      rewriter.eraseOp(selectedLoads[id]);
      if (selectedTargets[id]) {
        if (!selectedTargets[id].use_empty()) {
          func.emitError("L1 pipeline error: obsolete selected destination "
                         "view remains live");
          return signalPassFailure();
        }
        rewriter.eraseOp(selectedTargets[id]);
      }
      rewriter.eraseOp(selectedMark[id]);
      rewriter.eraseOp(selectedAlloc[id]);
    }

    // CrossCoreGSS must see both sides in one persistent loop. Resolve the
    // temporary scopes while preserving the per-operation core ownership.
    auto inlineScope = [&](scope::ScopeOp scope) {
      Block &body = scope.getRegion().front();
      for (Operation &op : llvm::make_early_inc_range(
               llvm::make_range(body.begin(), std::prev(body.end()))))
        op.moveBefore(scope);
      rewriter.eraseOp(scope);
    };
    for (auto mark : ancestorMarks)
      rewriter.eraseOp(mark);
    if (ancestor)
      ancestor->removeAttr("program_split.ancestor_loop");
    loop->removeAttr(l1prefetch::kNonemptyTileStream);
    func.walk(
        [&](Operation *op) { op->removeAttr("program_split.stable_read"); });
    inlineScope(prologueScope);
    inlineScope(vectorScope);
  }
};
} // namespace

std::unique_ptr<Pass> mlir::hivm::createL1PrefetchMaterializePass() {
  return std::make_unique<L1PrefetchMaterializePass>();
}
