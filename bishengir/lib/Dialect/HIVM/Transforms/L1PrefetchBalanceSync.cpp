//===- L1PrefetchBalanceSync.cpp - Balance split L1 sync ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/L1PrefetchInterface.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
#define GEN_PASS_DEF_L1PREFETCHBALANCESYNC
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

bool containsSelectedOperation(scf::IfOp ifOp, TFuncCoreType coreType) {
  bool found = false;
  ifOp.getThenRegion().walk([&](Operation *op) {
    if (coreType == TFuncCoreType::AIC && isa<L12UBOp>(op))
      found = true;
    if (coreType == TFuncCoreType::AIV && isa<StoreOp>(op) &&
        (op->hasAttr("hivm.sync_memory_read_id") ||
         op->hasAttr("hivm.sync_memory_read_ids")))
      found = true;
  });
  return found;
}

bool containsSelectedAllocation(scf::IfOp ifOp) {
  bool found = false;
  ifOp.getThenRegion().walk([&](annotation::MarkOp mark) {
    if (mark->hasAttr("hivm.sync_memory_read_id"))
      found = true;
  });
  return found;
}

bool isSyncOnly(scf::IfOp ifOp) {
  bool sawSync = false;
  for (Operation &op : ifOp.getThenRegion().front().without_terminator()) {
    if (!isa<SyncBlockSetOp, SyncBlockWaitOp>(op))
      return false;
    sawSync = true;
  }
  return sawSync && (!ifOp.elseBlock() ||
                     ifOp.getElseRegion().front().without_terminator().empty());
}

// Balancing widens each initialization dependency to the same pair predicate.
// Distinct input guards may have reused one solver event sequentially;
// widening must not turn that binary event into several outstanding
// publications. The init provenance proves these are current-iteration fills,
// not loop-carried storage releases. Retain the last publication (after every
// fill) and the first wait (before every delivery), using the allocated event.
LogicalResult coalesceInitializationEndpoints(func::FuncOp func) {
  struct Endpoint {
    Operation *operation;
    scf::IfOp guard;
    DictionaryAttr identity;
  };
  SmallVector<Endpoint> endpoints;
  func.walk([&](Operation *op) {
    if (!op->hasAttr(kL1PrefetchInitDependency) ||
        !isa<SyncBlockSetOp, SyncBlockWaitOp>(op) || op->getNumOperands())
      return;
    auto guard = dyn_cast<scf::IfOp>(op->getParentOp());
    if (!guard || !guard->hasAttr(kL1PrefetchInitDependency) ||
        !isa<scf::ForOp>(guard->getParentOp()) || guard.elseBlock() ||
        guard.getNumResults() ||
        std::distance(guard.getThenRegion().front().begin(),
                      guard.getThenRegion().front().end()) != 2)
      return;
    NamedAttrList identity(op->getAttrs());
    identity.erase(kL1PrefetchInitDependency);
    endpoints.push_back({op, guard, identity.getDictionary(func.getContext())});
  });
  SmallVector<Operation *> erase;
  SmallVector<bool> visited(endpoints.size(), false);
  for (unsigned i = 0; i < endpoints.size(); ++i) {
    if (visited[i])
      continue;
    auto &first = endpoints[i];
    SmallVector<unsigned> group;
    for (unsigned j = i; j < endpoints.size(); ++j) {
      auto &other = endpoints[j];
      if (first.operation->getName() == other.operation->getName() &&
          first.identity == other.identity &&
          first.guard->getBlock() == other.guard->getBlock() &&
          first.guard.getCondition() == other.guard.getCondition()) {
        group.push_back(j);
        visited[j] = true;
      }
    }
    if (group.size() < 2)
      continue;
    // The event must belong exclusively to this initialization group in this
    // resident loop. A matching event used for any other dependency is not
    // redundant merely because its numeric flag is the same.
    bool exclusive = true;
    auto loop = cast<scf::ForOp>(first.guard->getParentOp());
    loop.walk([&](Operation *op) {
      if (op->getName() != first.operation->getName())
        return;
      // Incidental annotations cannot make another use of this hardware
      // channel distinct. A dynamic flag on the same channel is also unproved.
      for (StringRef name : {"tcore_type", "tpipe", "pipe", "tsync_instr_mode"})
        if (op->getAttr(name) != first.operation->getAttr(name))
          return;
      Attribute flag = op->getAttr("static_flag_id");
      if (flag && flag != first.operation->getAttr("static_flag_id"))
        return;
      exclusive &= llvm::any_of(group, [&](unsigned index) {
        return endpoints[index].operation == op;
      });
    });
    if (!exclusive)
      return loop.emitError(
          "L1 initialization event also names another dependency");
    unsigned keep = group.front();
    bool publication = isa<SyncBlockSetOp>(first.operation);
    for (unsigned index : group)
      if (publication
              ? endpoints[keep].guard->isBeforeInBlock(endpoints[index].guard)
              : endpoints[index].guard->isBeforeInBlock(endpoints[keep].guard))
        keep = index;
    for (unsigned index : group)
      if (index != keep)
        erase.push_back(endpoints[index].guard);
  }
  // Validate all groups before deleting either endpoint's wrapper.
  for (Operation *guard : erase)
    guard->erase();
  return success();
}

struct L1PrefetchBalanceSyncPass
    : impl::L1PrefetchBalanceSyncBase<L1PrefetchBalanceSyncPass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (!func->hasAttr("program_split.transformed"))
      return;
    auto coreType = queryFuncCoreType(func);
    if (!coreType || (coreType.value() != TFuncCoreType::AIC &&
                      coreType.value() != TFuncCoreType::AIV))
      return;

    // Initialization has no delivery in its body: it contains the original
    // conditional AIV fills only. Keep endpoints outside each worker's payload
    // predicate. A producer-supplied pair predicate may skip the fence only
    // when neither active consumer needs initialization; both AIVs and the AIC
    // use that same predicate. Without it, retain unconditional participation.
    func.walk([&](scf::IfOp guard) {
      if (!guard->hasAttr(kL1PrefetchInitGuard))
        return;
      Value pairCondition;
      if (auto loop = guard->getParentOfType<scf::ForOp>())
        for (auto mark : loop.getBody()->getOps<annotation::MarkOp>())
          if (mark.getKeysAttr())
            if (auto value = mark.getDynamicAttrValue(kL1PrefetchInitPair))
              pairCondition = value;
      SmallVector<Operation *> waits, sets;
      guard.walk([&](Operation *op) {
        if (isa<SyncBlockWaitOp>(op))
          waits.push_back(op);
        if (isa<SyncBlockSetOp>(op))
          sets.push_back(op);
      });
      auto moveEndpoint = [&](Operation *op, Operation *anchor, bool before) {
        op->setAttr(kL1PrefetchInitDependency,
                    UnitAttr::get(func.getContext()));
        if (!pairCondition) {
          if (before)
            op->moveBefore(anchor);
          else
            op->moveAfter(anchor);
          return op;
        }
        OpBuilder builder(anchor);
        if (!before)
          builder.setInsertionPointAfter(anchor);
        auto paired =
            builder.create<scf::IfOp>(guard.getLoc(), pairCondition, false);
        paired->setAttr(kL1PrefetchInitDependency, builder.getUnitAttr());
        op->moveBefore(paired.getThenRegion().front().getTerminator());
        return paired.getOperation();
      };
      for (Operation *wait : waits)
        moveEndpoint(wait, guard, true);
      Operation *after = guard;
      for (Operation *set : sets)
        after = moveEndpoint(set, after, false);
    });

    if (failed(coalesceInitializationEndpoints(func)))
      return signalPassFailure();

    SmallVector<scf::IfOp> syncIfs;
    func.walk([&](scf::IfOp ifOp) {
      // After anchor cleanup an empty core's work guard may contain only
      // events. It is its own boundary, not a sibling of earlier payload.
      if (!ifOp->hasAttr(kL1PrefetchSyncGuard) &&
          !ifOp->hasAttr(kL1PrefetchInitGuard) &&
          !ifOp->hasAttr(kL1PrefetchInitDependency) && isSyncOnly(ifOp))
        syncIfs.push_back(ifOp);
    });

    for (scf::IfOp syncIf : syncIfs) {
      scf::IfOp workIf;
      for (Operation *prev = syncIf->getPrevNode(); prev;
           prev = prev->getPrevNode()) {
        auto candidate = dyn_cast<scf::IfOp>(prev);
        if (candidate &&
            containsSelectedOperation(candidate, coreType.value())) {
          workIf = candidate;
          break;
        }
      }
      if (!workIf) {
        syncIf.emitError("program-split L1 sync lost its guarded work");
        return signalPassFailure();
      }

      // Preserve every solver dependency. Static event IDs can be reused and
      // do not identify a protocol. Redundancy must be proved in the shared
      // solver before splitting the participating cores, never inferred here.
      SmallVector<Operation *> waits;
      SmallVector<Operation *> sets;
      for (Operation &op :
           syncIf.getThenRegion().front().without_terminator()) {
        if (isa<SyncBlockWaitOp>(op))
          waits.push_back(&op);
        else
          sets.push_back(&op);
      }
      Operation *waitAnchor = workIf;
      if (coreType.value() == TFuncCoreType::AIV) {
        for (Operation *prev = workIf->getPrevNode(); prev;
             prev = prev->getPrevNode()) {
          auto candidate = dyn_cast<scf::IfOp>(prev);
          if (candidate && containsSelectedAllocation(candidate)) {
            waitAnchor = candidate;
            break;
          }
        }
      }
      for (Operation *wait : waits)
        wait->moveBefore(waitAnchor);
      Operation *insertAfter = workIf;
      for (Operation *set : sets) {
        set->moveAfter(insertAfter);
        insertAfter = set;
      }
      syncIf.erase();
    }

    // Maple4 may retain a mixed conditional containing shared UB storage.
    // Its solver events remain inside the work guard rather than a separate
    // sync-only sibling. Balance the same events for inactive workers without
    // splitting the shared allocation or changing any dependency/event ID.
    SmallVector<scf::IfOp> guardedWork;
    func.walk([&](scf::IfOp ifOp) {
      if (isa<scf::ForOp>(ifOp->getParentOp()) && !ifOp.elseBlock() &&
          ifOp.getNumResults() == 0 &&
          (ifOp->hasAttr(kL1PrefetchSyncGuard) ||
           containsSelectedOperation(ifOp, coreType.value())))
        guardedWork.push_back(ifOp);
    });
    for (scf::IfOp workIf : guardedWork) {
      SmallVector<Operation *> waits, sets;
      for (Operation &op :
           workIf.getThenRegion().front().without_terminator()) {
        if (isa<SyncBlockWaitOp>(op))
          waits.push_back(&op);
        else if (isa<SyncBlockSetOp>(op))
          sets.push_back(&op);
      }
      for (Operation *wait : waits)
        wait->moveBefore(workIf);
      Operation *insertAfter = workIf;
      for (Operation *set : sets) {
        set->moveAfter(insertAfter);
        insertAfter = set;
      }
    }

    // The first solve still needs these boundaries for the late solve. The
    // explicit InsertAnchorsAndBackup cleanup precedes the final balancing.
    bool hasAnchors = false;
    func.walk([&](AnchorOp) { hasAnchors = true; });
    if (!hasAnchors)
      func.walk([&](scf::IfOp guard) {
        guard->removeAttr(kL1PrefetchSyncGuard);
        guard->removeAttr(kL1PrefetchInitGuard);
      });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::hivm::createL1PrefetchBalanceSyncPass() {
  return std::make_unique<L1PrefetchBalanceSyncPass>();
}
