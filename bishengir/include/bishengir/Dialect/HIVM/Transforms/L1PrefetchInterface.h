//===- L1PrefetchInterface.h - Program-split boundary ---*- C++ -*-===//
#ifndef BISHENGIR_HIVM_L1PREFETCHINTERFACE_H
#define BISHENGIR_HIVM_L1PREFETCHINTERFACE_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include <optional>
#include <string>

namespace llvm::json {
class OStream;
}

namespace mlir::hacc {
class HACCTargetDeviceSpecInterface;
}

namespace mlir::hivm {

// Two consumer streams, each with two ping/pong banks.
constexpr unsigned kL1BanksPerInput = 4;

// Set before core filtering on anchored work guards. Both split copies retain
// their handshake boundary; BalanceSync retires it after anchor cleanup.
constexpr llvm::StringLiteral kL1PrefetchSyncGuard = "program_split.sync_guard";

// Normalization retains the original initialization of this selected input.
// Materialization orders that initialization before bounded L1 delivery, then
// removes this transient marker with the selected load.
constexpr llvm::StringLiteral kL1PrefetchPreservePadding =
    "program_split.preserve_padding";
// The original AIV initialization precedes L1 delivery. Balance its solver
// events for both consumers; it is not a loop-carried buffer-release channel.
constexpr llvm::StringLiteral kL1PrefetchInitPair = "program_split.init_pair";
constexpr llvm::StringLiteral kL1PrefetchInitGuard = "program_split.init_guard";
constexpr llvm::StringLiteral kL1PrefetchInitDependency =
    "program_split.init_dependency";

// Library declarations are not kernel entries. Additional definitions remain
// ambiguous and are rejected by every consumer of the accepted entry.
inline func::FuncOp getL1PrefetchPSEntry(ModuleOp module) {
  func::FuncOp entry;
  for (auto func : module.getOps<func::FuncOp>()) {
    if (func.isExternal())
      continue;
    if (entry)
      return {};
    entry = func;
  }
  return entry;
}

// Policy is separate from semantic acceptance and physical capacity. Unknown
// scores do not reject; exactly 40 passes. No runtime information is consulted.
struct L1PrefetchPSProfitability {
  // Launch-dependent candidate facts remain advisory. Only an exact static
  // transfer score may replace the existing allocation score below.
  DictionaryAttr candidate;
  std::optional<double> work;
  double allocatedBytes = 0;
  std::optional<double> score;
  StringRef model = "selected_allocation_v2";
  StringRef reason = "not_analyzed";
  unsigned inputs = 0;
  bool oneWorkTile = false;
  bool filtered() const { return oneWorkTile || (score && *score < 40); }
  StringRef decision() const {
    return filtered() ? "filtered" : !score ? "unknown" : "passed";
  }
};
L1PrefetchPSProfitability getL1PrefetchPSProfitability(func::FuncOp func);
void writeL1PrefetchCandidateScore(llvm::json::OStream &json,
                                   DictionaryAttr candidate);

// Integrity only: binds the accepted selection to its structured executable IR.
// This is not semantic recognition, nor a serialized transformation plan.
std::string l1PrefetchPSFingerprint(func::FuncOp func);
LogicalResult verifyL1PrefetchPSAcceptance(func::FuncOp func);
// Runtime ABI facts must leave the compiler. Derive them from accepted pristine
// IR, rather than duplicating them in the inter-pass proof annotations.
// A nonempty rejection reason denotes an unsupported interface or reservation.
// An empty reason on failure denotes an invalid compiler handoff and is fatal.
FailureOr<DictionaryAttr>
getL1PrefetchPSLaunchContract(func::FuncOp func,
                              hacc::HACCTargetDeviceSpecInterface targetSpec,
                              std::string &rejectReason);

// Validate internal pointer-role metadata, independently of semantic
// eligibility. The producer supplies its original TTAdapter function for
// public-index/type checks. Lowered consumers omit it:
// outlining/hidden-argument insertion may change the current signature, while
// role indices retain their original ABI.
LogicalResult verifyL1PrefetchPSRealizationRoles(Operation *anchor,
                                                 DictionaryAttr contract,
                                                 func::FuncOp originalABI = {});

// External schema facts, separate from the unchanged physical realization ABI.
FailureOr<DictionaryAttr> getL1PrefetchPSExternalContract(func::FuncOp func);

} // namespace mlir::hivm

#endif
