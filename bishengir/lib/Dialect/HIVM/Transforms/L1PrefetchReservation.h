// Physical reservation shared by retry feasibility and L1 materialization.
#ifndef BISHENGIR_L1PREFETCH_RESERVATION_H
#define BISHENGIR_L1PREFETCH_RESERVATION_H

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Transforms/L1PrefetchInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include <limits>

namespace mlir::hivm::l1prefetch {
struct ReservationCheck {
  StringRef reason;
  StringRef message;
  bool succeeded() const { return reason.empty(); }
};

// Both callers use this exact calculation. Given identical tile, input count
// and target spec, early success implies the materializer's reservation check
// succeeds. This does not predict UB planning or other downstream constraints.
inline ReservationCheck
checkL1Reservation(ArrayRef<MemRefType> tiles,
                   hacc::HACCTargetDeviceSpecInterface spec) {
  if (tiles.empty() || llvm::any_of(tiles, [](MemRefType tile) {
        return !tile || !tile.hasStaticShape();
      }))
    return {"invalid_l1_reservation", "invalid selected tile reservation"};
  if (!spec)
    return {"missing_l1_target_spec", "missing NPU target specification"};
  auto capacityEntry = spec.getSpecForIdentifierEnum(hacc::DeviceSpec::L1_SIZE);
  auto alignEntry =
      spec.getSpecForIdentifierEnum(hacc::DeviceSpec::L1_ALIGN_SIZE);
  auto capacityAttr = capacityEntry
                          ? dyn_cast<IntegerAttr>(capacityEntry.getValue())
                          : IntegerAttr();
  auto alignAttr =
      alignEntry ? dyn_cast<IntegerAttr>(alignEntry.getValue()) : IntegerAttr();
  if (!capacityAttr || !alignAttr)
    return {"missing_l1_capacity_spec",
            "missing or non-integer target L1 capacity/alignment"};
  int64_t capacity = capacityAttr.getInt(), align = alignAttr.getInt();
  if (capacity <= 0 || align <= 0)
    return {"invalid_l1_capacity_spec", "invalid target reservation capacity"};
  uint64_t totalAlignedBits = 0;
  for (MemRefType tile : tiles) {
    uint64_t tileBits = tile.getElementTypeBitWidth();
    for (int64_t extent : tile.getShape()) {
      if (extent <= 0 || tileBits > uint64_t(INT64_MAX) / extent)
        return {"l1_reservation_overflow", "tile reservation size overflows"};
      tileBits *= extent;
    }
    if (tileBits > uint64_t(INT64_MAX - align + 1))
      return {"invalid_l1_capacity_spec",
              "invalid target reservation capacity"};
    uint64_t alignedBits =
        ((tileBits + uint64_t(align) - 1) / uint64_t(align)) * uint64_t(align);
    if (alignedBits > uint64_t(capacity) ||
        totalAlignedBits > uint64_t(capacity) - alignedBits)
      return {"l1_reservation_exceeds_capacity",
              "ping/pong reservation exceeds target L1 capacity"};
    totalAlignedBits += alignedBits;
  }
  // Two consumer streams keep two ping/pong banks per input.
  if (totalAlignedBits > uint64_t(capacity) / uint64_t(kL1BanksPerInput))
    return {"l1_reservation_exceeds_capacity",
            "ping/pong reservation exceeds target L1 capacity"};
  return {};
}

inline ReservationCheck
checkL1Reservation(MemRefType tile, unsigned inputs,
                   hacc::HACCTargetDeviceSpecInterface spec) {
  SmallVector<MemRefType> tiles;
  for (unsigned i = 0; i < inputs; ++i)
    tiles.push_back(tile);
  return checkL1Reservation(tiles, spec);
}
} // namespace mlir::hivm::l1prefetch

#endif
