// Advisory score facts. No eligibility, scheduling or rewrite decisions here.
#ifndef BISHENGIR_L1PREFETCH_SCORING_H
#define BISHENGIR_L1PREFETCH_SCORING_H

#include "L1PrefetchAnalysisUtils.h"
#include "L1PrefetchFacts.h"
#include "bishengir/Dialect/Analysis/VFFusion/CostModelInfo/CostModelInfo.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include <map>

namespace mlir::hivm::l1prefetch {
// Encode the actual integer DAG, including widths. The host evaluator refuses
// overflow and unsupported domains; it never interprets wrapped arithmetic as
// an unbounded integer extent. Public arguments use the established kernel ABI.
class ScoreExtentEncoder {
public:
  ScoreExtentEncoder(func::FuncOp func, hivm::l1prefetch::KernelLayout layout)
      : b(func.getContext()), layout(layout) {}
  Attribute encode(OpFoldResult value) {
    if (auto attr = dyn_cast<Attribute>(value)) {
      auto i = dyn_cast<IntegerAttr>(attr);
      return i ? literal(i.getInt()) : Attribute();
    }
    return encode(cast<Value>(value));
  }
  Attribute literal(int64_t value) {
    return intern(
        b.getArrayAttr({b.getStringAttr("const"), b.getI64IntegerAttr(64),
                        b.getI64IntegerAttr(value)}));
  }
  Attribute encode(Value value) {
    if (auto it = memo.find(value); it != memo.end())
      return it->second;
    Attribute node = encodeImpl(value);
    Attribute result = node ? intern(node) : Attribute();
    memo[value] = result;
    return result;
  }

  ArrayAttr getNodes() { return b.getArrayAttr(nodes); }

private:
  Attribute intern(Attribute node) {
    auto [it, inserted] = nodeIds.try_emplace(node, nodes.size());
    if (inserted)
      nodes.push_back(node);
    return b.getI64IntegerAttr(it->second);
  }
  Attribute encodeImpl(Value value) {
    auto integer = dyn_cast<IntegerType>(value.getType());
    unsigned width = value.getType().isIndex() ? 64
                     : integer                 ? integer.getWidth()
                                               : 0;
    if (width < 2 || width > 64)
      return {};
    auto leaf = [&](StringRef op, int64_t v) {
      return b.getArrayAttr({b.getStringAttr(op), b.getI64IntegerAttr(width),
                             b.getI64IntegerAttr(v)});
    };
    if (auto constant = hivm::l1prefetch::integer(value))
      return leaf("const", *constant);
    if (layout.isPublic(value))
      return leaf("arg", cast<BlockArgument>(value).getArgNumber());
    for (unsigned i = 0; i != 3; ++i) {
      if (value == layout.gridDim(i))
        return leaf("grid", i);
      if (value == layout.programId(i))
        return leaf("pid", i);
    }
    Operation *op = value.getDefiningOp();
    if (!op)
      return {};
    StringRef name;
    if (isa<arith::IndexCastOp, arith::ExtSIOp>(op))
      name = "cast";
    else if (isa<arith::AddIOp>(op))
      name = "add";
    else if (isa<arith::SubIOp>(op))
      name = "sub";
    else if (isa<arith::MulIOp>(op))
      name = "mul";
    else if (isa<arith::MinSIOp>(op))
      name = "min";
    else if (isa<arith::MaxSIOp>(op))
      name = "max";
    else
      return {};
    SmallVector<Attribute> items{b.getStringAttr(name),
                                 b.getI64IntegerAttr(width)};
    for (Value operand : op->getOperands()) {
      auto expression = encode(operand);
      if (!expression)
        return {};
      items.push_back(expression);
    }
    return b.getArrayAttr(items);
  }
  OpBuilder b;
  hivm::l1prefetch::KernelLayout layout;
  DenseMap<Value, Attribute> memo;
  DenseMap<Attribute, unsigned> nodeIds;
  SmallVector<Attribute> nodes;
};

// Cost the A5 FP32 promotion of a same-shape BF16 multiply followed by a
// zero-initialized trailing sum. This is issue work, never native-BF16 latency.
// HFusionRegbasePipelines::preProcess always runs LegalizeBF16 then
// SimplifyOps: legalization promotes both operations and marks its casts
// fastmath<contract>; SimplifyOps folds the intermediate FP32->BF16->FP32 round
// trip. Single-use, same-block producers exclude additional materialization and
// multiplicities. Complete FP32 vectors use the existing trailing-row reduction
// cost model; sub-vector geometry remains unknown because it can use a
// different reduction.
std::optional<double> promotedBF16ReductionWork(func::FuncOp func) {
  auto module = func->getParentOfType<ModuleOp>();
  if (!module || !hacc::utils::isAscend950(module))
    return std::nullopt;
  SmallVector<bufferization::MaterializeInDestinationOp> stores;
  func.walk([&](bufferization::MaterializeInDestinationOp op) {
    stores.push_back(op);
  });
  if (stores.size() != 1)
    return std::nullopt;
  Value value = stores[0].getSource();
  if (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>())
    value = slice.getSource();
  auto reduce = value.getDefiningOp<linalg::ReduceOp>();
  if (!reduce || reduce.getInputs().size() != 1 ||
      reduce.getInits().size() != 1)
    return std::nullopt;
  auto mul = reduce.getInputs()[0].getDefiningOp<arith::MulFOp>();
  auto type =
      mul ? dyn_cast<RankedTensorType>(mul.getType()) : RankedTensorType();
  auto output = dyn_cast<RankedTensorType>(value.getType());
  auto &body = reduce.getCombiner().front();
  if (!type || !output || !type.hasStaticShape() || !output.hasStaticShape() ||
      !type.getElementType().isBF16() || !output.getElementType().isBF16() ||
      type.getRank() == 0 || type.getShape().back() <= 0 ||
      type.getShape().back() % 64 != 0 || !mul->hasOneUse() ||
      !reduce->hasOneUse() || mul->getBlock() != stores[0]->getBlock() ||
      reduce->getBlock() != stores[0]->getBlock() ||
      reduce.getDimensions().size() != 1 ||
      reduce.getDimensions()[0] != type.getRank() - 1 ||
      type.getShape().drop_back() != output.getShape() ||
      body.getOperations().size() != 2 || !isa<arith::AddFOp>(body.front()) ||
      body.front().getOperand(0) != body.getArgument(0) ||
      body.front().getOperand(1) != body.getArgument(1) ||
      cast<linalg::YieldOp>(body.back()).getValues()[0] !=
          body.front().getResult(0))
    return std::nullopt;
  auto init = reduce.getInits()[0].getDefiningOp<linalg::FillOp>();
  auto zero = init ? init.getInputs()[0].getDefiningOp<arith::ConstantOp>()
                   : arith::ConstantOp();
  auto zeroAttr = zero ? dyn_cast<FloatAttr>(zero.getValue()) : FloatAttr();
  if (!zeroAttr || !zeroAttr.getValue().isZero())
    return std::nullopt;
  for (Value operand : mul->getOperands())
    if (operand.getType() != type ||
        !operand.getDefiningOp<bufferization::ToTensorOp>())
      return std::nullopt;
  auto &costs = analysis::CostModelInfo::getInstance().getConfigMap(false);
  auto interval = [&](TypeID id,
                      analysis::TypeKind kind) -> std::optional<int> {
    auto found = costs.find(id);
    if (found == costs.end() || !found->second.count(kind))
      return std::nullopt;
    return found->second.at(kind).execInterval;
  };
  auto extend = interval(TypeID::get<arith::ExtFOp>(), analysis::TypeKind::F32);
  auto multiply =
      interval(TypeID::get<arith::MulFOp>(), analysis::TypeKind::F32);
  auto truncate =
      interval(TypeID::get<arith::TruncFOp>(), analysis::TypeKind::F16);
  auto &reductions = analysis::CostModelInfo::getInstance().getConfigMap(true);
  auto addition = reductions.find(TypeID::get<arith::AddFOp>());
  if (!extend || !multiply || !truncate || addition == reductions.end() ||
      !addition->second.count(analysis::TypeKind::F32))
    return std::nullopt;
  double elements = type.getNumElements();
  int64_t rows = output.getNumElements();
  double inputConversions = mul.getLhs() == mul.getRhs() ? 1 : 2;
  return elements / 64 * (inputConversions * *extend + *multiply) +
         double(rows) * (type.getShape().back() / 64) *
             addition->second.at(analysis::TypeKind::F32).execInterval +
         (rows / 64 + (rows % 64 != 0)) * *truncate;
}

DictionaryAttr
buildCandidateScore(func::FuncOp func,
                    const hivm::L1PrefetchPSProfitability &work) {
  OpBuilder b(func.getContext());
  NamedAttrList result;
  result.set("version", b.getI32IntegerAttr(2));
  result.set("mode", b.getStringAttr("advisory"));
  result.set("threshold", b.getI32IntegerAttr(40));
  result.set("work_reason",
             b.getStringAttr(work.work ? "supported_issue_work" : work.reason));
  result.set("allocated_bytes", b.getF64FloatAttr(work.allocatedBytes));
  if (work.work)
    result.set("work", b.getF64FloatAttr(*work.work));
  if (work.score)
    result.set("reduction_score", b.getF64FloatAttr(*work.score));
  auto contract = hivm::getL1PrefetchPSExternalContract(func);
  auto layout = hivm::l1prefetch::KernelLayout::get(func);
  StringRef reason = "missing_contract";
  NamedAttrList geometry;
  if (succeeded(contract) && layout) {
    auto guard = contract->getAs<DictionaryAttr>("guard");
    auto kind = guard.getAs<StringAttr>("kind").getValue();
    geometry.set("kind", b.getStringAttr(kind));
    geometry.set("contract", *contract);
    reason = "unsupported_payload_domain";
    // Fixed Persistent contracts omit dynamic ABI roles. Retain their proved
    // constant work domain for the same host depth decision as dynamic ones.
    if (kind == "fixed_programs") {
      auto facts = decodeAcceptedFacts(func, *layout);
      if (succeeded(facts)) {
        auto steps = getConstantIntValue(facts->persistentSteps);
        auto rows = getConstantIntValue(facts->rowTasks);
        auto stride = getConstantIntValue(facts->roles.stride);
        if (steps && rows && stride && *steps > 0 && *rows > 0 && *stride > 0 &&
            *steps <= INT32_MAX && *rows <= INT32_MAX && *stride <= INT32_MAX)
          geometry.set(
              "fixed_work_domain",
              b.getDictionaryAttr(
                  {b.getNamedAttr("persistent_steps",
                                  b.getI64IntegerAttr(*steps)),
                   b.getNamedAttr("row_tasks", b.getI64IntegerAttr(*rows)),
                   b.getNamedAttr("stride", b.getI64IntegerAttr(*stride))}));
      }
    }

    // Flat and rectangular schedules have a proved partition in their launch
    // contract. Program copies retain exact per-input extent DAGs. Loops and
    // metadata domains are not inferred from their grid.
    if (kind == "flat_tiles" || kind == "tiles_2d") {
      reason = "launch_partition";
    } else if (kind == "program_tiles") {
      ScoreExtentEncoder encoder(func, *layout);
      std::map<unsigned, Attribute> inputs;
      reason = "program_extent_expressions";
      func.walk([&](annotation::MarkOp mark) {
        auto id =
            mark->getAttrOfType<IntegerAttr>("program_split.selected_input");
        if (!id)
          return;
        auto type = dyn_cast<MemRefType>(mark->getOperand(0).getType());
        if (!type || !type.hasStaticShape() || type.getRank() < 1 ||
            type.getRank() > 2) {
          reason = "unsupported_input_geometry";
          return;
        }
        memref::CopyOp selected;
        func.walk([&](memref::CopyOp copy) {
          if (copy->hasAttr("l1_prefetch_ps.load") &&
              hivm::l1prefetch::storageRoot(copy.getTarget()) ==
                  mark->getOperand(0))
            selected = copy;
        });
        if (!selected || selected->getParentOp() != func) {
          reason = "unsupported_selected_copy_domain";
          return;
        }
        SmallVector<OpFoldResult> sizes;
        if (auto view = selected.getSource().getDefiningOp<memref::SubViewOp>())
          sizes = view.getMixedSizes();
        else {
          auto source = cast<MemRefType>(selected.getSource().getType());
          if (!source.hasStaticShape()) {
            reason = "unknown_selected_extent";
            return;
          }
          for (auto dim : source.getShape())
            sizes.push_back(b.getIndexAttr(dim));
        }
        Attribute rows =
            type.getRank() == 1 ? encoder.literal(1) : encoder.encode(sizes[0]);
        Attribute cols = encoder.encode(sizes.back());
        if (!rows || !cols) {
          reason = "unsupported_extent_expression";
          return;
        }
        inputs[id.getInt()] = b.getDictionaryAttr(
            {b.getNamedAttr("rows", rows), b.getNamedAttr("cols", cols),
             b.getNamedAttr("row_limit",
                            b.getI64IntegerAttr(
                                type.getRank() == 1 ? 1 : type.getDimSize(0))),
             b.getNamedAttr("col_limit",
                            b.getI64IntegerAttr(type.getShape().back())),
             b.getNamedAttr(
                 "element_bits",
                 b.getI64IntegerAttr(type.getElementTypeBitWidth()))});
      });
      if (inputs.size() != work.inputs)
        reason = "incomplete_selected_extents";
      SmallVector<Attribute> ordered;
      for (auto [id, input] : inputs)
        ordered.push_back(input);
      geometry.set("inputs", b.getArrayAttr(ordered));
      geometry.set("nodes", encoder.getNodes());
    }
  }
  if (reason == "program_extent_expressions") {
    auto inputs = cast<ArrayAttr>(geometry.get("inputs"));
    int64_t total = 0;
    bool known = true;
    auto nodes = cast<ArrayAttr>(geometry.get("nodes"));
    auto constant = [&](Attribute expression) -> std::optional<int64_t> {
      auto array =
          dyn_cast<ArrayAttr>(nodes[cast<IntegerAttr>(expression).getInt()]);
      if (!array || array.size() != 3 ||
          cast<StringAttr>(array[0]).getValue() != "const")
        return std::nullopt;
      return cast<IntegerAttr>(array[2]).getInt();
    };
    for (auto input : inputs) {
      auto geometry = cast<DictionaryAttr>(input);
      auto rows = constant(geometry.get("rows")),
           cols = constant(geometry.get("cols"));
      int64_t bytes = geometry.getAs<IntegerAttr>("element_bits").getInt() / 8;
      const auto max = std::numeric_limits<int64_t>::max();
      if (!rows || !cols || *rows <= 0 || *cols <= 0 || bytes <= 0 ||
          *cols > (max - 31) / bytes) {
        known = false;
        break;
      }
      int64_t rowBytes = ((*cols * bytes + 31) / 32) * 32;
      if (*rows > (max - total) / rowBytes) {
        known = false;
        break;
      }
      total += *rows * rowBytes;
    }
    if (known && total > 0) {
      result.set("static_gm_l1_bytes_per_tile", b.getI64IntegerAttr(total));
      if (work.work)
        result.set("static_transfer_score",
                   b.getF64FloatAttr(*work.work * 1024 / total));
    }
  }
  result.set("geometry_reason", b.getStringAttr(reason));
  result.set("geometry", geometry.getDictionary(func.getContext()));
  // Native BF16 arithmetic has no calibrated table entry. Unsupported native
  // operations remain unknown; proven A5 promotion and explicit f32 conversions
  // use the ordinary FP32/conversion issue costs.
  result.set("bf16_policy", b.getStringAttr("explicit_lowering_only"));
  return result.getDictionary(func.getContext());
}
} // namespace mlir::hivm::l1prefetch
#endif
