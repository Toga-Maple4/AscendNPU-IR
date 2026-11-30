// Compact proof results on the accepted, digest-verified pristine function.
#ifndef BISHENGIR_L1PREFETCH_FACTS_H
#define BISHENGIR_L1PREFETCH_FACTS_H

#include "L1PrefetchRoles.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/Twine.h"
#include <limits>
#include <string>

namespace mlir::hivm::l1prefetch {
constexpr StringLiteral kAcceptedFacts = "l1_prefetch_ps.facts";
constexpr StringLiteral kValueRoles = "l1_prefetch_ps.value_roles";

struct AcceptedFacts {
  AccessSchedule schedule;
  AccessRoles roles;
  Value logicalPrograms, persistentSteps, rowTasks, loopStep;
  IntegerAttr ordinaryVectorStride = {};
  BoolAttr pairedDomains = {};
  BoolAttr ancestorDomain = {};
};

// The producer and reader share the field set; decoding still independently
// checks types and sources after clone/print/parse.
inline SmallVector<StringRef> acceptedFactFields(AccessSchedule schedule) {
  SmallVector<StringRef> fields{"version", "schedule", "inputs", "output"};
  switch (schedule) {
  case AccessSchedule::Persistent:
    fields.append(
        {"stride", "logical_programs", "persistent_steps", "row_tasks"});
    break;
  case AccessSchedule::Nested:
    fields.append({"rows", "cols", "stride"});
    break;
  case AccessSchedule::Flat:
    fields.push_back("size");
    break;
  case AccessSchedule::Jagged:
    fields.append(
        {"offsets", "cols", "input_stride", "matrix_stride", "stride"});
    break;
  case AccessSchedule::Program:
    fields.push_back("input_strides");
    break;
  case AccessSchedule::ProgramLoop:
    fields.append({"input_strides", "loop_step", "ordinary_vector_stride",
                   "paired_domains", "ancestor_domain"});
    break;
  }
  return fields;
}

// A source-category check, not proof that a recorded N equals the address
// coefficient. Analysis establishes that relationship before publication.
inline bool persistentCountSource(Value value, KernelLayout &layout) {
  if (!value || !value.getType().isInteger(32))
    return false;
  if (auto constant = integer(value))
    return *constant > 0 && *constant <= std::numeric_limits<int32_t>::max();
  return layout.isPublic(value) || value == layout.gridDim(0) ||
         value == layout.gridDim(1) || value == layout.gridDim(2);
}

// Called only after the schedule's complete proof. References do not introduce
// SSA uses or new constants; clone/print/parse preserve the original Values.
inline LogicalResult publishAcceptedFacts(func::FuncOp func,
                                          const AcceptedFacts &facts) {
  SmallVector<std::pair<StringRef, OpFoldResult>> values{
      {"output", facts.roles.output},
      {"offsets", facts.roles.offsets},
      {"rows", facts.roles.rows},
      {"cols", facts.roles.cols},
      {"size", facts.roles.size},
      {"stride", facts.roles.stride},
      {"input_stride", facts.roles.inputStride},
      {"matrix_stride", facts.roles.matrixStride},
      {"logical_programs", facts.logicalPrograms},
      {"persistent_steps", facts.persistentSteps},
      {"row_tasks", facts.rowTasks},
      {"loop_step", facts.loopStep}};
  auto required = acceptedFactFields(facts.schedule);
  SmallVector<StringRef> present{"version", "schedule", "inputs"};
  for (auto [name, value] : values)
    if (value)
      present.push_back(name);
  if (!facts.roles.inputStrides.empty())
    present.push_back("input_strides");
  if (facts.ordinaryVectorStride)
    present.push_back("ordinary_vector_stride");
  if (facts.pairedDomains)
    present.push_back("paired_domains");
  if (facts.ancestorDomain)
    present.push_back("ancestor_domain");
  // Check everything before encode() attaches any result IDs. An erroneous
  // producer must never leave a partially published analysis record.
  if (facts.roles.inputs.empty() || present.size() != required.size() ||
      llvm::any_of(
          required,
          [&](StringRef name) { return !llvm::is_contained(present, name); }) ||
      ((facts.schedule == AccessSchedule::Program ||
        facts.schedule == AccessSchedule::ProgramLoop) &&
       facts.roles.inputStrides.size() != facts.roles.inputs.size()))
    return failure();
  if (facts.schedule == AccessSchedule::Persistent) {
    auto layout = KernelLayout::get(func);
    if (!layout || !persistentCountSource(facts.logicalPrograms, *layout) ||
        !persistentCountSource(facts.persistentSteps, *layout) ||
        !persistentCountSource(facts.rowTasks, *layout) ||
        !getConstantIntValue(facts.roles.stride))
      return failure();
  }
  Builder b(func.getContext());
  NamedAttrList fields;
  unsigned next = 0;
  DenseMap<Value, Attribute> references;
  auto encode = [&](OpFoldResult source) -> Attribute {
    if (auto literal = dyn_cast<Attribute>(source))
      return b.getDictionaryAttr({b.getNamedAttr("literal", literal)});
    Value value = cast<Value>(source);
    if (auto arg = dyn_cast<BlockArgument>(value))
      return b.getDictionaryAttr(
          {b.getNamedAttr("arg", b.getI32IntegerAttr(arg.getArgNumber()))});
    auto found = references.find(value);
    if (found != references.end())
      return found->second;
    auto result = cast<OpResult>(value);
    auto id = std::to_string(next++);
    Operation *op = result.getOwner();
    NamedAttrList ids(op->getAttrOfType<DictionaryAttr>(kValueRoles));
    ids.set(id, b.getI32IntegerAttr(result.getResultNumber()));
    op->setAttr(kValueRoles, ids.getDictionary(func.getContext()));
    auto ref =
        b.getDictionaryAttr({b.getNamedAttr("result", b.getStringAttr(id))});
    references[value] = ref;
    return ref;
  };
  fields.set("version", b.getI32IntegerAttr(1));
  fields.set("schedule", b.getI32IntegerAttr(int(facts.schedule)));
  SmallVector<int32_t> inputs;
  for (auto input : facts.roles.inputs)
    inputs.push_back(input.getArgNumber());
  fields.set("inputs", b.getDenseI32ArrayAttr(inputs));
  for (auto [name, value] : values)
    if (value)
      fields.set(name, encode(value));
  if (!facts.roles.inputStrides.empty()) {
    SmallVector<Attribute> strides;
    for (auto stride : facts.roles.inputStrides)
      strides.push_back(encode(stride));
    fields.set("input_strides", b.getArrayAttr(strides));
  }
  if (facts.ordinaryVectorStride)
    fields.set("ordinary_vector_stride", facts.ordinaryVectorStride);
  if (facts.pairedDomains)
    fields.set("paired_domains", facts.pairedDomains);
  if (facts.ancestorDomain)
    fields.set("ancestor_domain", facts.ancestorDomain);
  func->setAttr(kAcceptedFacts, fields.getDictionary(func.getContext()));
  return success();
}

inline FailureOr<AcceptedFacts>
decodeAcceptedFacts(func::FuncOp func, KernelLayout &layout,
                    std::string *reason = nullptr) {
  // Preserve the first cause; the caller emits one pipeline-error diagnostic.
  auto reject = [&](const Twine &message) -> LogicalResult {
    if (reason && reason->empty())
      *reason = message.str();
    return failure();
  };
  auto fields = func->getAttrOfType<DictionaryAttr>(kAcceptedFacts);
  if (!fields)
    return reject("missing accepted-facts dictionary");
  auto version = fields.getAs<IntegerAttr>("version");
  auto kind = fields.getAs<IntegerAttr>("schedule");
  auto inputs = fields.getAs<DenseI32ArrayAttr>("inputs");
  if (!version || !version.getType().isInteger(32) || version.getInt() != 1 ||
      !kind || !kind.getType().isInteger(32) || kind.getInt() < 0 ||
      kind.getInt() > int(AccessSchedule::ProgramLoop) || !inputs ||
      inputs.empty())
    return reject("invalid accepted-facts version, schedule or input list");
  AcceptedFacts facts{AccessSchedule(kind.getInt()), {}, {}, {}, {}, {}};
  llvm::StringMap<Value> results;
  bool malformed = false;
  auto invalid = [&](const Twine &message) {
    malformed = true;
    (void)reject(message);
  };
  func.walk([&](Operation *op) {
    auto attr = op->getAttr(kValueRoles);
    if (!attr)
      return;
    auto ids = dyn_cast<DictionaryAttr>(attr);
    if (!ids) {
      invalid("value-role IDs must form a dictionary");
      return;
    }
    for (auto id : ids) {
      auto index = dyn_cast<IntegerAttr>(id.getValue());
      if (!index || !index.getType().isInteger(32) || index.getInt() < 0 ||
          uint64_t(index.getInt()) >= op->getNumResults() ||
          !results
               .try_emplace(id.getName().strref(),
                            op->getResult(index.getInt()))
               .second)
        invalid("value-role ID has an invalid result index or duplicate name");
    }
  });
  llvm::SmallDenseSet<StringRef> used;
  auto decodeReference = [&](Attribute attr) -> OpFoldResult {
    auto ref = dyn_cast_or_null<DictionaryAttr>(attr);
    if (!ref || ref.size() != 1)
      return {};
    if (auto arg = ref.getAs<IntegerAttr>("arg")) {
      if (!arg.getType().isInteger(32) || arg.getInt() < 0 ||
          uint64_t(arg.getInt()) >= func.getNumArguments())
        return {};
      return func.getArgument(arg.getInt());
    }
    if (auto literal = ref.getAs<IntegerAttr>("literal"))
      return literal;
    if (auto result = ref.getAs<StringAttr>("result")) {
      auto found = results.find(result.getValue());
      if (found != results.end()) {
        used.insert(result.getValue());
        return found->second;
      }
    }
    return {};
  };
  auto decodeValue = [&](StringRef name) -> Value {
    return dyn_cast_if_present<Value>(decodeReference(fields.get(name)));
  };
  auto pointer = [&](Value v) -> BlockArgument {
    auto arg = dyn_cast_or_null<BlockArgument>(v);
    auto type = arg ? dyn_cast<MemRefType>(arg.getType()) : MemRefType();
    return type && type.getRank() == 1 && type.isDynamicDim(0) &&
                   layout.isPublic(v)
               ? arg
               : BlockArgument();
  };
  int32_t previous = -1;
  for (int32_t index : inputs.asArrayRef()) {
    if (index <= previous || index < 0 ||
        unsigned(index) >= func.getNumArguments())
      return reject(
          "input role indices must be ordered, distinct and in range");
    auto arg = pointer(func.getArgument(index));
    if (!arg)
      return reject("input role must name a public rank-one dynamic memref");
    facts.roles.inputs.push_back(arg);
    previous = index;
  }
  facts.roles.output = pointer(decodeValue("output"));
  if (!facts.roles.output ||
      llvm::is_contained(facts.roles.inputs, facts.roles.output))
    return reject(
        "output role must name a distinct public rank-one dynamic memref");
  auto required = acceptedFactFields(facts.schedule);
  auto decodeScalar = [&](StringRef name, Value &dst) {
    dst = decodeValue(name);
    if (!dst || !dst.getType().isInteger(32))
      invalid("accepted fact " + name + " must reference an i32 value");
  };
  auto decodeStride = [&](StringRef name, OpFoldResult &dst) {
    dst = decodeReference(fields.get(name));
    bool valid = false;
    if (auto value = dyn_cast_if_present<Value>(dst))
      valid = value.getType().isIntOrIndex();
    else if (auto attr = dyn_cast_if_present<Attribute>(dst))
      valid = isa<IntegerAttr>(attr);
    if (!valid)
      invalid("accepted fact " + name + " must reference an integer stride");
  };
  switch (facts.schedule) {
  case AccessSchedule::Persistent:
    decodeStride("stride", facts.roles.stride);
    decodeScalar("logical_programs", facts.logicalPrograms);
    decodeScalar("persistent_steps", facts.persistentSteps);
    decodeScalar("row_tasks", facts.rowTasks);
    if (!persistentCountSource(facts.logicalPrograms, layout) ||
        !persistentCountSource(facts.persistentSteps, layout) ||
        !persistentCountSource(facts.rowTasks, layout))
      invalid("persistent counts must use positive constants, public scalars "
              "or grid dimensions");
    if (!getConstantIntValue(facts.roles.stride))
      invalid("persistent stride must be constant");
    break;
  case AccessSchedule::Nested:
    decodeScalar("rows", facts.roles.rows);
    decodeScalar("cols", facts.roles.cols);
    decodeStride("stride", facts.roles.stride);
    break;
  case AccessSchedule::Flat:
    decodeScalar("size", facts.roles.size);
    break;
  case AccessSchedule::Jagged:
    facts.roles.offsets = pointer(decodeValue("offsets"));
    if (!facts.roles.offsets || facts.roles.offsets == facts.roles.output ||
        llvm::is_contained(facts.roles.inputs, facts.roles.offsets))
      invalid("jagged offsets must name a distinct public pointer role");
    decodeScalar("cols", facts.roles.cols);
    decodeScalar("input_stride", facts.roles.inputStride);
    decodeScalar("matrix_stride", facts.roles.matrixStride);
    decodeStride("stride", facts.roles.stride);
    break;
  case AccessSchedule::Program:
    if (auto strides = fields.getAs<ArrayAttr>("input_strides")) {
      for (auto source : strides) {
        auto ref = decodeReference(source);
        if (!ref ||
            (isa<Value>(ref) && !cast<Value>(ref).getType().isIntOrIndex()) ||
            (isa<Attribute>(ref) && !isa<IntegerAttr>(cast<Attribute>(ref))))
          return reject("program input stride must reference an integer value "
                        "or literal");
        facts.roles.inputStrides.push_back(ref);
      }
    }
    if (facts.roles.inputStrides.size() != facts.roles.inputs.size())
      invalid("program input stride count must match the input list");
    break;
  case AccessSchedule::ProgramLoop:
    if (auto strides = fields.getAs<ArrayAttr>("input_strides")) {
      for (auto source : strides) {
        auto ref = decodeReference(source);
        if (!ref ||
            (isa<Value>(ref) && !cast<Value>(ref).getType().isIntOrIndex()) ||
            (isa<Attribute>(ref) && !isa<IntegerAttr>(cast<Attribute>(ref))))
          return reject(
              "program-loop input stride must reference an integer value "
              "or literal");
        facts.roles.inputStrides.push_back(ref);
      }
    }
    facts.ancestorDomain = fields.getAs<BoolAttr>("ancestor_domain");
    if (!facts.ancestorDomain)
      invalid("Program-loop ancestor fact must be boolean");
    facts.pairedDomains = fields.getAs<BoolAttr>("paired_domains");
    if (!facts.pairedDomains)
      invalid("Program-loop paired-domain fact must be boolean");
    facts.ordinaryVectorStride =
        fields.getAs<IntegerAttr>("ordinary_vector_stride");
    if (!facts.ordinaryVectorStride ||
        facts.ordinaryVectorStride.getInt() <= 0 ||
        facts.ordinaryVectorStride.getInt() >
            std::numeric_limits<int32_t>::max() ||
        facts.ordinaryVectorStride.getInt() % 2)
      invalid("Program-loop ordinary vector stride must be positive and even");
    facts.loopStep = decodeValue("loop_step");
    if (!facts.loopStep || !facts.loopStep.getType().isInteger(32) ||
        !getConstantIntValue(facts.loopStep) ||
        *getConstantIntValue(facts.loopStep) <= 0)
      invalid("program-loop step must be a positive i32 constant");
    if (facts.roles.inputStrides.size() != facts.roles.inputs.size())
      invalid("program-loop input stride count must match the input list");
    break;
  }
  if (malformed)
    return failure(); // invalid() recorded the specific field/ID error.
  if (used.size() != results.size())
    return reject("unreferenced value-role ID in accepted facts");
  if (fields.size() != required.size())
    return reject("accepted fact field count disagrees with the schedule");
  for (auto name : required)
    if (!fields.contains(name))
      return reject("missing accepted fact " + name);
  return facts;
}

} // namespace mlir::hivm::l1prefetch
#endif
