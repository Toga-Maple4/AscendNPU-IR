// Direct tests of the private handoff, independent of the digest checkpoint.
#include "L1PrefetchAddress.h"
#include "L1PrefetchFacts.h"
#include "L1PrefetchProgram.h"
#include "bishengir/Dialect/HIVM/Transforms/L1PrefetchInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::hivm::l1prefetch;

namespace {
class L1ProofTest : public testing::Test {
protected:
  MLIRContext context;
  OwningOpRef<ModuleOp> module;
  func::FuncOp func;
  void SetUp() override {
    context.loadDialect<arith::ArithDialect, func::FuncDialect,
                        memref::MemRefDialect>();
    module = parseSourceString<ModuleOp>(R"mlir(
      module {
        func.func @kernel(%lock: memref<?xi8>, %workspace: memref<?xi8>,
                          %input: memref<?xf32>, %output: memref<?xf32>,
                          %n: i32, %s: i32, %t: i32,
                          %gx: i32, %gy: i32, %gz: i32,
                          %px: i32, %py: i32, %pz: i32)
            attributes {SyncBlockLockArgIdx = 0 : i64,
                        WorkspaceArgIdx = 1 : i64} {
          %stride = arith.constant 8192 : index
          %count = arith.constant 4 : i32
          return
        }
      })mlir",
                                         &context);
    ASSERT_TRUE(module);
    func = *module->getOps<func::FuncOp>().begin();
    ASSERT_TRUE(KernelLayout::get(func));
  }
  AcceptedFacts persistent() {
    AcceptedFacts facts{AccessSchedule::Persistent,
                        {},
                        func.getArgument(4),
                        func.getArgument(5),
                        func.getArgument(6)};
    facts.roles.inputs.push_back(func.getArgument(2));
    facts.roles.output = func.getArgument(3);
    facts.roles.stride = func.front().front().getResult(0);
    return facts;
  }
  void replaceField(StringRef name, Attribute value) {
    NamedAttrList fields(func->getAttrOfType<DictionaryAttr>(kAcceptedFacts));
    fields.set(name, value);
    func->setAttr(kAcceptedFacts, fields.getDictionary(&context));
  }
};

TEST_F(L1ProofTest, PublisherRejectsMissingAndUnexpectedBeforeMutation) {
  auto facts = persistent();
  facts.roles.rows = func.getArgument(4); // Unexpected for Persistent.
  EXPECT_TRUE(failed(publishAcceptedFacts(func, facts)));
  EXPECT_FALSE(func->hasAttr(kAcceptedFacts));
  EXPECT_FALSE(func.front().front().hasAttr(kValueRoles));
  facts.roles.rows = {};
  facts.rowTasks = {};
  EXPECT_TRUE(failed(publishAcceptedFacts(func, facts)));
  EXPECT_FALSE(func->hasAttr(kAcceptedFacts));
  EXPECT_FALSE(func.front().front().hasAttr(kValueRoles));
}

TEST_F(L1ProofTest, ReaderRejectsMalformedFieldSetWithoutRelyingOnDigest) {
  auto facts = persistent();
  auto layout = *KernelLayout::get(func);
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, facts)));
  ASSERT_TRUE(succeeded(decodeAcceptedFacts(func, layout)));
  Builder b(&context);
  replaceField("rows", b.getDictionaryAttr(
                           {b.getNamedAttr("arg", b.getI32IntegerAttr(4))}));
  EXPECT_TRUE(failed(decodeAcceptedFacts(func, layout)));
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, facts)));
  NamedAttrList fields(func->getAttrOfType<DictionaryAttr>(kAcceptedFacts));
  fields.erase("row_tasks");
  func->setAttr(kAcceptedFacts, fields.getDictionary(&context));
  EXPECT_TRUE(failed(decodeAcceptedFacts(func, layout)));
}

TEST_F(L1ProofTest, CountsAllowPublicGridConstantButNotProgramId) {
  auto layout = *KernelLayout::get(func);
  Builder b(&context);
  for (unsigned index : {4u, 7u, 8u, 9u, 10u, 11u, 12u}) {
    auto facts = persistent();
    facts.logicalPrograms = func.getArgument(index);
    bool allowed = index < 10;
    EXPECT_EQ(succeeded(publishAcceptedFacts(func, facts)), allowed);
    ASSERT_TRUE(succeeded(publishAcceptedFacts(func, persistent())));
    for (StringRef field :
         {"logical_programs", "persistent_steps", "row_tasks"}) {
      replaceField(field, b.getDictionaryAttr({b.getNamedAttr(
                              "arg", b.getI32IntegerAttr(index))}));
      EXPECT_EQ(succeeded(decodeAcceptedFacts(func, layout)), allowed);
      ASSERT_TRUE(succeeded(publishAcceptedFacts(func, persistent())));
    }
  }
  auto facts = persistent();
  facts.logicalPrograms = std::next(func.front().begin())->getResult(0);
  facts.persistentSteps = facts.rowTasks = facts.logicalPrograms;
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, facts)));
  EXPECT_TRUE(succeeded(decodeAcceptedFacts(func, layout)));
  // Shared result IDs are valid: every ID must be used, not used exactly once.
  EXPECT_EQ(std::next(func.front().begin())
                ->getAttrOfType<DictionaryAttr>(kValueRoles)
                .size(),
            1u);
  facts.roles.stride = func.getArgument(4);
  EXPECT_TRUE(failed(publishAcceptedFacts(func, facts)));
  replaceField("stride", b.getDictionaryAttr(
                             {b.getNamedAttr("arg", b.getI32IntegerAttr(4))}));
  EXPECT_TRUE(failed(decodeAcceptedFacts(func, layout)));
}

TEST_F(L1ProofTest, FactFailuresExplainTheBrokenObligation) {
  auto layout = *KernelLayout::get(func);
  Builder builder(&context);
  auto expectFailure = [&](StringRef expected) {
    SCOPED_TRACE(expected.str());
    std::string reason;
    EXPECT_TRUE(failed(decodeAcceptedFacts(func, layout, &reason)));
    EXPECT_NE(reason.find(expected.str()), std::string::npos) << reason;
  };
  expectFailure("missing accepted-facts dictionary");
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, persistent())));
  replaceField("logical_programs",
               builder.getDictionaryAttr({builder.getNamedAttr(
                   "arg", builder.getI32IntegerAttr(10))}));
  expectFailure("persistent counts");
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, persistent())));
  replaceField("row_tasks", builder.getDictionaryAttr({builder.getNamedAttr(
                                "result", builder.getStringAttr("missing"))}));
  expectFailure("row_tasks must reference an i32 value");
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, persistent())));
  replaceField("extra", builder.getUnitAttr());
  expectFailure("field count disagrees with the schedule");
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, persistent())));
  // An unreferenced result ID is different from a duplicate role reference.
  std::next(func.front().begin())
      ->setAttr(kValueRoles, builder.getDictionaryAttr({builder.getNamedAttr(
                                 "unused", builder.getI32IntegerAttr(0))}));
  expectFailure("unreferenced value-role ID");
}

TEST_F(L1ProofTest, HandoffDiagnosticsSurviveTheDigestCheckpoint) {
  context.loadDialect<bufferization::BufferizationDialect, scf::SCFDialect,
                      tensor::TensorDialect>();
  module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @flat(%lock: memref<?xi8>, %workspace: memref<?xi8>,
                      %input: memref<?xf32>, %output: memref<?xf32>, %size: i32,
                      %gx: i32, %gy: i32, %gz: i32,
                      %px: i32, %py: i32, %pz: i32)
          attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64} {
        %source = memref.reinterpret_cast %input to offset: [0], sizes: [8], strides: [1]
          : memref<?xf32> to memref<8xf32>
        %dest = memref.reinterpret_cast %output to offset: [0], sizes: [8], strides: [1]
          : memref<?xf32> to memref<8xf32>
        %buffer = memref.alloc() : memref<8xf32>
        memref.copy %source, %buffer : memref<8xf32> to memref<8xf32>
        %tensor = bufferization.to_tensor %buffer restrict writable : memref<8xf32>
        bufferization.materialize_in_destination %tensor in writable %dest
          : (tensor<8xf32>, memref<8xf32>) -> ()
        return
      }
    })mlir",
                                       &context);
  ASSERT_TRUE(module);
  func = *module->getOps<func::FuncOp>().begin();
  Builder builder(&context);
  auto unit = builder.getUnitAttr();
  auto copy = *func.getOps<memref::CopyOp>().begin();
  auto alloc = *func.getOps<memref::AllocOp>().begin();
  auto tensor = *func.getOps<bufferization::ToTensorOp>().begin();
  copy->setAttr("l1_prefetch_ps.load", unit);
  func->setAttr("l1_prefetch_ps.flat", unit);
  func->setAttr("l1_prefetch_ps.accepted", unit);
  AcceptedFacts facts{AccessSchedule::Flat, {}, {}, {}, {}};
  facts.roles.inputs.push_back(func.getArgument(2));
  facts.roles.output = func.getArgument(3);
  facts.roles.size = func.getArgument(4);
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, facts)));
  // Test the handoff boundary directly, not semantic recognition. Rebind after
  // deliberate damage so each inner check is exercised past the digest gate.
  auto bindProof = [&] {
    func->setAttr(
        "l1_prefetch_ps.proof",
        builder.getStringAttr(mlir::hivm::l1PrefetchPSFingerprint(func)));
  };
  bindProof();
  ASSERT_TRUE(succeeded(mlir::hivm::verifyL1PrefetchPSAcceptance(func)));
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &message) {
    llvm::raw_string_ostream stream(diagnostic);
    message.print(stream);
    return success();
  });
  auto expectFailure = [&](StringRef expected) {
    SCOPED_TRACE(expected.str());
    bindProof();
    diagnostic.clear();
    EXPECT_TRUE(failed(mlir::hivm::verifyL1PrefetchPSAcceptance(func)));
    EXPECT_NE(diagnostic.find("L1 pipeline error:"), std::string::npos);
    EXPECT_NE(diagnostic.find(expected.str()), std::string::npos) << diagnostic;
    EXPECT_FALSE(func->hasAttr("program_split.transformed"));
  };
  alloc->setAttr("l1_prefetch_ps.load", unit);
  expectFailure("load marker must name a memref.copy");
  alloc->removeAttr("l1_prefetch_ps.load");
  copy->removeAttr("l1_prefetch_ps.load");
  expectFailure("unexpected selected load count");
  copy->setAttr("l1_prefetch_ps.load", unit);
  alloc->setAttr("l1_prefetch_ps.padding", unit);
  expectFailure("padding guard must contain only a fill and yield");
  alloc->removeAttr("l1_prefetch_ps.padding");
  // Flat and Program both preserve every proved completion store. The
  // handoff must not reintroduce the retired single-output restriction.
  auto store =
      *func.getOps<bufferization::MaterializeInDestinationOp>().begin();
  OpBuilder storeBuilder(store);
  auto duplicate = storeBuilder.clone(*store);
  bindProof();
  EXPECT_TRUE(succeeded(mlir::hivm::verifyL1PrefetchPSAcceptance(func)));
  duplicate->erase();
  // Moving the tensor view under an otherwise valid guard breaks parentage.
  OpBuilder opBuilder(&context);
  opBuilder.setInsertionPoint(tensor);
  Value condition = opBuilder.create<arith::ConstantIntOp>(func.getLoc(), 1, 1);
  auto guard = opBuilder.create<scf::IfOp>(func.getLoc(), condition, false);
  tensor->moveBefore(guard.thenBlock()->getTerminator());
  expectFailure("selected tensor view must be local to the payload");
  tensor->moveBefore(guard);
  guard.erase();
  bindProof();
  EXPECT_TRUE(succeeded(mlir::hivm::verifyL1PrefetchPSAcceptance(func)));

  // Flat still has one common-tile contract. A differently shaped selected
  // allocation must fail at that boundary, before interpreting its roles.
  opBuilder.setInsertionPoint(copy);
  auto other = opBuilder.create<memref::AllocOp>(
      func.getLoc(), MemRefType::get({16}, builder.getF32Type()));
  auto otherCopy =
      opBuilder.create<memref::CopyOp>(func.getLoc(), other, other);
  otherCopy->setAttr("l1_prefetch_ps.load", unit);
  expectFailure("selected buffers must share a memref tile type");
  otherCopy.erase();
  other.erase();

  // Program binds each tile to its input role before the remaining physical
  // handoff checks. An absent source view must be diagnosed, not dereferenced.
  func->removeAttr("l1_prefetch_ps.flat");
  func->setAttr("l1_prefetch_ps.program", unit);
  facts.schedule = AccessSchedule::Program;
  facts.roles.size = {};
  facts.roles.inputStrides.push_back(builder.getIndexAttr(8));
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, facts)));
  bindProof();
  ASSERT_TRUE(succeeded(mlir::hivm::verifyL1PrefetchPSAcceptance(func)));
  Value originalSource = copy.getSource();
  copy->setOperand(0, alloc);
  expectFailure("selected copies must use distinct input roles in the payload");
  copy->setOperand(0, originalSource);
  bindProof();
  EXPECT_TRUE(succeeded(mlir::hivm::verifyL1PrefetchPSAcceptance(func)));
}

TEST_F(L1ProofTest, PreservedPaddingPreflightChecksCloneAvailability) {
  context.loadDialect<bufferization::BufferizationDialect, scf::SCFDialect,
                      tensor::TensorDialect, linalg::LinalgDialect>();
  module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @padding(%lock: memref<?xi8>, %workspace: memref<?xi8>,
                         %input: memref<?xf32>, %output: memref<?xf32>,
                         %rows: index, %pad: f32,
                         %gx: i32, %gy: i32, %gz: i32,
                         %px: i32, %py: i32, %pz: i32)
          attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64} {
        %two = arith.constant 2 : index
        %zero = arith.constant 0.0 : f32
        %padvalue = arith.addf %pad, %zero : f32
        %partial = arith.cmpi slt, %rows, %two : index
        %source = memref.reinterpret_cast %input to offset: [0], sizes: [2, 8], strides: [8, 1]
          : memref<?xf32> to memref<2x8xf32>
        %dest = memref.reinterpret_cast %output to offset: [0], sizes: [2, 8], strides: [8, 1]
          : memref<?xf32> to memref<2x8xf32>
        %buffer = memref.alloc() : memref<2x8xf32>
        scf.if %partial {
          linalg.fill ins(%padvalue : f32) outs(%buffer : memref<2x8xf32>)
        } {l1_prefetch_ps.padding}
        %src = memref.subview %source[0, 0] [%rows, 8] [1, 1]
          : memref<2x8xf32> to memref<?x8xf32, strided<[8, 1]>>
        %dst = memref.subview %buffer[0, 0] [%rows, 8] [1, 1]
          : memref<2x8xf32> to memref<?x8xf32, strided<[8, 1]>>
        memref.copy %src, %dst : memref<?x8xf32, strided<[8, 1]>> to memref<?x8xf32, strided<[8, 1]>>
        %tensor = bufferization.to_tensor %buffer restrict writable : memref<2x8xf32>
        bufferization.materialize_in_destination %tensor in writable %dest
          : (tensor<2x8xf32>, memref<2x8xf32>) -> ()
        return
      }
    })mlir",
                                       &context);
  ASSERT_TRUE(module);
  func = *module->getOps<func::FuncOp>().begin();
  Builder builder(&context);
  auto unit = builder.getUnitAttr();
  auto copy = *func.getOps<memref::CopyOp>().begin();
  auto tensor = *func.getOps<bufferization::ToTensorOp>().begin();
  auto guard = *func.getOps<scf::IfOp>().begin();
  auto fill = cast<linalg::FillOp>(guard.thenBlock()->front());
  auto padValue = *func.getOps<arith::AddFOp>().begin();
  copy->setAttr("l1_prefetch_ps.load", unit);
  copy->setAttr("l1_prefetch_ps.preserve_padding", unit);
  func->setAttr("l1_prefetch_ps.program", unit);
  func->setAttr("l1_prefetch_ps.accepted", unit);
  AcceptedFacts facts{AccessSchedule::Program, {}, {}, {}, {}};
  facts.roles.inputs.push_back(func.getArgument(2));
  facts.roles.output = func.getArgument(3);
  facts.roles.inputStrides.push_back(builder.getIndexAttr(8));
  ASSERT_TRUE(succeeded(publishAcceptedFacts(func, facts)));
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &message) {
    llvm::raw_string_ostream stream(diagnostic);
    message.print(stream);
    return success();
  });
  auto check = [&](StringRef expected = {}) {
    func->setAttr(
        "l1_prefetch_ps.proof",
        builder.getStringAttr(mlir::hivm::l1PrefetchPSFingerprint(func)));
    std::string before = mlir::hivm::l1PrefetchPSFingerprint(func);
    diagnostic.clear();
    EXPECT_EQ(succeeded(mlir::hivm::verifyL1PrefetchPSAcceptance(func)),
              expected.empty());
    if (!expected.empty())
      EXPECT_NE(diagnostic.find(expected.str()), std::string::npos)
          << diagnostic;
    EXPECT_EQ(before, mlir::hivm::l1PrefetchPSFingerprint(func));
    EXPECT_FALSE(func->hasAttr("program_split.transformed"));
  };
  check(); // Cloned computed pad and condition, unchanged argument extent.
  fill->setOperand(0, func.getArgument(5));
  check(); // Function argument intentionally has no mapping entry.
  fill->setOperand(0, std::next(func.front().begin())->getResult(0));
  check(); // Retained constant intentionally has no mapping entry.
  fill->setOperand(0, padValue.getResult());
  guard->removeAttr("l1_prefetch_ps.padding");
  check("program_padding_invalid_initialization");
  guard->setAttr("l1_prefetch_ps.padding", unit);
  padValue->moveAfter(tensor);
  check("program_padding_unavailable_dependency");
  padValue->moveBefore(guard);
  check();
  // Drop both the guard marker and fill to exercise a missing reconstruction,
  // rather than the separate generic malformed-padding-body check.
  guard->removeAttr("l1_prefetch_ps.padding");
  fill.erase();
  check("program_padding_missing_fill_or_tensor");
}

TEST_F(L1ProofTest, PaddingExtentUsesExactEquivalence) {
  OpBuilder b(&context);
  b.setInsertionPoint(func.front().getTerminator());
  auto loc = func.getLoc();
  Value rows = func.getArgument(4);
  Value zero = b.create<arith::ConstantIntOp>(loc, 0, 32);
  Value one = b.create<arith::ConstantIntOp>(loc, 1, 32);
  Value limit = b.create<arith::ConstantIntOp>(loc, 8, 32);
  Value equivalent = b.create<arith::AddIOp>(loc, rows, zero);
  Value wrong = b.create<arith::AddIOp>(loc, rows, one);
  auto tile = MemRefType::get({8, 16}, b.getF32Type());
  SmallVector<OpFoldResult> sizes{rows, b.getIndexAttr(16)};
  AddressEquivalence equality;
  for (auto [extent, accepted] :
       {std::make_pair(equivalent, true), std::make_pair(wrong, false)}) {
    Value predicate =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, extent, limit);
    EXPECT_EQ(initializesPartialRectangle(predicate, sizes, tile, equality),
              accepted);
  }
  // Literal sizes must match too, not only dynamic SSA results.
  sizes[0] = b.getIndexAttr(7);
  for (int64_t value : {7, 6}) {
    Value constant = b.create<arith::ConstantIntOp>(loc, value, 32);
    Value predicate = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                              constant, limit);
    EXPECT_EQ(initializesPartialRectangle(predicate, sizes, tile, equality),
              value == 7);
  }
}

TEST_F(L1ProofTest, SharedAddressDag) {
  OpBuilder b(&context);
  b.setInsertionPoint(func.front().getTerminator());
  auto loc = func.getLoc();
  AddressEquivalence equality;
  Value left = func.getArgument(4), right = left;
  Value step = func.getArgument(5);
  // Repeated queries over shared diamonds exercise one context's memoized DAG.
  // No wall-time threshold or coverage cap is part of the compiler contract.
  for (unsigned i = 0; i < 256; ++i) {
    Value sum = b.create<arith::AddIOp>(loc, left, step);
    Value delta = b.create<arith::SubIOp>(loc, sum, left);
    left = b.create<arith::AddIOp>(loc, left, delta);
    right = b.create<arith::AddIOp>(loc, step, right);
    ASSERT_TRUE(equality.equal(left, right));
    EXPECT_TRUE(equality.equal(delta, step));
  }
  Value wrong = b.create<arith::SubIOp>(loc, right, step);
  EXPECT_FALSE(equality.equal(left, wrong));
}
} // namespace

TEST_F(L1ProofTest, ScalarAccountingChecksEveryKnownWriteTarget) {
  context.loadDialect<linalg::LinalgDialect>();
  module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @scalar(%lock: memref<?xi8>, %workspace: memref<?xi8>,
                        %input: memref<?xf32>, %output: memref<?xf32>,
                        %gx: i32, %gy: i32, %gz: i32,
                        %px: i32, %py: i32, %pz: i32)
          attributes {ascend.memory.pointer_args_noalias} {
        %zero = arith.constant 0 : index
        %value = memref.load %input[%zero] : memref<?xf32>
        %local = memref.alloc() : memref<4xf32>
        memref.copy %input, %local : memref<?xf32> to memref<4xf32>
        linalg.fill ins(%value : f32) outs(%local : memref<4xf32>)
        return
      }
    })mlir",
                                       &context);
  ASSERT_TRUE(module);
  func = *module->getOps<func::FuncOp>().begin();
  auto layout = KernelLayout::get(func);
  ASSERT_TRUE(layout);
  // Establish the same caller premise as the common analysis entry.
  ASSERT_TRUE(
      func->hasAttrOfType<UnitAttr>("ascend.memory.pointer_args_noalias"));
  auto copy = *func.getOps<memref::CopyOp>().begin();
  auto fill = *func.getOps<linalg::FillOp>().begin();
  Value local = copy.getTarget();
  auto check = [&] {
    EffectInventory inventory(func);
    llvm::SmallPtrSet<Operation *, 8> accounted;
    accounted.insert(copy);
    accounted.insert(fill);
    return accountReadOnlyScalars(*layout, inventory, accounted);
  };
  EXPECT_TRUE(check());
  // Merely accounting a copy or fill does not prove readonly GM storage.
  copy.getTargetMutable().assign(func.getArgument(2));
  EXPECT_FALSE(check());
  copy.getTargetMutable().assign(local);
  fill.getOutputsMutable().assign(ValueRange{func.getArgument(2)});
  EXPECT_FALSE(check());
  fill.getOutputsMutable().assign(ValueRange{local});
  EXPECT_TRUE(check());
}

TEST_F(L1ProofTest, ScalarConditionalInheritsOnlyPreservedEnclosingDomain) {
  context.loadDialect<scf::SCFDialect>();
  module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @domain(%pid: i32, %flag: i1) {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %entry = scf.if %flag -> (i32) {
          %quotient = arith.divsi %one, %pid : i32
          scf.yield %quotient : i32
        } else {
          scf.yield %one : i32
        }
        scf.for %iv = %zero to %pid step %one : i32 {
          %delta = scf.if %flag -> (i32) {
            %quotient = arith.divsi %one, %pid : i32
            scf.yield %quotient : i32
          } else {
            scf.yield %one : i32
          }
        }
        return
      }
    })mlir",
                                       &context);
  ASSERT_TRUE(module);
  func = *module->getOps<func::FuncOp>().begin();
  auto loop = *func.getOps<scf::ForOp>().begin();
  auto entry = *func.getOps<scf::IfOp>().begin();
  auto nested = *loop.getBody()->getOps<scf::IfOp>().begin();
  auto prove = [&](Value value, bool preserveLoop) {
    SmallVector<Block *> blocks{&func.front()};
    if (preserveLoop)
      blocks.push_back(loop.getBody());
    DependencyProof proof(func, func.getArguments(), blocks);
    proof.allowScalarConditionals();
    return proof.check(value);
  };
  // Keeping the inner branch does not make a zero-trip peer execute the loop.
  EXPECT_FALSE(prove(nested.getResult(0), false));
  EXPECT_TRUE(prove(nested.getResult(0), true));
  EXPECT_TRUE(prove(entry.getResult(0), false));
  // A genuinely speculatable branch remains usable in a widened domain.
  auto division =
      *nested.getThenRegion().front().getOps<arith::DivSIOp>().begin();
  division.setOperand(1,
                      division.getLhs()); // Constant one, nonzero and not -1.
  EXPECT_TRUE(prove(nested.getResult(0), false));
}
