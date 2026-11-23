//===- L1PrefetchSSBUF.h - Opt-in ready-first consumer release -------------===//
// Included inside the consumer-handoff implementation's anonymous namespace.
// This protocol is deliberately opt-in pending hardware qualification.
static llvm::cl::opt<bool> enableSSBUFRelease(
    "l1-prefetch-trial-ssbuf-release", llvm::cl::Hidden, llvm::cl::init(false),
    llvm::cl::desc("Trial New-L1 SSBUF release with ready-first paired delivery"));
static constexpr StringLiteral kSSBUFProtocol = "program_split.ssbuf_release";
static constexpr StringLiteral kSSBUFPublication = "program_split.ssbuf_publish";
static constexpr StringLiteral kSSBUFMacro = "user.l1_ssbuf_release";

// dav-3510 MIX 1:2 exposes 3 KiB. Independent producers use disjoint 32-byte
// aligned records. Only the first aligned i32 word is read/written: there is no
// compound message whose atomicity would need to be assumed. See the owning
// design's pinned SDK/reference evidence; do not copy the frontend's 6072 limit.
static constexpr int64_t kSSBUFBytes = 3 * 1024;
static constexpr int64_t kSSBUFRecordBytes = 32;

bool isSSBUF(Type type) {
  auto memref = dyn_cast<MemRefType>(type);
  return memref && memref.getMemorySpace() ==
      AddressSpaceAttr::get(type.getContext(), AddressSpace::SSBUF);
}

// Reserve actual storage, not a well-known unowned address. Existing visible
// owners consume complete physical extents. Opaque/indirect ownership rejects
// the trial before any IR mutation. Defined callees are scanned in the module.
FailureOr<int64_t> reserveSSBUF(ModuleOp module) {
  llvm::SmallBitVector occupied(kSSBUFBytes);
  auto walk = module.walk([&](Operation *op) -> WalkResult {
    if (op->hasAttr(kSSBUFProtocol) || op->hasAttr(kSSBUFPublication)) {
      op->emitError("l1_ssbuf_stale_protocol");
      return WalkResult::interrupt();
    }
    if (isa<CustomMacroOp, CustomOp>(op)) {
      op->emitError("l1_ssbuf_opaque_macro_ownership");
      return WalkResult::interrupt();
    }
    if (auto call = dyn_cast<CallOpInterface>(op)) {
      auto symbol = llvm::dyn_cast_if_present<SymbolRefAttr>(call.getCallableForCallee());
      auto callee = symbol ? module.lookupSymbol<func::FuncOp>(symbol) : func::FuncOp{};
      if (!callee || callee.isExternal()) {
        op->emitError("l1_ssbuf_opaque_call_ownership");
        return WalkResult::interrupt();
      }
    }
    if (auto func = dyn_cast<func::FuncOp>(op)) {
      if (llvm::any_of(func.getArgumentTypes(), isSSBUF)) {
        op->emitError("l1_ssbuf_external_storage");
        return WalkResult::interrupt();
      }
    }
    for (Value result : op->getResults()) {
      if (!isSSBUF(result.getType()))
        continue;
      auto ptr = dyn_cast<PointerCastOp>(op);
      APInt address;
      auto type = cast<MemRefType>(result.getType());
      if (!ptr || !type.hasStaticShape() || !type.getLayout().isIdentity() ||
          !matchPattern(ptr.getOperand(0), m_ConstantInt(&address)) ||
          address.isNegative() || address.getActiveBits() > 12) {
        op->emitError("l1_ssbuf_unproved_storage_extent");
        return WalkResult::interrupt();
      }
      if (!isa<IntegerType, FloatType>(type.getElementType())) {
        op->emitError("l1_ssbuf_unproved_storage_extent");
        return WalkResult::interrupt();
      }
      int64_t bytes = (type.getElementTypeBitWidth() + 7) / 8;
      for (int64_t dim : type.getShape()) {
        if (dim <= 0 || bytes > kSSBUFBytes / dim) {
          op->emitError("l1_ssbuf_storage_out_of_range");
          return WalkResult::interrupt();
        }
        bytes *= dim;
      }
      int64_t begin = address.getZExtValue();
      if (bytes <= 0 || begin > kSSBUFBytes - bytes) {
        op->emitError("l1_ssbuf_storage_out_of_range");
        return WalkResult::interrupt();
      }
      occupied.set(begin, begin + bytes);
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return failure();
  for (int64_t start = 0; start <= kSSBUFBytes - 2*kSSBUFRecordBytes;
       start += kSSBUFRecordBytes) {
    bool free = true;
    for (int64_t i = start; i < start + 2*kSSBUFRecordBytes; ++i)
      free &= !occupied.test(i);
    if (free)
      return start;
  }
  module.emitError("l1_ssbuf_storage_exhausted");
  return failure();
}

Value ssbufPointer(OpBuilder &b, Location loc, Value address) {
  auto type = MemRefType::get({}, b.getI32Type(), MemRefLayoutAttrInterface{},
      AddressSpaceAttr::get(b.getContext(), AddressSpace::SSBUF));
  return b.create<PointerCastOp>(loc, type, address);
}
Value ssbufLoad(OpBuilder &b, Location loc, Value pointer) {
  // This read observes another core. It must remain observable before generic
  // canonicalization, including when the terminal poll's result is unused.
  // An annotation on memref.load is insufficient: annotation lowering erases it
  // before greedy dead-code elimination. Use the existing volatile LLVM load.
  Value address = pointer.getDefiningOp<PointerCastOp>().getAddrs().front();
  Value ptr = b.create<LLVM::IntToPtrOp>(
      loc,
      LLVM::LLVMPointerType::get(b.getContext(),
                                 static_cast<unsigned>(AddressSpace::SSBUF)),
      address);
  auto load = b.create<LLVM::LoadOp>(loc, b.getI32Type(), ptr);
  load.setVolatile_(true);
  return load;
}
Value integer32(OpBuilder &b, Location loc, int64_t value) {
  return b.create<arith::ConstantIntOp>(loc, b.getI32Type(), value);
}
Value integer64(OpBuilder &b, Location loc, int64_t value) {
  return b.create<arith::ConstantIntOp>(loc, b.getI64Type(), value);
}
Value asI64(OpBuilder &b, Location loc, Value value) {
  if (value.getType().isIndex())
    return b.create<arith::IndexCastOp>(loc, b.getI64Type(), value);
  if (value.getType().isInteger(64))
    return value;
  return b.create<arith::ExtSIOp>(loc, b.getI64Type(), value);
}

// One bit is enough: the existing AIC->AIV ready event acknowledges this
// record before that AIV can publish again. Consequently no producer can lap
// its consumer. Ordinal arithmetic is widened from the proven i32 stream.
Value epochAt(OpBuilder &b, Location loc, scf::ForOp loop, Value position,
              bool afterIteration) {
  Value ordinal = b.create<arith::SubIOp>(loc, asI64(b, loc, position),
      asI64(b, loc, loop.getLowerBound()));
  ordinal = b.create<arith::DivSIOp>(loc, ordinal,
      asI64(b, loc, loop.getStep()));
  Value bit = b.create<arith::AndIOp>(loc, ordinal, integer64(b, loc, 1));
  bit = b.create<arith::TruncIOp>(loc, b.getI32Type(), bit);
  return afterIteration ? bit : b.create<arith::XOrIOp>(loc, bit, integer32(b,loc,1));
}

// Returns which unserved consumer is ready. When both are ready, choose 0;
// the served mask forces consumer 1 next, so there is no starvation.
Value pollReady(OpBuilder &b, Location loc, Value p0, Value p1,
                Value expected, Value served, bool drain) {
  Value zero = integer32(b, loc, 0), one = integer32(b, loc, 1);
  Value two = integer32(b, loc, 2);
  Value falseValue = b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 0);
  auto poll = b.create<scf::WhileOp>(loc, TypeRange{b.getI1Type()},
                                   ValueRange{falseValue});
  Block *before = new Block();
  poll.getBefore().push_back(before);
  before->addArgument(b.getI1Type(), loc);
  b.setInsertionPointToStart(before);
  Value r0 = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
      ssbufLoad(b, loc, p0), expected);
  Value r1 = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
      ssbufLoad(b, loc, p1), expected);
  if (!drain) {
    Value s0 = b.create<arith::AndIOp>(loc, served, one);
    Value s1 = b.create<arith::AndIOp>(loc, served, two);
    r0 = b.create<arith::AndIOp>(loc, r0,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, s0, zero));
    r1 = b.create<arith::AndIOp>(loc, r1,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, s1, zero));
  }
  Value ready = drain ? Value(b.create<arith::AndIOp>(loc, r0, r1))
                     : Value(b.create<arith::OrIOp>(loc, r0, r1));
  Value wait = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                     ready, falseValue);
  b.create<scf::ConditionOp>(loc, wait, ValueRange{r0});
  Block *after = new Block();
  poll.getAfter().push_back(after);
  after->addArgument(b.getI1Type(), loc);
  b.setInsertionPointToStart(after);
  b.create<scf::YieldOp>(loc, after->getArguments());
  b.setInsertionPointAfter(poll);
  return poll.getResult(0);
}

void readySignal(OpBuilder &b, Location loc, ArrayRef<SyncBlockSetOp> ready,
                 unsigned stream) {
  for (auto signal : ready)
    b.create<SetIntraBlockImmInstrOp>(loc, static_cast<uint64_t>(PIPE::PIPE_MTE1),
        util::intraBlockFlagForSubcore(signal.getStaticFlagId()->getInt(), stream));
}

// Reorder before intra-core GSS. The solver sees the actual control flow and
// owns all L1 reuse/dependency events; no solved local event is moved here.
void servicePair(OpBuilder &b, Location loc, ArrayRef<Delivery> deliveries,
                 ArrayRef<SyncBlockSetOp> ready, Value p0, Value p1, Value epoch) {
  SmallVector<SmallVector<Operation *>> payloads(2);
  for (unsigned stream = 0; stream < deliveries.size(); ++stream) {
    auto d = deliveries[stream];
    for (Operation *op = d.first;; op = op->getNextNode()) {
      payloads[stream].push_back(op);
      if (op == d.last) break;
    }
  }
  Value zero = integer32(b, loc, 0), one = integer32(b, loc, 1);
  Value two = integer32(b, loc, 2);
  auto service = b.create<scf::ForOp>(loc, zero, two, one, ValueRange{zero});
  b.setInsertionPointToStart(service.getBody());
  Value selected = pollReady(b, loc, p0, p1, epoch,
                             service.getRegionIterArgs()[0], false);
  auto choice = b.create<scf::IfOp>(loc, selected, true);
  for (unsigned stream = 0; stream < 2; ++stream) {
    Block *block = stream ? choice.elseBlock() : choice.thenBlock();
    b.setInsertionPoint(block->getTerminator());
    for (Operation *op : payloads[stream])
      op->moveBefore(block->getTerminator());
    readySignal(b, loc, ready, stream);
  }
  b.setInsertionPointAfter(choice);
  Value mask = b.create<arith::SelectOp>(loc, selected, one, two);
  mask = b.create<arith::OrIOp>(loc, service.getRegionIterArgs()[0], mask);
  b.create<scf::YieldOp>(loc, ValueRange{mask});
  b.setInsertionPointAfter(service);
}

struct SSBUFPair {
  func::FuncOp cube, vector;
  scf::ForOp cubeLoop, vectorLoop;
  Handoff handoff;
  SmallVector<SyncBlockWaitOp> releaseWaits, drains;
  SmallVector<SyncBlockSetOp> releaseSets, initials;
  SmallVector<PIPE> releasePipes;
  int64_t startupFlag;
};

LogicalResult collectSSBUFPair(ModuleOp module, SSBUFPair &pair) {
  for (auto func : module.getOps<func::FuncOp>()) {
    if (!func->hasAttr("program_split.transformed")) continue;
    auto kind = queryFuncCoreType(func);
    auto &slot = kind == TFuncCoreType::AIC ? pair.cube : pair.vector;
    if ((kind != TFuncCoreType::AIC && kind != TFuncCoreType::AIV) || slot)
      return func.emitError("l1_ssbuf_requires_one_split_pair");
    slot = func;
  }
  if (!pair.cube || !pair.vector ||
      !pair.cube->getAttrOfType<DictionaryAttr>("program_split.launch") ||
      pair.cube->getAttr("program_split.launch") !=
      pair.vector->getAttr("program_split.launch"))
    return module.emitError("l1_ssbuf_inconsistent_split_pair");
  SmallVector<scf::ForOp> loops;
  pair.cube.walk([&](scf::ForOp loop) {
    bool delivery = false;
    loop.walk([&](L12UBOp copy) {
      delivery |= copy->getParentOfType<scf::ForOp>() == loop;
    });
    if (delivery) loops.push_back(loop);
  });
  if (loops.size() != 1)
    return pair.cube.emitError("l1_ssbuf_requires_one_tile_stream");
  pair.cubeLoop = loops.front();
  if (failed(collectHandoff(pair.cubeLoop, pair.handoff))) return failure();
  for (Operation &op : pair.cubeLoop.getBody()->without_terminator()) {
    auto wait = dyn_cast<SyncBlockWaitOp>(op);
    if (!wait || wait->hasAttr(kL1PrefetchInitDependency) ||
        wait.getPipeAttr().getPipe() != PIPE::PIPE_MTE1) continue;
    PIPE source = wait.getTpipeAttr().getPipe();
    if ((source != PIPE::PIPE_V && source != PIPE::PIPE_MTE3) ||
        !wait.getStaticFlagId() || !wait->isBeforeInBlock(pair.handoff.work) ||
        llvm::is_contained(pair.releasePipes, source))
      return wait.emitError("l1_ssbuf_unmodelled_release");
    pair.releasePipes.push_back(source);
    pair.releaseWaits.push_back(wait);
  }
  pair.startupFlag = pair.handoff.releases.front().getStaticFlagId()->getInt();
  for (auto wait : pair.releaseWaits) {
    int64_t flag = wait.getStaticFlagId()->getInt();
    SmallVector<SyncBlockSetOp> sets;
    pair.vector.walk([&](SyncBlockSetOp set) {
      if (set.getStaticFlagId() && set.getStaticFlagId()->getInt() == flag &&
          set.getTpipeAttr() == wait.getTpipeAttr() &&
          set.getPipeAttr() == wait.getPipeAttr()) sets.push_back(set);
    });
    if (sets.size() != 2)
      return wait.emitError("l1_ssbuf_release_endpoint_count");
    SyncBlockSetOp initial, body;
    for (auto set : sets) {
      if (set->getBlock() == &pair.vector.getBody().front()) initial = set;
      else if (isa<scf::ForOp>(set->getParentOp())) body = set;
    }
    if (!initial || !body)
      return wait.emitError("l1_ssbuf_release_not_balanced");
    auto loop = cast<scf::ForOp>(body->getParentOp());
    if ((pair.vectorLoop && pair.vectorLoop != loop) ||
        !initial->isBeforeInBlock(loop))
      return body.emitError("l1_ssbuf_release_stream_mismatch");
    pair.vectorLoop = loop;
    pair.initials.push_back(initial);
    pair.releaseSets.push_back(body);
    SmallVector<SyncBlockWaitOp> drains;
    pair.cube.walk([&](SyncBlockWaitOp drain) {
      if (drain == wait || drain.getStaticFlagId() != wait.getStaticFlagId() ||
          drain.getTpipeAttr() != wait.getTpipeAttr() ||
          drain.getPipeAttr() != wait.getPipeAttr()) return;
      drains.push_back(drain);
    });
    if (drains.size() != 1 || drains[0]->getBlock() != pair.cubeLoop->getBlock() ||
        !pair.cubeLoop->isBeforeInBlock(drains[0]))
      return wait.emitError("l1_ssbuf_release_drain_mismatch");
    pair.drains.push_back(drains[0]);
  }
  // The initialization acknowledgement reuses one retired cross-core channel.
  // Do not steal an ID reused by another dependency or phase in this function.
  for (auto func : {pair.cube, pair.vector}) {
    auto checked = func.walk([&](Operation *op) -> WalkResult {
      std::optional<IntegerAttr> flag;
      if (auto set = dyn_cast<SyncBlockSetOp>(op)) flag = set.getStaticFlagId();
      else if (auto wait = dyn_cast<SyncBlockWaitOp>(op)) flag = wait.getStaticFlagId();
      else return WalkResult::advance();
      if (!flag) return WalkResult::advance();
      bool releaseId = llvm::any_of(pair.releaseWaits,[&](auto wait) {
        return wait.getStaticFlagId()->getInt()==flag->getInt();
      });
      if (releaseId &&
          !llvm::any_of(pair.releaseWaits,[&](auto item){return item.getOperation()==op;}) &&
          !llvm::any_of(pair.drains,[&](auto item){return item.getOperation()==op;}) &&
          !llvm::any_of(pair.releaseSets,[&](auto item){return item.getOperation()==op;}) &&
          !llvm::any_of(pair.initials,[&](auto item){return item.getOperation()==op;})) {
        op->emitError("l1_ssbuf_release_channel_reused");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (checked.wasInterrupted()) return failure();
  }
  // Each published epoch is acknowledged by the complete existing input-ready
  // protocol, including an inactive consumer. No producer may publish twice
  // without that acknowledgement; this is the one-bit sequence invariant.
  for (auto ready : pair.handoff.ready) {
    SmallVector<SyncBlockWaitOp> waits;
    pair.vector.walk([&](SyncBlockWaitOp wait) {
      if (wait.getStaticFlagId() == ready.getStaticFlagId() &&
          wait.getTpipeAttr() == ready.getTpipeAttr() &&
          wait.getPipeAttr() == ready.getPipeAttr()) waits.push_back(wait);
    });
    if (waits.size()!=1 || waits[0]->getBlock()!=pair.vectorLoop.getBody() ||
        !waits[0]->isBeforeInBlock(pair.releaseSets.front()))
      return pair.vector.emitError("l1_ssbuf_missing_balanced_acknowledgement");
  }
  // Publication is inserted at the loop tail, after all original operations,
  // including scalar control-register restoration. No final reader is moved
  // across it, and no operation remains after it except the loop yield.
  // The accepted stream uses i32 trip arithmetic. Keep that proven domain;
  // widening below cannot overflow and division is by a positive constant.
  for (auto loop : {pair.cubeLoop, pair.vectorLoop}) {
    APInt step;
    if (!loop.getInductionVar().getType().isInteger(32) ||
        !matchPattern(loop.getStep(), m_ConstantInt(&step)) || step.getSExtValue()!=1)
      return loop.emitError("l1_ssbuf_unsupported_stream_counter");
  }
  // Moving a payload must not move scalar definitions used outside it.
  for (auto d : pair.handoff.deliveries)
    for (Operation *op = d.first;; op = op->getNextNode()) {
      for (Value result : op->getResults())
        for (Operation *user : result.getUsers()) {
          Operation *anchor = user;
          while (anchor && anchor->getBlock()!=op->getBlock())
            anchor = anchor->getParentOp();
          if (!anchor || anchor->isBeforeInBlock(d.first) ||
              d.last->isBeforeInBlock(anchor))
            return op->emitError("l1_ssbuf_payload_value_escapes");
        }
      if (op == d.last) break;
    }
  return success();
}

void prepareSSBUFPair(SSBUFPair &pair, int64_t base) {
  auto ctx = pair.cube.getContext();
  OpBuilder b(ctx);
  SmallVector<Value> cubePointers;
  for (auto func : {pair.cube, pair.vector}) {
    b.setInsertionPointToStart(&func.getBody().front());
    auto loc = func.getLoc();
    Value addr = integer64(b, loc, base);
    if (func == pair.vector) {
      Value sub = b.create<GetSubBlockIdxOp>(loc, b.getI64Type());
      addr = b.create<arith::AddIOp>(loc, addr,
          b.create<arith::MulIOp>(loc, sub, integer64(b,loc,kSSBUFRecordBytes)));
    }
    Value ptr = ssbufPointer(b, loc, addr);
    if (func == pair.cube) {
      cubePointers.push_back(ptr);
      cubePointers.push_back(ssbufPointer(b, loc, integer64(b,loc,base+kSSBUFRecordBytes)));
    } else {
      b.setInsertionPoint(pair.initials.front());
      b.create<memref::StoreOp>(loc, integer32(b,loc,1), ptr, ValueRange{});
      b.create<SyncBlockSetOp>(loc, TCoreTypeAttr::get(ctx,TCoreType::VECTOR),
          PipeAttr::get(ctx,PIPE::PIPE_S), PipeAttr::get(ctx,PIPE::PIPE_S),
          b.getI64IntegerAttr(pair.startupFlag));
      b.setInsertionPoint(pair.vectorLoop.getBody()->getTerminator());
      Value epoch = epochAt(b,loc,pair.vectorLoop,pair.vectorLoop.getInductionVar(),true);
      auto macro = b.create<CustomMacroOp>(loc, TypeRange{}, b.getStringAttr(kSSBUFMacro),
          ValueRange{epoch}, ValueRange{ptr}, ValueRange{}, ValueRange{}, UnitAttr{});
      macro->setAttr("hivm.tcore_type",TCoreTypeAttr::get(ctx,TCoreType::VECTOR));
      macro.setInPipe(PIPE::PIPE_S); macro.setOutPipe(PIPE::PIPE_S);
      macro->setAttr("hivm.vf_mode", VFModeAttr::get(ctx, VFMode::SIMD));
      macro->setAttr("symbol",b.getStringAttr(kSSBUFMacro));
      SmallVector<Attribute> slots;
      for (PIPE pipe : pair.releasePipes)
        slots.push_back(SyncEventSlotAttr::get(ctx, PipeAttr::get(ctx,pipe),
            PipeAttr::get(ctx,PIPE::PIPE_S), SyncEventSlotMacroSync::internal, EventAttr{}));
      macro->setAttr("sync_event_slots",b.getArrayAttr(slots));
      macro->setAttr(kSSBUFPublication,b.getUnitAttr());
    }
    func->setAttr(kSSBUFProtocol,b.getI64IntegerAttr(base));
  }
  auto loc = pair.cubeLoop.getLoc();
  b.setInsertionPoint(pair.cubeLoop);
  b.create<SyncBlockWaitOp>(loc,TCoreTypeAttr::get(ctx,TCoreType::CUBE),
      PipeAttr::get(ctx,PIPE::PIPE_S),PipeAttr::get(ctx,PIPE::PIPE_S),
      b.getI64IntegerAttr(pair.startupFlag),Value{});
  b.setInsertionPoint(pair.handoff.work);
  Value epoch = epochAt(b,loc,pair.cubeLoop,pair.cubeLoop.getInductionVar(),false);
  for (unsigned bank = 0; bank < 2; ++bank) {
    auto deliveries = ArrayRef<Delivery>(pair.handoff.deliveries).slice(2*bank,2);
    b.setInsertionPointAfter(deliveries.back().last);
    servicePair(b,loc,deliveries,pair.handoff.ready,cubePointers[0],cubePointers[1],epoch);
  }
  if (pair.handoff.needsInactiveBranch) {
    auto block = new Block();
    pair.handoff.work.getElseRegion().push_back(block);
    b.setInsertionPointToStart(block);
    servicePair(b,loc,{},pair.handoff.ready,cubePointers[0],cubePointers[1],epoch);
    b.create<scf::YieldOp>(loc);
  }
  b.setInsertionPoint(pair.drains.front());
  Value finalPosition = b.create<arith::MaxSIOp>(loc,
      pair.cubeLoop.getUpperBound(),pair.cubeLoop.getLowerBound());
  Value finalEpoch = epochAt(b,loc,pair.cubeLoop,finalPosition,false);
  pollReady(b,loc,cubePointers[0],cubePointers[1],finalEpoch,Value{},true);
  for (auto op : pair.initials) op.erase();
  for (auto op : pair.releaseSets) op.erase();
  for (auto op : pair.releaseWaits) op.erase();
  for (auto op : pair.drains) op.erase();
  for (auto op : pair.handoff.ready) op.erase();
}

LogicalResult lowerSSBUFPublication(func::FuncOp func) {
  auto reservation = func->getAttrOfType<IntegerAttr>(kSSBUFProtocol);
  auto kind = queryFuncCoreType(func);
  if (!reservation || !reservation.getType().isInteger(64) ||
      reservation.getInt()<0 || reservation.getInt()%kSSBUFRecordBytes ||
      reservation.getInt()>kSSBUFBytes-2*kSSBUFRecordBytes ||
      !func->hasAttr("program_split.transformed") ||
      !hacc::utils::isRegBasedArch(func->getParentOfType<ModuleOp>()) ||
      (kind!=TFuncCoreType::AIC && kind!=TFuncCoreType::AIV))
    return func.emitError("l1_ssbuf_invalid_reservation_provenance");
  OpBuilder b(func.getContext());
  SmallVector<CustomMacroOp> publications;
  auto result = func.walk([&](CustomMacroOp macro) -> WalkResult {
    if (!macro->hasAttr(kSSBUFPublication)) return WalkResult::advance();
    auto slots = macro.getSyncEventSlots();
    if (macro.getName() != kSSBUFMacro || macro.getInputs().size()!=1 ||
        !macro.getInputs()[0].getType().isInteger(32) ||
        macro.getOutputs().size()!=1 || !isSSBUF(macro.getOutputs()[0].getType()) ||
        cast<MemRefType>(macro.getOutputs()[0].getType()).getRank()!=0 ||
        !cast<MemRefType>(macro.getOutputs()[0].getType()).getElementType().isInteger(32) ||
        slots.size()!=macro.getSyncRelatedArgs().size() || slots.empty()) {
      macro.emitError("l1_ssbuf_invalid_publication_provenance");
      return WalkResult::interrupt();
    }
    llvm::SmallDenseSet<PIPE> seen;
    for (auto [slot,arg] : llvm::zip(slots,macro.getSyncRelatedArgs())) {
      APInt id;
      if (!slot.getSetPipe() || !slot.getWaitPipe()) {
        macro.emitError("l1_ssbuf_unallocated_completion_event");
        return WalkResult::interrupt();
      }
      PIPE pipe = slot.getSetPipe().getPipe();
      if ((pipe!=PIPE::PIPE_V && pipe!=PIPE::PIPE_MTE3) || !seen.insert(pipe).second ||
          slot.getWaitPipe().getPipe()!=PIPE::PIPE_S ||
          slot.getMacroSync()!=SyncEventSlotMacroSync::internal || slot.getEvent() ||
          !matchPattern(arg,m_ConstantInt(&id)) || id.isNegative() || id.getActiveBits()>3) {
        macro.emitError("l1_ssbuf_unallocated_completion_event");
        return WalkResult::interrupt();
      }
    }
    publications.push_back(macro);
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) return failure();
  for (auto macro : publications) {
    b.setInsertionPoint(macro);
    for (auto [slot,arg] : llvm::zip(macro.getSyncEventSlots(),macro.getSyncRelatedArgs())) {
      // IDs come from the existing macro event allocator, which reserves them
      // against all ordinary local synchronization in this function.
      b.create<SetFlagOp>(macro.getLoc(),slot.getSetPipe(),slot.getWaitPipe(),EventAttr{},arg);
      b.create<WaitFlagOp>(macro.getLoc(),slot.getSetPipe(),slot.getWaitPipe(),EventAttr{},arg);
    }
    b.create<memref::StoreOp>(macro.getLoc(),macro.getInputs()[0],macro.getOutputs()[0],ValueRange{});
    macro.erase();
  }
  return success();
}

struct L1PrefetchPrepareSSBUFPass
    : impl::L1PrefetchPrepareSSBUFBase<L1PrefetchPrepareSSBUFPass> {
  void runOnOperation() override {
    if (!enableSSBUFRelease) return;
    auto module = getOperation();
    bool transformed = false;
    for (auto func : module.getOps<func::FuncOp>())
      transformed |= func->hasAttr("program_split.transformed");
    if (!transformed) return;
    if (!hacc::utils::isRegBasedArch(module)) {
      module.emitError("l1_ssbuf_requires_dav3510_mix");
      return signalPassFailure();
    }
    SSBUFPair pair;
    auto base = reserveSSBUF(module);
    if (failed(base) || failed(collectSSBUFPair(module,pair)))
      return signalPassFailure();
    prepareSSBUFPair(pair,*base);
  }
};
