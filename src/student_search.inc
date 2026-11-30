// Included alongside the CUDA driver ownership types in branch_packet.cpp.
struct SearchTotals {
    std::vector<sts::train::CombatStep> steps;
    std::vector<sts::train::UpperReceipt> rooms;
    std::vector<sts::train::TimeLimitValue> timeLimits;
    CUdeviceptr upperLanes{};
    long long buttons{}, transitions{}, draws{}, forced{}, cutoffs{}, losses{};
    int scoredExits{}, teacherExitRows{}, scoredCuts{}, policies{};
    double maxExitError{}, maxPolicyError{};
    Word digest{14695981039346656037ull};
};
struct RolloutTune {
    int effectBlockDim = 1;
    int effectBlocks = 0;
    int actionBlockDim = 128;
    int inputBlockDim = 64;
    int normalBlockDim = 128;
    int decisionBlockDim = 128;
    int maxWarpBlocks = 0;
    int maxPages = 0;
    int liveBatch = 64;
    int waveLimit = 1;
    sts::train::SearchRaceConfig race{};

    void applyRacePreset(const std::string &name) {
        if (name == "off") {
            race.enabled = 0;
        } else if (name == "paired-precision") {
            race.enabled = sts::train::SearchRaceConfig::pairedPrecision;
        } else if (name == "hq") {
            race.enabled = 1;
            race.w0Normal = 6;
            race.w0Boss = 10;
            race.stepNormal = 256;
            race.stepBoss = 1024;
            race.maxWorldsNormal = 48;
            race.maxWorldsBoss = 160;
            race.maxSurvivorsWave1 = 0;
            race.zElim = 2.0f;
            race.elimMargin = 0.005f;
            race.tieMargin = 0.005f;
        } else if (name == "balanced") {
            race.enabled = 1;
            race.w0Normal = 4;
            race.w0Boss = 6;
            race.stepNormal = 256;
            race.stepBoss = 1024;
            race.maxWorldsNormal = 32;
            race.maxWorldsBoss = 96;
            race.maxSurvivorsWave1 = 0;
            race.zElim = 1.65f;
            race.elimMargin = 0.008f;
            race.tieMargin = 0.008f;
        } else if (name == "fast") {
            race.enabled = 1;
            race.w0Normal = 3;
            race.w0Boss = 5;
            race.stepNormal = 256;
            race.stepBoss = 1024;
            race.maxWorldsNormal = 24;
            race.maxWorldsBoss = 80;
            race.maxSurvivorsWave1 = 0;
            race.zElim = 1.60f;
            race.elimMargin = 0.008f;
            race.tieMargin = 0.01f;
        } else {
            throw std::runtime_error("unknown race preset: " + name);
        }
    }
};
SearchTotals runStudentSearch(Arena &mem, const Module &live, sts::train::CombatTeacher &model,
                              const Roots &packet, int count, int cap, int shards, CUdeviceptr lanes,
                              CUdeviceptr states, CUdeviceptr prefix, CUdeviceptr budgets, CUdeviceptr order,
                              CUdeviceptr worlds, CUdeviceptr storage, CUdeviceptr leases, CUdeviceptr played,
                              CUdeviceptr remaining, CUdeviceptr inventory,
                              CUdeviceptr exits, CUdeviceptr exitCount, sts::train::RealWork real,
                              sts::train::ScoreWork scores, const ResidentRooms &resident, CUdeviceptr made,
                              const sts::train::Checkpoint &cp, sts::train::DeviceTrajectory archive,
                              int physicalPages, const std::vector<int> &sizes, CUdeviceptr rootData,
                              CUdeviceptr origins, CUdeviceptr branchData, const RolloutTune &tune) {
    using namespace sts::train;
    const auto &rooms = resident.module;
    const auto roomStates = resident.states;
    static_assert(selectionStudentTokens == studentSlots);
    const int leaves = count * cap, batch = std::min(physicalPages, studentPacketRows);
    const int tokenCapacity = std::max(studentSlots, batch * normalStudentTokens);
    const int variantCapacity = std::min(2048, batch);
    for (int p : packet.prefixes)
        require((p & (1 << 15)) != 0, "checkpoint requires the split-target action contract");
    const auto pageButtons = mem.allocate(std::size_t(physicalPages) * sizes[11], false);
    const auto pageInputs = mem.allocate(std::size_t(physicalPages) * sizes[10]);
    require(sizes[0] == sizeof(StudentRow) && sizes[1] == sizeof(SearchLeaf) && sizes[2] > 0 && sizes[3] > 0 &&
                sizes[4] == sizeof(TeacherRow) && sizes[5] == sizeof(BattleEntrance) &&
                sizes[6] == sizeof(UpperLane) && sizes[7] == sizeof(SearchQueues) &&
                sizes[8] == sizeof(CombatStep) && sizes[9] == sizeof(RealWork),
            "incompatible student observation ABI");
    unsigned ringSlots = 1;
    while (ringSlots < static_cast<unsigned>(physicalPages)) ringSlots *= 2;
    auto *pageTasks = reinterpret_cast<int *>(mem.allocate(physicalPages * sizeof(int), false));
    const int pageWords = (physicalPages + 31) / 32;
    auto readyPages = [&] {
        return ReadyPages{reinterpret_cast<unsigned *>(mem.allocate(pageWords * sizeof(unsigned))),
                          pageTasks, physicalPages};
    };
    const StudentReady studentReady{
        readyPages(), reinterpret_cast<int *>(mem.allocate(ringSlots * sizeof(int), false)),
        reinterpret_cast<StudentCursor *>(mem.allocate(sizeof(StudentCursor))), ringSlots - 1};
    const BattlePages pool{reinterpret_cast<unsigned *>(mem.allocate(pageWords * sizeof(unsigned), false)),
                           reinterpret_cast<unsigned *>(mem.allocate(count * sizeof(unsigned))),
                           physicalPages, count,
                           reinterpret_cast<unsigned *>(mem.allocate(count * sizeof(unsigned)))};
    const SearchQueues queues{readyPages(), readyPages(), readyPages(), readyPages(), studentReady, shards, pool};
    const auto progress = mem.allocate(leaves * sizeof(SearchLeaf));
    constexpr int exitBatch = 1024, slotsPerOwner = 512;
    const auto memo = allocateExitMemo(mem, count, exitBatch, slotsPerOwner);
    const auto exitRows = reinterpret_cast<CUdeviceptr>(memo.unique);
    const int liveBatch = std::min(leaves, tune.liveBatch);
    const auto teacherRows = mem.allocate(std::size_t(liveBatch) * sizeof(TeacherRow));
    const auto teacherRaw = mem.allocate(std::size_t(liveBatch) * sizes[2] * sizeof(float), false);
    const auto teacherCat = mem.allocate(std::size_t(liveBatch) * sizes[3] * sizeof(int), false);
    struct DispatchCounts {
        int search[12];
        RoomBatch rooms;
        Word studentPackets, studentDecisions;
        ExitShape exitShapes[(exitBatch + exitBlockRows - 1) / exitBlockRows];
    };
    const auto totals = mem.allocate(sizeof(DispatchCounts));
    const auto dispatch = totals + offsetof(DispatchCounts, rooms);
    const auto upperRows = mem.allocate(std::size_t(count) * sizeof(UpperRow), false);
    const auto entranceRows = mem.allocate(std::size_t(count) * sizeof(UpperRow), false);
    const auto entries = mem.allocate(std::size_t(count) * sizeof(BattleEntrance), false);
    const auto entryOwners = mem.allocate(count * sizeof(int), false);
    const auto upperTrace = mem.allocate(std::size_t(count) * real.window.limit * sizeof(UpperReceipt));
    const auto timeLimits = mem.allocate(std::size_t(count) * real.window.limit * sizeof(TimeLimitValue));
    const auto expired = mem.allocate((LimitOpening - LimitLive + 1) * count * sizeof(int), false);
    const auto expiryRows = mem.allocate((LimitOpening - LimitRoom + 1) * count * sizeof(UpperRow), false);
    std::vector<UpperLane> starts(count);
    for (int i = 0; i < count; ++i) {
        const auto &s = packet.rooms.at(resident.slots[i]);
        starts[i] = {s.lane, s.cursor, s.lane.ordinal, s.battleWords.empty() ? ReadyRoom : InBattle,
                     real.window.limit};
    }
    const auto upper = mem.upload(starts);
    const auto observationRows = mem.allocate(std::size_t(liveBatch) * sizeof(TeacherRow));
    const auto observationRaw = mem.allocate(std::size_t(liveBatch) * sizes[2] * sizeof(float), false);
    const auto observationCat = mem.allocate(std::size_t(liveBatch) * sizes[3] * sizeof(int), false);
    const auto observationSizes = mem.allocate(6 * sizeof(int));
    const auto baseViews = archive.observations ? mem.allocate(std::size_t(count) * sizeof(UpperRow), false) : CUdeviceptr{};
    if (archive.observations)
        rooms.run("room_boundary_views", (count + 7) / 8, 8, roomStates, upper, archive.bases, count);
    const auto raw = mem.allocate(std::size_t(batch) * sizes[2] * sizeof(float), false);
    const auto cat = mem.allocate(std::size_t(batch) * sizes[3] * sizeof(int), false);
    std::vector<float> rootInputs(count * 68);
    std::vector<int> growth(count);
    std::vector<int> isBoss(count);
    for (int g = 0; g < int(packet.games.size()); ++g) {
        auto &ctx = packet.contexts[g];
        isBoss[g] = packet.rooms.at(packet.games[g]).room.curRoom == sts::Room::BOSS;
        std::copy(ctx.keys.begin(), ctx.keys.end(), rootInputs.begin() + g * 68 + 64);
        rootInputs[g * 68 + 67] = ctx.run[0];
        growth[g] = std::find(ctx.cards.begin(), ctx.cards.begin() + ctx.inventory.deckCount,
                              int(sts::CardId::RITUAL_DAGGER)) != ctx.cards.begin() + ctx.inventory.deckCount;
    }
    const auto inputs = mem.upload(rootInputs), growing = mem.upload(growth);
    const auto boss = mem.upload(isBoss);
    if (!packet.anchorGames.empty()) {
        for (std::size_t i = 0; i < packet.anchorGames.size(); ++i)
            isBoss[packet.games.size() + i] =
                packet.rooms.at(packet.anchorGames[i]).room.curRoom == sts::Room::BOSS;
        check(cuMemcpyHtoD(boss, isBoss.data(), count * sizeof(int)), "restore anchor room types");
    }
    auto bindings = model.bindStudentInputs(sizes.size() > 12 && sizes[12] != 0);
    auto data = [](const at::Tensor &t) { return reinterpret_cast<CUdeviceptr>(t.data_ptr()); };
    const auto weights = data(bindings);
    const auto work = mem.allocate(sizeof(StudentWork));
    constexpr int variantsPerOwner = 4;
    model.prepareStudentBank(count, count * variantsPerOwner + variantCapacity);
    const auto charges = mem.allocate(std::size_t((batch + 31) / 32) * sizeof(StudentCharges), false);
    PackedStudentModel packed(mem, batch, tokenCapacity, std::filesystem::path(live.filename).parent_path() / "packed-student",
                              model.packedStudentWeights());
    const auto frame = packed.frame;
    auto variantRows = [&](int n, bool clear = false) {
        return reinterpret_cast<PrefixVariant *>(mem.allocate(n * sizeof(PrefixVariant), clear));
    };
    PrefixVariant warm{};
    warm.destination = count;
    const VariantCache variants{variantRows(batch), variantRows(count * variantsPerOwner, true),
        variantRows(variantCapacity), reinterpret_cast<PrefixVariant *>(mem.upload(std::vector<PrefixVariant>{warm})),
        reinterpret_cast<int *>(mem.allocate(batch * sizeof(int), false)), count, variantsPerOwner};

    auto observeBattles = [&](CUdeviceptr owners, int length, int step, bool bootstrap = false) {
        for (int first = 0; first < length; first += liveBatch) {
            const int n = std::min(liveBatch, length - first);
            check(cuMemsetD8Async(observationSizes, 0, 6 * sizeof(int), nullptr), "clear observation widths");
            live.run("rollout_teacher_inputs", n, 128, scores, real, states, storage, lanes, prefix, progress,
                     cap, weights, inventory, boss, observationRows, observationSizes, observationRaw,
                     observationCat, remaining, owners + first * sizeof(int), step, pool);
            if (bootstrap) {
                const auto dimensions = readback<int>(observationSizes, 6);
                auto values = model
                                  .scoreLive(reinterpret_cast<const TeacherRow *>(observationRows), n,
                                             dimensions[1], dimensions[2], 0, dimensions[5] != 0)
                                  .second;
                rooms.run("room_finish_expiry", (n + 7) / 8, 8, roomStates, upper, real.rooms.clock,
                          owners + first * sizeof(int), n, data(values), timeLimits, count, remaining);
            } else
                rooms.run("room_archive_combat", n, 128, archive, observationRows);
        }
    };
    auto timeLimitValues = [&](const RoomBatch &packet) {
        for (int state : {LimitRoom, LimitOpening, LimitLive, LimitAnchor}) {
            const int group = state - LimitLive, len = packet.expired[group];
            if (!len)
                continue;
            require(len > 0 && len <= count, "invalid number of expired owners");
            const auto expiryOwners = expired + std::size_t(group) * count * sizeof(int);
            if (state == LimitRoom || state == LimitOpening) {
                const int view = state - LimitRoom;
                const auto rows = reinterpret_cast<const UpperRow *>(expiryRows) + std::size_t(view) * count;
                const auto &shape = packet.expiredViews[view];
                require(shape.count == len, "incomplete time-limit observations");
                if (state == LimitRoom) {
                    auto value = model.scoreUpper(rows, shape).second;
                    rooms.run("room_finish_expiry", (len + 7) / 8, 8, roomStates, upper, real.rooms.clock,
                              expiryOwners, len, data(value), timeLimits, count, remaining);
                    continue;
                }
                model.enterRooms(rows, shape, count);
                rooms.run("room_write_entrances", len, 64, roomStates, expiryOwners, entries);
                live.run("rollout_enter_battles", (len + 7) / 8, 8, states, made, entries, expiryOwners, len, rootData, origins);
                live.run("rollout_admit_room_roots", len, 64, entries, expiryOwners, len, upper,
                         cp.normalBudget, cp.bossBudget, lanes, prefix, budgets, inventory, inputs, growing,
                         boss, real, scores, worlds, false);
            }
            if (state != LimitAnchor)
                observeBattles(expiryOwners, len, -2, true);
            else
                for (int start = 0; start < len; start += exitBatch) {
                    const int m = std::min(exitBatch, len - start);
                    const auto subset = expiryOwners + start * sizeof(int);
                    live.run("rollout_expired_anchors", (m + 7) / 8, 8, states, subset, m, inventory, exitRows);
                    auto value = model.scoreExits(reinterpret_cast<const ExitRow *>(exitRows), m);
                    rooms.run("room_finish_expiry", (m + 7) / 8, 8, roomStates, upper, real.rooms.clock, subset,
                              m, data(value), timeLimits, count, remaining);
                }
        }
    };
    live.run("rollout_open_games", 1, 1, real.window, int(packet.games.size()));
    live.run("rollout_open_pages", (pageWords + 127) / 128, 128, pool);
    const auto previousDelivery = mem.allocate(sizeof(int));
    const auto service = mem.allocate(sizeof(SearchService));
    auto finishGames = [&](CUstream s, CUdeviceptr successors) {
        live.runOn(s, "rollout_finish_decision", successors ? count : std::min(count, 32), 128, real, scores,
                   states, leases, progress, played, worlds, budgets, cap, remaining, inventory, exits, upper, successors);
    };
    const bool precision = tune.race.enabled == sts::train::SearchRaceConfig::pairedPrecision;
    const char *reduceKernel = precision ? "rollout_reduce_paired_precision" : "rollout_reduce_ready";
    if (precision)
        require(live.functions.count(reduceKernel), "paired-precision needs a matching live.cubin");
    auto preparePacket = [&](CUstream stream, CUgraphConditionalHandle flag, CUgraphConditionalHandle drain) {
        live.runOn(stream, reduceKernel, std::min(count, 32), 128, scores, cap, budgets, order, remaining,
                   boss, pool, tune.race);
        check(cuMemsetD8Async(totals, 0, sizeof(DispatchCounts), stream), "clear packet counts");
        live.runOn(stream, "rollout_teacher_inputs", liveBatch, 128, scores, real, states, storage, lanes, prefix,
                 progress, cap, weights, inventory, boss, teacherRows, totals + 5 * sizeof(int), teacherRaw,
                 teacherCat, remaining, CUdeviceptr{}, 0, pool);
        finishGames(stream, CUdeviceptr{});
        check(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(memo.rawCount), 0, 1, stream), "clear exit count");
        check(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(memo.table), ~0u, 2 * exitBatch, stream), "clear exit lookup");
        live.runOn(stream, "rollout_ready_exits", exitBatch, 128, scores, exits, shards, memo.raw, memo.rawCount);
        live.runOn(stream, "rollout_key_exits", exitBatch / 4, 128, memo, inventory);
        live.runOn(stream, "rollout_lookup_exits", exitBatch / 4, 128, memo, totals + 4 * sizeof(int),
                   scores, budgets, remaining, real.rooms);
        live.runOn(stream, "rollout_exit_shapes", exitBatch / 4, 128, memo.unique, totals + 4 * sizeof(int),
                   inventory, totals + offsetof(DispatchCounts, exitShapes));
        live.runOn(stream, "rollout_remaining", 1, 1, remaining, totals, real.rooms.published);
        rooms.runOn(stream, "room_prepare", (count + 7) / 8, 8, roomStates, upper, upperRows, dispatch, entryOwners,
                  entranceRows, count, remaining, real.rooms.clock, expired, expiryRows);
        rooms.runOn(stream, "room_packet_condition", 1, 1, flag, drain, totals, dispatch, previousDelivery);
        check(cuMemcpyDtoDAsync(totals + offsetof(DispatchCounts, studentPackets),
                               work + offsetof(StudentWork, packets), 2 * sizeof(Word), stream),
              "publish cumulative device student counts");
    };
    auto ruleBatches = [&] {
        auto *counts = reinterpret_cast<unsigned *>(mem.allocate(8 * sizeof(unsigned)));
        auto tasks = [&] { return reinterpret_cast<int *>(mem.allocate(physicalPages * sizeof(int), false)); };
        return RuleBatches{{counts, tasks(), counts + 4},
                           {counts + 1, tasks(), counts + 5},
                           {counts + 2, tasks(), counts + 6},
                           {counts + 3, tasks(), counts + 7}};
    };
    const auto independentRules = ruleBatches(), packetRules = ruleBatches();
    const int pageBlocks = (physicalPages + 127) / 128;
    const int actionThreads = tune.actionBlockDim;
    const int actionBlocks = std::min((physicalPages + actionThreads - 1) / actionThreads,
                                      live.residentBlocks("rollout_start_search_actions", actionThreads));
    const int effectThreads = tune.effectBlockDim;
    const int effectBlocks =
        tune.effectBlocks > 0 ? tune.effectBlocks : live.residentBlocks("rollout_continue_effects", effectThreads);
    const int normalThreads = tune.normalBlockDim;
    const int normalWarpsPerBlock = std::max(1, normalThreads / 32);
    int normalBlocks = std::min((physicalPages + normalWarpsPerBlock - 1) / normalWarpsPerBlock,
                                live.residentBlocks("rollout_normal_search_decisions", normalThreads));
    const int decisionThreads = tune.decisionBlockDim;
    const int decisionWarpsPerBlock = std::max(1, decisionThreads / 32);
    int decisionBlocks = std::min((physicalPages + decisionWarpsPerBlock - 1) / decisionWarpsPerBlock,
                                  live.residentBlocks("rollout_search_decisions", decisionThreads));
    if (tune.maxWarpBlocks > 0) {
        normalBlocks = std::min(normalBlocks, tune.maxWarpBlocks);
        decisionBlocks = std::min(decisionBlocks, tune.maxWarpBlocks);
    }
    const int inputThreads = tune.inputBlockDim;
    const int inputBlocks = std::min(batch, live.residentBlocks("rollout_student_inputs", inputThreads));
    std::cout << "launch_config effect_threads=" << effectThreads << " effect_blocks=" << effectBlocks
              << " action_threads=" << actionThreads << " action_blocks=" << actionBlocks
              << " input_threads=" << inputThreads << " input_blocks=" << inputBlocks
              << " decision_threads=" << decisionThreads << " decision_blocks=" << decisionBlocks
              << " normal_threads=" << normalThreads << " normal_blocks=" << normalBlocks
              << " live_batch=" << liveBatch << " wave_limit=" << tune.waveLimit
              << " race=" << tune.race.enabled
              << " max_depth=" << tune.race.maxDepth << " max_turns=" << tune.race.maxTurns << '\n';
    auto runRules = [&](GraphBody &body, RuleBatches batches) {
        const auto committed = body.condition();
        const auto successors = mem.allocate(count * sizeof(int), false);
        const auto roots = body.condition(), seeds = body.condition(), actions = body.condition();
        const auto effects = body.condition(), normal = body.condition(), decisions = body.condition();
        const auto reduce = body.condition();
        body.kernels([&](CUstream s) {
            check(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(batches.actions.count), 0, 8, s),
                  "clear rule batches");
            live.runOn(s, "rollout_collect_rule_stages", pageBlocks, 128, queues.rules, queues.effects,
                       queues.normal, queues.decisions, batches);
            rooms.runOn(s, "room_select_rule_stages", 1, 32, roots, seeds, actions, effects, normal, decisions,
                        committed, reduce, real.head, real.window.open, scores.rootHead, pool, batches);
        });
        // The service phases own disjoint work. Fork each from the same snapshot.
        auto job = [&](CUgraphConditionalHandle flag, auto launch) {
            auto parent = body;
            auto child = parent.branch(flag, CU_GRAPH_COND_TYPE_IF);
            child.kernels(launch);
            return parent.last;
        };
        const auto advanced = job(committed, [&](CUstream s) {
            live.runOn(s, "rollout_apply_real", (count + 7) / 8, 8, real, states, lanes, prefix, remaining, successors);
            finishGames(s, successors);
        });
        const auto reduced = job(reduce, [&](CUstream s) {
            live.runOn(s, reduceKernel, std::min(count, 32), 128, scores, cap, budgets, order, remaining,
                       boss, pool, tune.race);
        });
        const auto opened = job(roots, [&](CUstream s) {
            live.runOn(s, "rollout_open_search_roots", (count + 31) / 32, 32, lanes, states, prefix, budgets,
                       order, worlds, cap, remaining, pool, real, scores, boss, tune.race);
        });
        const auto seeded = job(seeds, [&](CUstream s) {
            live.runOn(s, "rollout_seed_worlds", (physicalPages + 31) / 32, 32, lanes, states, prefix,
                       order, cap, storage, leases, progress, queues, branchData, scores.slotSpec, int(tune.race.enabled && !precision));
        });
        const auto started = job(actions, [&](CUstream s) {
            live.runOn(s, "rollout_start_search_actions", actionBlocks, actionThreads, batches.actions, storage, progress,
                       played, queues, tune.race.maxDepth, tune.race.maxTurns);
        });
        const auto settled = job(effects, [&](CUstream s) {
            live.runOn(s, "rollout_continue_effects", effectBlocks, effectThreads, batches.effects,
                       storage, progress, queues, tune.race.maxDepth, tune.race.maxTurns);
        });
        const auto observed = job(decisions, [&](CUstream s) {
            live.runOn(s, "rollout_search_decisions", decisionBlocks, decisionThreads, batches.decisions, storage,
                       progress, leases, pageButtons, inventory, exits, exitCount, real.window.anchorCount, cap,
                       budgets, remaining, queues, scores, tune.race.maxDepth, tune.race.maxTurns);
        });
        const auto hands = job(normal, [&](CUstream s) {
            live.runOn(s, "rollout_normal_search_decisions", normalBlocks, normalThreads, batches.normal, storage,
                       progress, pageButtons, queues);
        });
        body.join({advanced, reduced, opened, seeded, started, settled, hands, observed});
    };
    StudentDeviceGraph ruleGraph([&](GraphBody &root, StudentDeviceGraph &) {
        const auto flag = root.condition();
        auto condition = [&](CUstream s) {
            rooms.runOn(s, "room_rule_service_condition", 1, 32, flag, real.window.open, real.head,
                        scores.rootHead, queues, service);
        };
        root.kernels(condition);
        auto sweep = root.branch(flag, CU_GRAPH_COND_TYPE_WHILE);
        runRules(sweep, independentRules);
        sweep.kernels(condition);
    });
    StudentDeviceGraph packetGraph([&](GraphBody &root, StudentDeviceGraph &engine) {
        const auto outer = root.condition();
        root.kernels([&](CUstream s) {
            rooms.runOn(s, "room_begin_search_service", 1, 1, outer, service, totals);
        });
        auto epoch = root.branch(outer, CU_GRAPH_COND_TYPE_WHILE);
        auto ruleSweep = epoch;
        runRules(ruleSweep, packetRules);
        // Drain model packets while the sibling rule sweep can still be running.
        const auto drain = epoch.condition();
        epoch.kernels([&](CUstream s) { rooms.runOn(s, "room_begin_student_drain", 1, 1, drain); });
        auto pass = epoch.branch(drain, CU_GRAPH_COND_TYPE_WHILE);
        pass.kernels([&](CUstream s) {
            check(cuMemsetD8Async(work, 0, offsetof(StudentWork, wave), s), "clear student dispatch");
            check(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(frame.totals), 0, 6, s), "clear student frame");
            live.runOn(s, "rollout_collect_students", (physicalPages + 127) / 128, 128, studentReady);
            live.runOn(s, "rollout_student_charges", (batch + 127) / 128, 128, studentReady, progress, growing,
                       cap, batch, charges);
            live.runOn(s, "rollout_admit_student_packet", 1, studentAdmissionThreads, studentReady, charges, batch,
                       tokenCapacity, variantCapacity, work);
            live.runOn(s, "rollout_student_inputs", inputBlocks, inputThreads, queues, progress, storage, weights, inventory,
                       inputs, growing, cap, frame, work, raw, cat, pageInputs, real.window.position, pageButtons, variants);
            live.runOn(s, "rollout_student_variants", 1, 1, frame, work, variants, memo.scopes, studentReady);
        });
        const auto altered = pass.condition();
        pass.kernels([&](CUstream s) { rooms.runOn(s, "room_student_group_condition", 1, 1, altered, work, 5); });
        auto refresh = pass.branch(altered, CU_GRAPH_COND_TYPE_WHILE);
        refresh.kernels([&](CUstream s) { live.runOn(s, "rollout_load_variant", 1, 1, variants, work); });
        engine.model(refresh, [&] { return model.updateVariantPrefix(variants.input); });
        refresh.kernels([&](CUstream s) { rooms.runOn(s, "room_next_student_tile", 1, 1, altered, work, 5, 1); });

        CUgraphConditionalHandle grid[4];
        for (auto &handle : grid) handle = pass.condition();
        pass.kernels([&](CUstream s) {
            rooms.runOn(s, "room_student_grid", 1, 1, grid[0], grid[1], grid[2], grid[3], frame.totals);
        });
        std::vector<CUgraphNode> completed;
        for (int i = 0; i < 4; ++i) {
            auto parent = pass;
            auto selected = parent.branch(grid[i], CU_GRAPH_COND_TYPE_IF);
            const int rows = std::min(batch, studentGridRows[i]);
            selected.kernels([&](CUstream s) {
                packed.forward(s, pageInputs, rows);
                live.runOn(s, "rollout_student_choose", (rows + 31) / 32, 32, queues, progress, frame, pageButtons,
                           tune.race.maxDepth);
            });
            completed.push_back(parent.last);
        }
        pass.join(completed);
        const auto deliver = pass.condition();
        pass.kernels([&](CUstream s) {
            rooms.runOn(s, "room_student_delivery", 1, 1, drain, deliver, work, service, tune.waveLimit);
        });
        auto harvest = pass.branch(deliver, CU_GRAPH_COND_TYPE_IF);
        harvest.kernels([&](CUstream s) { preparePacket(s, outer, drain); });
        epoch.join({ruleSweep.last, epoch.last});
        epoch.kernels([&](CUstream s) {
            rooms.runOn(s, "room_continue_search_service", 1, 32, outer, real.window.open, real.head,
                        scores.rootHead, queues, service);
        });
    });
    SearchStream rules, continuation;
    PinnedReceipt<DispatchCounts> mailbox;
    SearchTotals result;
    int consumedRooms = 0;
    Word packets = 0, studentDecisions = 0, hostReceipts = 0;
    auto nextReport = std::chrono::steady_clock::now() + std::chrono::minutes(1);
    for (;;) {
        check(cuMemsetD32Async(service + offsetof(SearchService, teacherOwnsReceipt), 0, 2, nullptr),
              "release teacher buffers to collector");
        rules.afterDefault([&](CUstream s) { ruleGraph.launch(s); });
        packetGraph.launch();
        // Queue the continuation before the CPU receives anything. One graph
        // instance owns the FIFO, packed frame and variant prefix bank in order.
        // The frozen receipt and its teacher rows are exclusive to this stream.
        continuation.afterDefault([&](CUstream s) {
            check(cuMemsetD32Async(service + offsetof(SearchService, teacherOwnsReceipt), 1, 1, s),
                  "reserve published buffers for teacher");
            packetGraph.launch(s);
        });
        const auto &receipt = mailbox.receive(totals);
        const auto &size = receipt.search;
        packets = receipt.studentPackets;
        studentDecisions = receipt.studentDecisions;
        ++hostReceipts;
        if ((hostReceipts & 127) == 0 && std::chrono::steady_clock::now() >= nextReport) {
            std::cout << "student_decisions=" << studentDecisions << " device_student_packets=" << packets
                      << " host_receipts=" << hostReceipts << " combat_policies=" << result.policies << std::endl;
            nextReport = std::chrono::steady_clock::now() + std::chrono::minutes(1);
        }
        const int readyRooms = size[11] - consumedRooms;
        require(!size[3] || readyRooms || size[4] || size[5] || receipt.rooms.policy.count ||
                    receipt.rooms.battle.count || std::any_of(std::begin(receipt.rooms.expired),
                        std::end(receipt.rooms.expired), [](int n){return n != 0;}),
                "host received a student-only packet");
        require(readyRooms >= 0 && readyRooms <= count, "invalid room delivery count");
        if (readyRooms) {
            if (archive.observations)
                observeBattles(reinterpret_cast<CUdeviceptr>(real.rooms.jobs) + consumedRooms * sizeof(int),
                               readyRooms, -1);
            rooms.run("room_settle", (readyRooms + 7) / 8, 8, roomStates, real.rooms, consumedRooms, readyRooms,
                      CUdeviceptr{});
            rooms.run("room_accept", (readyRooms + 7) / 8, 8, roomStates, real.rooms, upper, consumedRooms,
                      readyRooms, upperTrace, count, remaining, real.window.initialPending);
            consumedRooms += readyRooms;
        }
        const auto &policy = receipt.rooms.policy;
        if (policy.count) {
            require(policy.count <= count && policy.actions > 0 && policy.actions <= 198,
                    "invalid room policy packet");
            if (archive.observations)
                rooms.run("room_archive_upper", policy.count, 128, archive, upperRows, -1);
            auto [logp, values] = model.scoreUpper(reinterpret_cast<const UpperRow *>(upperRows), policy);
            rooms.run("room_choose", policy.count, 64, roomStates, upper, upperRows, data(logp), data(values),
                      upperTrace, real.window.behavior, count, policy.count, remaining,
                      real.window.initialPending, real.rooms.clock);
        }
        const auto &opening = receipt.rooms.battle;
        if (opening.count) {
            require(opening.count <= count, "invalid room entrance packet");
            if (archive.observations)
                rooms.run("room_archive_bases", opening.count, 128, archive, entranceRows, CUdeviceptr{});
            live.run("rollout_exit_scope", (opening.count + 63) / 64, 64, memo, entryOwners, opening.count);
            model.enterRooms(reinterpret_cast<const UpperRow *>(entranceRows), opening, count);
            rooms.run("room_write_entrances", opening.count, 64, roomStates, entryOwners, entries);
            live.run("rollout_enter_battles", (opening.count + 7) / 8, 8, states, made, entries, entryOwners,
                     opening.count, rootData, origins);
            live.run("rollout_admit_room_roots", opening.count, 64, entries, entryOwners, opening.count, upper,
                     cp.normalBudget, cp.bossBudget, lanes, prefix, budgets, inventory, inputs, growing, boss,
                     real, scores, worlds, true);
        }
        require(!size[0] && size[3] >= 0, "student packet leaked to host dispatch");
        const int done = size[4];
        require(done >= 0 && done <= exitBatch, "invalid exit value packet");
        if (done) {
            auto *batchRows = reinterpret_cast<const ExitRow *>(exitRows);
            ExitShape merged{};
            for (int first = 0; first < done; first += exitBlockRows) {
                const auto &shape = receipt.exitShapes[first / exitBlockRows];
                require(shape.resources >= 3 && shape.resources <= 8 + shape.relics, "invalid exit resource width");
                merged.relics = std::max(merged.relics, shape.relics);
                merged.resources = std::max(merged.resources, shape.resources);
                merged.changed |= shape.changed;
            }
            auto values = model.scoreExits(batchRows, done, false, &merged);
#ifdef STS_VERIFY_MODEL
            auto independent = model.scoreExits(batchRows, done, true);
            auto diff = (values - independent).abs().max().item<double>();
            require(diff < 0.0001, "online exit differs from full teacher");
            result.maxExitError = std::max(result.maxExitError, diff);
#endif
            live.run("rollout_publish_exits", exitBatch / 4, 128, memo, data(values), scores, budgets,
                     remaining, real.rooms);
            result.teacherExitRows += done;
        }
        const int liveRows = size[5];
        if (liveRows) {
            require(liveRows <= liveBatch && size[6] <= 3 * teacherCards && size[7] <= 96 && size[8] > 0 &&
                        size[8] <= 198 && size[9] <= liveRows,
                    "invalid live teacher packet");
            auto *ptr = reinterpret_cast<const TeacherRow *>(teacherRows);
            if (archive.observations && liveRows > size[9])
                rooms.run("room_archive_combat", liveRows, 128, archive, teacherRows);
            const bool policy = size[9] < liveRows;
            auto [logp, values] =
                model.scoreLive(ptr, liveRows, size[6], size[7], policy ? size[8] : 0, size[10] != 0);
#ifdef STS_VERIFY_MODEL
            auto [full, fullValue] =
                model.scoreLive(ptr, liveRows, size[6], size[7], size[8], size[10] != 0, true);
            double error = (values - fullValue).abs().max().item<double>();
            if (policy) {
                auto finite = logp.isfinite();
                require(at::equal(finite, full.isfinite()), "live teacher legal mask changed");
                error = std::max(error, (logp - full).masked_select(finite).abs().max().item<double>());
            }
            require(error < 0.001, "live teacher prefix differs from full sequence");
            result.maxPolicyError = std::max(result.maxPolicyError, error);
#endif
            live.run("rollout_teacher_choose", liveRows, 32, scores, real, lanes, budgets, teacherRows,
                     policy ? data(logp) : CUdeviceptr{}, data(values), remaining);
            result.scoredCuts += size[9];
            result.policies += liveRows - size[9];
        }
        timeLimitValues(receipt.rooms);
        rooms.run("room_return_teacher_receipt", 1, 1, service);
        continuation.joinDefault();
        if (!size[3])
            break;
    }
    rules.finish();
    continuation.finish();
    const auto overlap = readback<SearchService>(service, 1).front();
    std::cout << "student_packets_during_teacher_receipts=" << overlap.overlapPackets
              << " student_decisions_during_teacher_receipts=" << overlap.overlapDecisions << std::endl;
    result.scoredExits = static_cast<int>(readback<Word>(reinterpret_cast<CUdeviceptr>(memo.delivered), 1).front());
    std::cout << "exit_rows=" << result.scoredExits << " teacher_exit_rows=" << result.teacherExitRows << std::endl;
    if (archive.observations) {
        rooms.run("room_boundary_views", (count + 7) / 8, 8, roomStates, upper, baseViews, count);
        rooms.run("room_archive_upper", count, 128, archive, baseViews, real.window.limit);
        rooms.run("room_archive_bases", count, 128, archive, baseViews, upper);
        const auto tailSizes = mem.allocate(2 * sizeof(int));
        const auto combatTail = mem.allocate(count * sizeof(int), false);
        rooms.run("room_archive_tail_owners", (count + 63) / 64, 64, baseViews, upper, count,
                  tailSizes, combatTail, entryOwners);
        const auto sizes = readback<int>(tailSizes, 2);
        if (const int n = sizes[1]) {
            const auto ids = entryOwners;
            rooms.run("room_write_entrances", n, 64, roomStates, ids, entries);
            live.run("rollout_enter_battles", (n + 7) / 8, 8, states, made, entries, ids, n, rootData, origins);
            live.run("rollout_admit_room_roots", n, 64, entries, ids, n, upper, cp.normalBudget, cp.bossBudget,
                     lanes, prefix, budgets, inventory, inputs, growing, boss, real, scores, worlds, false);
        }
        if (sizes[0])
            observeBattles(combatTail, sizes[0], real.window.limit);
    }
    for (const auto &leaf : readback<SearchLeaf>(progress, leaves)) {
        if (!leaf.depth)
            continue;
        require(leaf.depth == 1 + leaf.forced + leaf.draws && leaf.transitions <= leaf.depth &&
                    (leaf.outcome != int(sts::Outcome::UNDECIDED) || leaf.cut),
                "incomplete search leaf");
        for (auto v : {leaf.depth, leaf.transitions, leaf.draws, leaf.outcome})
            result.digest = (result.digest ^ unsigned(v)) * 1099511628211ull;
    }
    result.steps = readback<CombatStep>(reinterpret_cast<CUdeviceptr>(real.window.steps),
                                        std::size_t(count) * real.window.limit);
    result.upperLanes = upper;
    result.rooms = readback<UpperReceipt>(upperTrace, std::size_t(count) * real.window.limit);
    result.timeLimits = readback<TimeLimitValue>(timeLimits, std::size_t(count) * real.window.limit);
    int advancedBeforeValue = 0;
    for (const auto &step : result.steps) {
        advancedBeforeValue += step.advancedBeforeValue;
        result.buttons += step.buttons;
        result.draws += step.draws;
        result.forced += step.forced;
        result.transitions += step.moves;
        result.losses += step.losses;
        result.cutoffs += step.cuts;
    }
    std::cout << "real_successors_before_teacher=" << advancedBeforeValue << std::endl;
    require(studentDecisions == static_cast<Word>(result.draws), "device student draw count differs from search leaves");
    std::cout << "device_student_packets=" << packets << " student_decisions=" << studentDecisions
              << " host_receipts=" << hostReceipts << " student_only_host_receipts=0" << std::endl;
    return result;
}
