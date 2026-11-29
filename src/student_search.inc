// Included alongside the CUDA driver ownership types in branch_packet.cpp.
struct SearchTotals {
    std::vector<sts::train::CombatStep> steps;
    std::vector<sts::train::UpperReceipt> rooms;
    std::vector<sts::train::TimeLimitValue> timeLimits;
    CUdeviceptr upperLanes{};
    long long buttons{}, transitions{}, draws{}, forced{}, cutoffs{}, losses{};
    int scoredExits{}, scoredCuts{}, policies{};
    double maxExitError{}, maxPolicyError{};
    Word digest{14695981039346656037ull};
};
SearchTotals runStudentSearch(Arena &mem, const Module &live, sts::train::CombatTeacher &model,
                              const Roots &packet, int count, int cap, int shards, CUdeviceptr lanes,
                              CUdeviceptr states, CUdeviceptr prefix, CUdeviceptr budgets, CUdeviceptr order,
                              CUdeviceptr worlds, CUdeviceptr storage, CUdeviceptr leases, CUdeviceptr played,
                              CUdeviceptr remaining, CUdeviceptr heads, CUdeviceptr next, CUdeviceptr inventory,
                              CUdeviceptr exits, CUdeviceptr exitCount, sts::train::RealWork real,
                              sts::train::ScoreWork scores, const ResidentRooms &resident, CUdeviceptr made,
                              const sts::train::Checkpoint &cp, sts::train::RolloutFile *archive,
                              int physicalPages) {
    using namespace sts::train;
    const auto &rooms = resident.module;
    const auto roomStates = resident.states;
    const int leaves = count * cap, batch = std::min(leaves, 256);
    for (int p : packet.prefixes)
        require((p & (1 << 15)) != 0, "checkpoint requires the split-target action contract");
    const auto abi = mem.allocate(10 * sizeof(int));
    live.run("rollout_student_layout", 1, 1, abi);
    const auto sizes = readback<int>(abi, 10);
    require(sizes[0] == sizeof(StudentRow) && sizes[1] == sizeof(SearchLeaf) && sizes[2] > 0 && sizes[3] > 0 &&
                sizes[4] == sizeof(TeacherRow) && sizes[5] == sizeof(BattleEntrance) &&
                sizes[6] == sizeof(UpperLane) && sizes[7] == sizeof(SearchQueues) &&
                sizes[8] == sizeof(CombatStep) && sizes[9] == sizeof(RealWork),
            "incompatible student observation ABI");
    const auto studentHeads = mem.allocate(shards * sizeof(Word)),
               studentNext = mem.allocate(leaves * sizeof(int), false);
    const BattlePages pool{reinterpret_cast<Word *>(mem.allocate(shards * sizeof(Word))),
                           reinterpret_cast<Word *>(mem.allocate(shards * sizeof(Word))),
                           reinterpret_cast<int *>(mem.allocate(physicalPages * sizeof(int), false)),
                           physicalPages, shards};
    const SearchQueues queues{reinterpret_cast<Word *>(heads),
                              reinterpret_cast<Word *>(studentHeads),
                              reinterpret_cast<int *>(next),
                              reinterpret_cast<int *>(studentNext),
                              shards,
                              pool};
    const auto progress = mem.allocate(leaves * sizeof(SearchLeaf)),
               rows = mem.allocate(batch * sizeof(StudentRow), false);
    const int exitBatch = std::min(128, leaves);
    const auto exitRows = mem.allocate(exitBatch * sizeof(ExitRow), false);
    const int liveBatch = std::min(leaves, 32);
    const auto teacherRows = mem.allocate(std::size_t(liveBatch) * sizeof(TeacherRow));
    const auto teacherRaw = mem.allocate(std::size_t(liveBatch) * sizes[2] * sizeof(float), false);
    const auto teacherCat = mem.allocate(std::size_t(liveBatch) * sizes[3] * sizeof(int), false);
    struct DispatchCounts {
        int search[12];
        RoomBatch rooms;
    };
    const auto totals = mem.allocate(sizeof(DispatchCounts));
    const auto dispatch = totals + offsetof(DispatchCounts, rooms);
    const auto upperRows = mem.allocate(std::size_t(count) * sizeof(UpperRow), false);
    const auto entranceRows = mem.allocate(std::size_t(count) * sizeof(UpperRow), false);
    const auto entries = mem.allocate(std::size_t(count) * sizeof(BattleEntrance), false);
    const auto entryOwners = mem.allocate(count * sizeof(int), false);
    const auto upperTrace = mem.allocate(std::size_t(count) * real.window.limit * sizeof(UpperReceipt));
    const auto timeLimits = mem.allocate(std::size_t(count) * real.window.limit * sizeof(TimeLimitValue));
    const auto expired = mem.allocate(count * sizeof(ExpiredOwner), false);
    const auto expiryShape = mem.allocate(sizeof(UpperShape));
    const auto expiryOwners = mem.allocate(count * sizeof(int), false);
    std::vector<UpperLane> starts(count);
    for (int i = 0; i < count; ++i) {
        const auto &s = packet.rooms.at(resident.slots[i]);
        starts[i] = {s.lane, s.cursor, s.lane.ordinal, s.battleWords.empty() ? ReadyRoom : InBattle,
                     real.window.limit};
    }
    const auto upper = mem.upload(starts);
    std::unique_ptr<PacketCopies> copies;
    const auto observationRows = mem.allocate(std::size_t(liveBatch) * sizeof(TeacherRow));
    const auto observationRaw = mem.allocate(std::size_t(liveBatch) * sizes[2] * sizeof(float), false);
    const auto observationCat = mem.allocate(std::size_t(liveBatch) * sizes[3] * sizeof(int), false);
    const auto observationSizes = mem.allocate(6 * sizeof(int));
    const auto baseViews = archive ? mem.allocate(std::size_t(count) * sizeof(UpperRow)) : CUdeviceptr{};
    if (archive) {
        copies = std::make_unique<PacketCopies>(
            std::max(std::size_t(count) * sizeof(UpperRow), std::size_t(liveBatch) * sizeof(TeacherRow)));
        rooms.run("room_boundary_views", (count + 7) / 8, 8, roomStates, upper, baseViews, count);
        copies->copy<UpperRow>(baseViews, count, [archive](const auto &r) { archive->setBase(r); });
    }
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
    auto options = at::TensorOptions().device(at::Device(at::kCUDA, 0));
    auto features = at::zeros({batch, studentSlots, 64}, options.dtype(at::kFloat));
    auto present = at::zeros({batch, studentSlots}, options.dtype(at::kBool));
    auto bindings = model.bindStudentInputs();
    auto data = [](const at::Tensor &t) { return reinterpret_cast<CUdeviceptr>(t.data_ptr()); };
    auto weights = data(bindings), vectors = data(features), visible = data(present);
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
                copies->copy<TeacherRow>(observationRows, n, [archive](const auto &r) { archive->combat(r); });
        }
    };
    auto timeLimitValues = [&](int n) {
        require(n <= count, "invalid number of expired owners");
        const auto jobs = readback<ExpiredOwner>(expired, n);
        for (int state : {LimitRoom, LimitOpening, LimitLive, LimitAnchor}) {
            std::vector<int> slots;
            for (const auto &job : jobs)
                if (job.state == state)
                    slots.push_back(job.owner);
            if (slots.empty())
                continue;
            const int len = int(slots.size());
            check(cuMemcpyHtoD(expiryOwners, slots.data(), len * sizeof(int)), "select expired owners");
            if (state == LimitRoom || state == LimitOpening) {
                check(cuMemsetD8Async(expiryShape, 0, sizeof(UpperShape), nullptr),
                      "clear time-limit packet dimensions");
                rooms.run("room_expiry_views", (len + 7) / 8, 8, roomStates, upper, expiryOwners, len,
                          entranceRows, expiryShape);
                auto shape = readback<UpperShape>(expiryShape, 1)[0];
                if (state == LimitRoom) {
                    auto value =
                        model.scoreUpper(reinterpret_cast<const UpperRow *>(entranceRows), shape).second;
                    rooms.run("room_finish_expiry", (len + 7) / 8, 8, roomStates, upper, real.rooms.clock,
                              expiryOwners, len, data(value), timeLimits, count, remaining);
                    continue;
                }
                model.enterRooms(reinterpret_cast<const UpperRow *>(entranceRows), shape, count);
                rooms.run("room_write_entrances", len, 64, roomStates, expiryOwners, entries);
                live.run("rollout_enter_battles", (len + 7) / 8, 8, states, made, entries, expiryOwners, len);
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
    constexpr int threads = 32;
    const int blocks = std::min((leaves + threads - 1) / threads + count,
                                live.workerBlocks("rollout_run_first_actions", threads));
    live.run("rollout_open_games", 1, 1, real.window, int(packet.games.size()));
    live.run("rollout_open_pages", (physicalPages + 127) / 128, 128, pool);
    RuleWorker rules([&](CUstream stream) {
        live.runOn(stream, "rollout_run_first_actions", blocks, threads, count, lanes, states, prefix, budgets,
                   order, worlds, storage, leases, played, remaining, heads, next, shards, cap, inventory,
                   exits, exitCount, progress, queues, real, scores);
    });
    SearchTotals result;
    int consumedRooms = 0;
    for (;;) {
        rules.checkStatus();
        live.run("rollout_reduce_ready", std::min(count, 32), 128, scores, cap, budgets, order, remaining);
        check(cuMemsetD8Async(totals, 0, sizeof(DispatchCounts), nullptr), "clear packet counts");
        live.run("rollout_teacher_inputs", liveBatch, 128, scores, real, states, storage, lanes, prefix,
                 progress, cap, weights, inventory, boss, teacherRows, totals + 5 * sizeof(int), teacherRaw,
                 teacherCat, remaining, CUdeviceptr{}, 0, pool);
        live.run("rollout_apply_real", (count + 31) / 32, 32, real, states, lanes, prefix, remaining);
        live.run("rollout_finish_decision", std::min(count, 32), 128, real, scores, states, leases, progress,
                 played, worlds, budgets, cap, remaining, inventory, exits, upper);
        live.run("rollout_ready_exits", exitBatch, 128, scores, exits, shards, exitRows,
                 totals + 4 * sizeof(int));
        check(cuMemsetD8Async(visible, 0, batch * studentSlots, nullptr), "clear student key mask");
        live.run("rollout_student_inputs", batch, 128, queues, progress, storage, lanes, weights, inventory,
                 inputs, growing, cap, rows, vectors, visible, totals, raw, cat);
        live.run("rollout_remaining", 1, 1, remaining, totals, real.rooms.published);
        rooms.run("room_prepare", (count + 7) / 8, 8, roomStates, upper, upperRows, dispatch, entryOwners,
                  entranceRows, count, remaining, real.rooms.clock, expired);
        const auto receipt = readback<DispatchCounts>(totals, 1).front();
        const auto &size = receipt.search;
        const int readyRooms = size[11] - consumedRooms;
        require(readyRooms >= 0 && readyRooms <= count, "invalid room delivery count");
        if (readyRooms) {
            if (archive)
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
            if (archive)
                copies->copy<UpperRow>(upperRows, policy.count,
                                       [archive](const auto &r) { archive->room(r, r.step); });
            auto [logp, values] = model.scoreUpper(reinterpret_cast<const UpperRow *>(upperRows), policy);
            rooms.run("room_choose", policy.count, 64, roomStates, upper, upperRows, data(logp), data(values),
                      upperTrace, real.window.behavior, count, policy.count, remaining,
                      real.window.initialPending, real.rooms.clock);
        }
        const auto &opening = receipt.rooms.battle;
        if (opening.count) {
            require(opening.count <= count, "invalid room entrance packet");
            if (archive)
                copies->copy<UpperRow>(entranceRows, opening.count,
                                       [archive](const auto &r) { archive->setBase(r); });
            model.enterRooms(reinterpret_cast<const UpperRow *>(entranceRows), opening, count);
            rooms.run("room_write_entrances", opening.count, 64, roomStates, entryOwners, entries);
            live.run("rollout_enter_battles", (opening.count + 7) / 8, 8, states, made, entries, entryOwners,
                     opening.count);
            live.run("rollout_admit_room_roots", opening.count, 64, entries, entryOwners, opening.count, upper,
                     cp.normalBudget, cp.bossBudget, lanes, prefix, budgets, inventory, inputs, growing, boss,
                     real, scores, worlds, true);
        }
        const int n = size[0], width = size[1];
        require(n >= 0 && n <= batch && width >= 0 && width <= studentSlots && size[3] >= 0,
                "invalid student work packet");
        if (n) {
            require(width > 0 && size[3] > 0, "scored an inactive packet");
            auto logits = model.scoreStudent(reinterpret_cast<const StudentRow *>(rows),
                                             features.narrow(0, 0, n).narrow(1, 0, width),
                                             present.narrow(0, 0, n).narrow(1, 0, width), size[2] != 0);
            live.run("rollout_student_choose", (n + 31) / 32, 32, queues, progress, rows, data(logits), n);
        }
        const int done = size[4];
        require(done >= 0 && done <= exitBatch, "invalid exit value packet");
        if (done) {
            auto *batchRows = reinterpret_cast<const ExitRow *>(exitRows);
            auto values = model.scoreExits(batchRows, done);
#ifdef STS_VERIFY_MODEL
            auto independent = model.scoreExits(batchRows, done, true);
            auto diff = (values - independent).abs().max().item<double>();
            require(diff < 0.0001, "online exit differs from full teacher");
            result.maxExitError = std::max(result.maxExitError, diff);
#endif
            live.run("rollout_scored_exits", (done + 31) / 32, 32, scores, budgets, exitRows, data(values),
                     done, remaining, real.rooms);
            result.scoredExits += done;
        }
        const int liveRows = size[5];
        if (liveRows) {
            require(liveRows <= liveBatch && size[6] <= 3 * teacherCards && size[7] <= 96 && size[8] > 0 &&
                        size[8] <= 198 && size[9] <= liveRows,
                    "invalid live teacher packet");
            auto *ptr = reinterpret_cast<const TeacherRow *>(teacherRows);
            if (archive && liveRows > size[9])
                copies->copy<TeacherRow>(teacherRows, liveRows,
                                         [archive](const auto &r) { archive->combat(r); });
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
        if (receipt.rooms.expired)
            timeLimitValues(receipt.rooms.expired);
        if (!size[3])
            break;
    }
    rules.stop();
    rules.checkStatus();
    if (archive) {
        copies->drain();
        rooms.run("room_boundary_views", (count + 7) / 8, 8, roomStates, upper, baseViews, count);
        const auto tail = readback<UpperRow>(baseViews, count);
        const auto owners = readback<UpperLane>(upper, count);
        std::vector<int> combatTail, entrances;
        for (int i = 0; i < count; ++i) {
            if (tail[i].phase != 1) {
                archive->room(tail[i], real.window.limit);
                continue;
            }
            combatTail.push_back(i);
            if (owners[i].state != InBattle) {
                entrances.push_back(i);
                archive->setBase(tail[i]);
            }
        }
        if (!entrances.empty()) {
            const auto ids = mem.upload(entrances);
            const int n = int(entrances.size());
            rooms.run("room_write_entrances", n, 64, roomStates, ids, entries);
            live.run("rollout_enter_battles", (n + 7) / 8, 8, states, made, entries, ids, n);
            live.run("rollout_admit_room_roots", n, 64, entries, ids, n, upper, cp.normalBudget, cp.bossBudget,
                     lanes, prefix, budgets, inventory, inputs, growing, boss, real, scores, worlds, false);
        }
        if (!combatTail.empty())
            observeBattles(mem.upload(combatTail), int(combatTail.size()), real.window.limit);
        copies->drain();
    }
    for (const auto &leaf : readback<SearchLeaf>(progress, leaves)) {
        if (!leaf.depth)
            continue;
        require(leaf.depth == 1 + leaf.forced + leaf.draws && leaf.transitions <= leaf.depth &&
                    (leaf.outcome != int(sts::Outcome::UNDECIDED) || leaf.depth == 200),
                "incomplete search leaf");
        for (auto v : {leaf.depth, leaf.transitions, leaf.draws, leaf.outcome})
            result.digest = (result.digest ^ unsigned(v)) * 1099511628211ull;
    }
    result.steps = readback<CombatStep>(reinterpret_cast<CUdeviceptr>(real.window.steps),
                                        std::size_t(count) * real.window.limit);
    result.upperLanes = upper;
    result.rooms = readback<UpperReceipt>(upperTrace, std::size_t(count) * real.window.limit);
    result.timeLimits = readback<TimeLimitValue>(timeLimits, std::size_t(count) * real.window.limit);
    for (const auto &step : result.steps) {
        result.buttons += step.buttons;
        result.draws += step.draws;
        result.forced += step.forced;
        result.transitions += step.moves;
        result.losses += step.losses;
        result.cutoffs += step.cuts;
    }
    return result;
}
