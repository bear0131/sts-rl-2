// Included alongside the CUDA driver ownership types in branch_packet.cpp.
struct SearchTotals {
    std::vector<sts::train::CombatStep> steps;
    long long buttons{}, transitions{}, draws{}, forced{}, cutoffs{}, losses{};
    int scoredExits{}, scoredCuts{}, policies{};
    double maxExitError{}, maxPolicyError{};
    Word digest{14695981039346656037ull};
};
SearchTotals runStudentSearch(Arena &mem, const Module &live, sts::train::CombatTeacher &model,
                              const Roots &packet, int count, int cap, int shards, CUdeviceptr lanes,
                              CUdeviceptr states, CUdeviceptr prefix, CUdeviceptr budgets, CUdeviceptr order,
                              CUdeviceptr worlds, CUdeviceptr storage, CUdeviceptr leases, CUdeviceptr played,
                              CUdeviceptr remaining, CUdeviceptr heads,
                              CUdeviceptr next, CUdeviceptr inventory, CUdeviceptr exits,
                              CUdeviceptr exitCount, sts::train::RealWork real,
                              sts::train::ScoreWork scores) {
    using namespace sts::train;
    const int leaves = count * cap, batch = std::min(leaves, 256);
    for (int p : packet.prefixes)
        require((p & (1 << 15)) != 0, "checkpoint requires the split-target action contract");
    const auto abi = mem.allocate(4 * sizeof(int));
    live.run("rollout_student_layout", 1, 1, abi);
    const auto sizes = readback<int>(abi, 4);
    require(sizes[0] == sizeof(StudentRow) && sizes[1] == sizeof(SearchLeaf) && sizes[2] > 0 && sizes[3] > 0,
            "incompatible student observation ABI");
    const auto studentHeads = mem.allocate(shards * sizeof(Word)),
               studentNext = mem.allocate(leaves * sizeof(int), false);
    const SearchQueues queues{reinterpret_cast<Word *>(heads), reinterpret_cast<Word *>(studentHeads),
                              reinterpret_cast<int *>(next), reinterpret_cast<int *>(studentNext), shards};
    const auto progress = mem.allocate(leaves * sizeof(SearchLeaf)),
               rows = mem.allocate(batch * sizeof(StudentRow), false);
    const int exitBatch = std::min(128, leaves);
    const auto exitRows = mem.allocate(exitBatch * sizeof(ExitRow), false);
    const int liveBatch = std::min(leaves, 32);
    const auto teacherRows = mem.allocate(std::size_t(liveBatch) * sizeof(TeacherRow));
    const auto teacherRaw = mem.allocate(std::size_t(liveBatch) * sizes[2] * sizeof(float), false);
    const auto teacherCat = mem.allocate(std::size_t(liveBatch) * sizes[3] * sizeof(int), false);
    const auto totals = mem.allocate(11 * sizeof(int));
    const auto raw = mem.allocate(std::size_t(batch) * sizes[2] * sizeof(float), false);
    const auto cat = mem.allocate(std::size_t(batch) * sizes[3] * sizeof(int), false);
    std::vector<float> rootInputs(count * 68);
    std::vector<int> growth(count);
    std::vector<int> isBoss(count);
    for (int g = 0; g < count; ++g) {
        auto &ctx = packet.contexts[g];
        isBoss[g] = packet.rooms.at(packet.games[g]).room.curRoom == sts::Room::BOSS;
        std::copy(ctx.keys.begin(), ctx.keys.end(), rootInputs.begin() + g * 68 + 64);
        rootInputs[g * 68 + 67] = ctx.run[0];
        growth[g] = std::find(ctx.cards.begin(), ctx.cards.begin() + ctx.inventory.deckCount,
                              int(sts::CardId::RITUAL_DAGGER)) != ctx.cards.begin() + ctx.inventory.deckCount;
    }
    const auto inputs = mem.upload(rootInputs), growing = mem.upload(growth);
    const auto boss = mem.upload(isBoss);
    auto options = at::TensorOptions().device(at::Device(at::kCUDA, 0));
    auto features = at::zeros({batch, studentSlots, 64}, options.dtype(at::kFloat));
    auto present = at::zeros({batch, studentSlots}, options.dtype(at::kBool));
    auto bindings = model.bindStudentInputs();
    auto data = [](const at::Tensor &t) { return reinterpret_cast<CUdeviceptr>(t.data_ptr()); };
    auto weights = data(bindings), vectors = data(features), visible = data(present);
    constexpr int threads = 32;
    const int blocks = std::min((leaves + threads - 1) / threads + count,
                                std::max(1, live.workerBlocks("rollout_run_first_actions", threads) / 4));
    live.run("rollout_open_games", 1, 1, real.window);
    RuleStream rules;
    CUevent quantum;
    check(cuEventCreate(&quantum, CU_EVENT_DISABLE_TIMING), "rule quantum event");
    bool submitted = false;
    SearchTotals result;
    for (;;) {
        auto status = submitted ? cuEventQuery(quantum) : CUDA_SUCCESS;
        if (status == CUDA_SUCCESS) {
            live.runOn(rules.stream, "rollout_run_first_actions", blocks, threads, count, lanes, states,
                       prefix, budgets, order, worlds, storage, leases, played, remaining, heads,
                       next, shards, cap, inventory, exits, exitCount, progress, queues, real, scores);
            check(cuEventRecord(quantum, rules.stream), "publish rule quantum");
            submitted = true;
        } else if (status != CUDA_ERROR_NOT_READY)
            check(status, "rule quantum");
        live.run("rollout_reduce_ready", std::min(count, 32), 128, scores, cap, budgets, order, remaining);
        check(cuMemsetD8Async(totals, 0, 11 * sizeof(int), nullptr), "clear packet counts");
        live.run("rollout_teacher_inputs", liveBatch, 128, scores, real, states, storage, lanes, prefix,
                 progress, cap, weights, inventory, boss, teacherRows, totals + 5 * sizeof(int), teacherRaw,
                 teacherCat, remaining);
        live.run("rollout_apply_real", (count + 31) / 32, 32, real, states, lanes, prefix, remaining);
        live.run("rollout_finish_decision", std::min(count, 32), 128, real, scores, states, storage, leases,
                 progress, played, worlds, budgets, cap, remaining);
        live.run("rollout_ready_exits", exitBatch, 128, scores, exits, shards, exitRows,
                 totals + 4 * sizeof(int));
        check(cuMemsetD8Async(visible, 0, batch * studentSlots, nullptr), "clear student key mask");
        live.run("rollout_student_inputs", batch, 128, queues, progress, storage, lanes, weights, inventory,
                 inputs, growing, cap, rows, vectors, visible, totals, raw, cat);
        live.run("rollout_remaining", 1, 1, remaining, totals);
        const auto size = readback<int>(totals, 11);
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
                     done, remaining);
            result.scoredExits += done;
        }
        const int liveRows = size[5];
        if (liveRows) {
            require(liveRows <= liveBatch && size[6] <= 3 * teacherCards && size[7] <= 96 && size[8] > 0 &&
                        size[8] <= 198 && size[9] <= liveRows,
                    "invalid live teacher packet");
            auto *ptr = reinterpret_cast<const TeacherRow *>(teacherRows);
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
        if (!size[3])
            break;
    }
    check(cuEventSynchronize(quantum), "final rule quantum");
    check(cuEventDestroy(quantum), "release rule event");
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
