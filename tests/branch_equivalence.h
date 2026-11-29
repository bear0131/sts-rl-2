// Compiled only into the independent equivalence executable. The CPU consumes
// copies of CUDA output. It has no write access to any game or branch arena.
struct BranchEquivalence {
    std::vector<int> slots;
    std::vector<Played> buttons;
    std::vector<std::string> expected;
    std::size_t wordsCompared = 0;
    static constexpr int width = 128;

    BranchEquivalence(const Roots &packet, int cap, const std::vector<int> &worlds,
                      const std::vector<Played> &played) {
        for (std::size_t g = 0; g < worlds.size(); ++g) {
            if (!worlds[g])
                continue;
            const int bank = int(packet.lanes[g].ordinal & 1);
            for (int j = 0; j < packet.budgets[g]; ++j) {
                slots.push_back((2 * int(g) + bank) * cap + j);
                auto action = played[g * cap + j];
                action.prefix = packet.prefixes[g];
                buttons.push_back(action);
            }
        }
    }
    void compare(const Module &module, CUdeviceptr storage, CUdeviceptr roots, CUdeviceptr lanes,
                 CUdeviceptr order, int cap, int stateBytes, bool after) {
        Arena scratch;
        const auto origins = after ? CUdeviceptr{} : scratch.allocate(std::size_t(width) * stateBytes, false);
        const auto headers = scratch.allocate(width * 5 * sizeof(int));
        const auto words = scratch.allocate(width * maxWords * sizeof(Word));
        const auto indices = scratch.allocate(width * sizeof(int));
        std::vector<Word> logical(maxWords);
        for (std::size_t start = 0; start < slots.size(); start += width) {
            const int rows = int(std::min<std::size_t>(width, slots.size() - start));
            check(cuMemcpyHtoD(indices, slots.data() + start, rows * sizeof(int)), "audit slot IDs");
            if (after)
                module.run("live_export_battles", (rows + 7) / 8, 8, storage, indices, words, headers, rows);
            else
                module.run("audit_branch_origins", (rows + 7) / 8, 8, roots, lanes, order, indices, cap,
                           origins, words, headers, rows);
            const auto meta = readback<int>(headers, rows * 5);
            auto snapshots = readback<Word>(words, rows * maxWords);
            for (int row = 0; row < rows; ++row) {
                const auto i = start + row;
                const auto *h = &meta[row * 5];
                auto *input = &snapshots[row * maxWords];
                require(h[0] > 0 && h[0] <= maxWords && h[4], "nonportable branch state");
                const Word *data = input;
                int n = h[0];
                if (!after) {
                    sts::BattleContext battle{};
                    device_state::Archive<true> load{input, n};
                    load.field(battle);
                    require(load.at == n, "CPU did not consume complete input");
                    const auto &saved = buttons[i];
                    if (saved.moved) {
                        sts::search::Action a(saved.executed);
                        if (a.getActionType() == sts::search::kSelectStop)
                            a = sts::search::Action(sts::search::ActionType::MULTI_CARD_SELECT,
                                                    saved.prefix & split_target::hand_mask);
                        require(a.isValidAction(battle), "native reference rejected first action");
                        a.execute(battle);
                    }
                    device_state::Archive<false> store{logical.data(), maxWords};
                    store.settled_battle = battle.outcome != sts::Outcome::UNDECIDED;
                    store.field(battle);
                    require(store.portable, "nonportable native reference");
                    data = logical.data();
                    n = store.at;
                }
                const auto digest =
                    sha256(std::string(reinterpret_cast<const char *>(data), n * sizeof(Word)));
                if (!after)
                    expected.push_back(digest);
                else {
                    if (expected.at(i) != digest)
                        throw std::runtime_error("GPU branch differs at slot " + std::to_string(slots[i]) +
                                                 " native action " + std::to_string(buttons[i].executed) +
                                                 " prefix " + std::to_string(buttons[i].prefix));
                    wordsCompared += n;
                }
            }
        }
    }
};
