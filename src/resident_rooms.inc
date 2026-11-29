// Each live battle and each pre-reward anchor owns one persistent room on the GPU.
struct ResidentRooms {
    Arena &mem;
    const Module &module;
    std::vector<int> slots;
    CUdeviceptr states{};
    sts::train::RoomFlow flow{};

    int size() const { return int(slots.size()); }
    ResidentRooms(Arena &mem, const Module &module, const Roots &packet, int horizon = 1)
        : mem(mem), module(module), slots(packet.games) {
        slots.insert(slots.end(), packet.anchorGames.begin(), packet.anchorGames.end());
        slots.insert(slots.end(), packet.lossGames.begin(), packet.lossGames.end());
        for (const auto &[slot, saved] : packet.rooms)
            if (saved.battleWords.empty())
                slots.push_back(slot);
        if (slots.empty())
            return;
        const auto sizes = mem.allocate(9 * sizeof(int));
        module.run("room_layout", 1, 1, sizes);
        const auto abi = readback<int>(sizes, 9);
        using namespace sts::train;
        require(abi[0] > 0 && abi[1] == sizeof(RoomResult) && abi[2] == sizeof(BattleEntrance) &&
                    abi[3] == sizeof(UpperRow) && abi[4] == sizeof(UpperLane) && abi[5] == sizeof(RoomBatch) &&
                    abi[6] == sizeof(RoomNotice) && abi[7] == sizeof(UpperReceipt) &&
                    abi[8] == sizeof(Observation),
                "incompatible room module");
        states = mem.allocate(slots.size() * abi[0], false);
        flow.results =
            reinterpret_cast<sts::train::RoomResult *>(mem.allocate(slots.size() * sizeof(*flow.results)));
        flow.notice =
            reinterpret_cast<sts::train::RoomNotice *>(mem.allocate(slots.size() * sizeof(*flow.notice)));
        flow.published = reinterpret_cast<int *>(mem.allocate(sizeof(int)));
        flow.jobs = reinterpret_cast<int *>(
            mem.allocate(slots.size() * (std::size_t(horizon) + 1) * sizeof(int), false));
        std::ostringstream encoded(std::ios::binary);
        std::vector<int> offsets{0};
        for (int slot : slots) {
            sts::train::writeRoom(encoded, packet.rooms.at(slot).room);
            require(encoded.tellp() < std::numeric_limits<int>::max(), "room archive exceeds device indices");
            offsets.push_back(int(encoded.tellp()));
        }
        const auto bytes = encoded.str();
        module.run("room_restore", (size() + 7) / 8, 8, states,
                   mem.upload(std::vector<char>(bytes.begin(), bytes.end())), mem.upload(offsets), size());
    }
    void settleInputs(int jobs) {
        module.run("room_settle", (jobs + 7) / 8, 8, states, flow, 0, jobs, CUdeviceptr{});
    }
    template <class Visitor> void exportRooms(Visitor visit) {
        auto lengths = mem.allocate(size() * sizeof(int));
        module.run("room_export", (size() + 7) / 8, 8, states, CUdeviceptr{}, CUdeviceptr{}, lengths, size());
        auto sizes = readback<int>(lengths, size());
        std::vector<int> offsets{0};
        for (int n : sizes) {
            require(n > 0 && n < std::numeric_limits<int>::max() - offsets.back(),
                    "invalid room output length");
            offsets.push_back(offsets.back() + n);
        }
        auto bytes = mem.allocate(offsets.back(), false);
        module.run("room_export", (size() + 7) / 8, 8, states, bytes, mem.upload(offsets), lengths, size());
        auto host = readback<char>(bytes, offsets.back());
        for (int i = 0; i < size(); ++i)
            visit(i, std::string(host.data() + offsets[i], sizes[i]));
    }
    std::vector<sts::train::RoomNotice> collect(const Roots &input, Roots &output, bool save,
                                                CUdeviceptr battleWords = 0, CUdeviceptr headers = 0) {
        const auto jobs = readback<sts::train::RoomNotice>(reinterpret_cast<CUdeviceptr>(flow.notice), size());
        int finished = 0, anchors = 0, early = 0;
        for (const auto &job : jobs) {
            require(job.ready == job.settled && job.anchor <= job.settled, "unfinished room settlement");
            finished += job.settled;
            anchors += job.anchor;
            early += job.settled && job.otherWork > 0;
        }
        std::cout << "settled_rooms=" << finished << " real_anchor_actions=" << anchors
                  << " anchor_simulator_transitions=0 settled_with_other_work=" << early << '\n';
#ifndef STS_VERIFY_MODEL
        if (!save)
            return jobs;
#endif
        if (!finished)
            return jobs;
        exportRooms([&](int g, const std::string &encoded) {
            if (!jobs[g].settled)
                return;
            const auto &old = input.rooms.at(slots[g]);
            std::istringstream in(encoded, std::ios::binary);
            auto room = sts::train::readRoom(in);
            require(in.peek() == std::char_traits<char>::eof(), "unexpected room bytes");
#ifdef STS_VERIFY_MODEL
            auto reference = old.room.clone();
            if (g < int(input.games.size())) {
                const int n = readback<int>(headers + g * 5 * sizeof(int), 1)[0];
                require(n > 0 && n <= Roots::maxWords, "missing finished battle for settlement check");
                sts::train::SavedBoundary source{
                    slots[g],
                    0,
                    0,
                    {},
                    {},
                    reference.clone(),
                    readback<Word>(battleWords + std::size_t(g) * Roots::maxWords * sizeof(Word), n)};
                source.battle()->exitBattle(reference);
            } else
                old.battle()->exitBattle(reference);
            std::ostringstream expected(std::ios::binary);
            sts::train::writeRoom(expected, reference);
            require(expected.str() == encoded,
                    "GPU room resources, RNG or continuation differ from independent game rules");
#endif
            auto next = old.lane;
            next.ordinal = jobs[g].nextOrdinal;
            if (save)
                output.captureRoom(slots[g], room, next);
        });
#ifdef STS_VERIFY_MODEL
        std::cout << "identical_settled_rooms=" << finished << '\n';
#endif
        return jobs;
    }
    void release() {
        if (states) {
            module.run("room_destroy", (size() + 7) / 8, 8, states, size());
            states = 0;
        }
    }
};
void writeAdvanced(const Roots &saved, const char *path) {
    require(!saved.rooms.empty(), "no advanced game boundary to save");
    std::ofstream file(path, std::ios::binary);
    saved.write(file);
    file.close();
    require(bool(file), "could not write advanced game boundaries");
}
