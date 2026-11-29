// Integration fixture: a newly created one-HP Cultist encounter with an event
// reward pending. Execute one legal attack, consume the device-produced exit,
// then open that saved reward. No historical button is available to this test.
void checkCurrentHandoff(const Module &live, CUdeviceptr states, const Roots &packet, const char *output) {
    require(packet.games.size() == 2 && packet.games.front() == 2,
            "handoff fixture needs the search encounter followed by the forced target");
    Arena scratch;
    const auto &source = packet.rooms.at(packet.games.front());
    auto before = source.battle();
    int card = -1;
    for (int i = 0; i < before->cards.cardsInHand; ++i) {
        sts::search::Action a(sts::search::ActionType::CARD, i, 0);
        if (before->cards.hand[i].getType() == sts::CardType::ATTACK && a.isValidAction(*before)) {
            card = i;
            break;
        }
    }
    require(card >= 0, "handoff fixture needs a playable attack");
    const int button = 6 * (card + 1);
    std::vector<int> bits(198, -1);
    bits[button] = int((7u << 29) | unsigned(card));
    bits[1] = int(sts::search::Action(sts::search::ActionType::CARD, card, 0).bits);
    auto jobs = scratch.upload(std::vector<sts::rollout::ReadyPolicy>{{source.lane.ordinal, 0, 0}});
    auto one = scratch.upload(std::vector<int>{1}), cursors = scratch.upload(std::vector{source.lane});
    auto prefix = scratch.upload(std::vector<int>{source.prefix}), sources = scratch.upload(bits);
    auto chosen = scratch.upload(std::vector<int>{button}), rev = scratch.allocate(sizeof(Word));
    auto moved = scratch.allocate(sizeof(int)), outcome = scratch.allocate(sizeof(int));
    auto box =
        scratch.upload(std::vector<Word>{(source.lane.ordinal << 3) | Word(sts::rollout::Stage::Chosen)});
    auto words = scratch.allocate(Roots::maxWords * sizeof(Word)), header = scratch.allocate(5 * sizeof(int));
    live.run("rollout_commit_combat", 1, 1, jobs, one, states, cursors, prefix, sources, chosen, rev, moved,
             outcome, box, words, header);
    require(readback<int>(moved,1)[0]==0 && readback<int>(prefix,1)[0]==((1<<15)|((card+1)<<10)),
            "targeted attack must first publish its source");
    jobs=scratch.upload(std::vector<sts::rollout::ReadyPolicy>{{source.lane.ordinal+1,0,0}});
    chosen=scratch.upload(std::vector<int>{1});
    box=scratch.upload(std::vector<Word>{((source.lane.ordinal+1)<<3) | Word(sts::rollout::Stage::Chosen)});
    live.run("rollout_commit_combat", 1, 1, jobs, one, states, cursors, prefix, sources, chosen, rev, moved,
             outcome, box, words, header);
    const auto h = readback<int>(header, 5);
    require(h[0] > 0 && h[0] <= Roots::maxWords && h[3] == int(sts::Outcome::PLAYER_VICTORY) && h[4],
            "winning action did not publish its complete current battle");
    const auto lane = readback<sts::rollout::Decision>(cursors, 1)[0];
    require(lane.ordinal == source.lane.ordinal + 2 && readback<int>(moved, 1)[0] == 1 &&
                readback<Word>(box, 1)[0] == ((lane.ordinal << 3) | Word(sts::rollout::Stage::SettleCombat)),
            "boundary published under wrong decision");
    Roots saved;
    saved.rank = packet.rank;
    saved.round = packet.round;
    saved.slots = packet.slots;
    saved.captureDevice(source.slot, source.room, 0, source.budget, lane, source.cursor,
                        readback<Word>(words, h[0]));
    std::ofstream disk(output, std::ios::binary);
    saved.write(disk);
    disk.close();
    require(bool(disk), "could not persist the winning boundary");
    std::cout << "gpu_handoff_actions=2 gpu_handoff_transitions=1 historical_buttons=0 boundary_words=" << h[0] << '\n';
}
