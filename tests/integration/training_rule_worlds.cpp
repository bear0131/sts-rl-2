// Replay the original native combat rules on a captured frame. A representative
// may service other rows with the same state and action when their private
// fields satisfy the reads performed by the representative's actual rule path.
#include "sim/search/CombatChoices.h"
#include "sim/search/Action.h"
#include "split_targets.cuh"
#include <chrono>
#include <map>
#include <unordered_map>

// Locate private world fields with the same decoder that restores the 568 rule corpus.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
#include "combat/BattleContext.h"
#include "game/Game.h"
#include "state_codec.h"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using Words = std::vector<unsigned long long>;
struct Spans {
    int rng_begin = -1, rng_end = -1;
    int draw_begin = -1, draw_end = -1, hidden_cards = -1;
};

struct Located : device_state::Archive<true> {
    sts::BattleContext &battle;
    Spans span;

    Located(sts::BattleContext &state, Words &words)
        : device_state::Archive<true>{words.data(), int(words.size())}, battle(state) {}

    template <class... T> void fields(T &...fields) { (field(fields), ...); }
    template <class T> void field(T &value) {
        const int start = at;
        if constexpr (std::is_class_v<T> || device_state::is_array<T>::value)
            device_state::visit(*this, value);
        else
            device_state::Archive<true>::field(value);
        if constexpr (std::is_same_v<T, sts::Random>) {
            if (&value == &battle.aiRng)
                span.rng_begin = start;
            if (&value == &battle.shuffleRng)
                span.rng_end = at;
        }
        if constexpr (std::is_same_v<T, decltype(battle.cards.drawPile)>) {
            if (&value == &battle.cards.drawPile) {
                span.draw_begin = start + 1; // The native vector begins with its length word.
                span.draw_end = at;
            }
        }
    }
};

static Spans restore(sts::BattleContext &state, Words &words) {
    Located reader(state, words);
    reader.field(state);
    auto span = reader.span;
    const int size = int(state.cards.drawPile.size());
    span.hidden_cards = state.player.hasRelic<sts::RelicId::FROZEN_EYE>()
                            ? 0
                            : size - std::clamp(state.cards.knownDrawTop, 0, size);
    device_state::require(reader.at == int(words.size()) && span.rng_begin >= 0 &&
                          span.rng_end - span.rng_begin == 36 && span.draw_begin > span.rng_end &&
                          span.draw_end - span.draw_begin == 20 * size &&
                          words.at(span.draw_begin - 1) == unsigned(size));
    return span;
}

using Header = std::array<std::uint32_t, 10>;
using Action = sts::search::Action;
using Type = sts::search::ActionType;
using Card = std::array<unsigned long long, 20>;
using Clock = std::chrono::steady_clock;
static long long measured_ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

struct World {
    Words rng, hidden;
    World() = default;
    World(const Words &words, const Spans &span)
        : rng(words.begin() + span.rng_begin, words.begin() + span.rng_end),
          hidden(words.begin() + span.draw_begin, words.begin() + span.draw_begin + span.hidden_cards * 20) {}
};

static Words rule_key(Words serialized, const Spans &span, const Header &h) {
    std::fill(serialized.begin() + span.rng_begin, serialized.begin() + span.rng_end, 0ull);
    std::vector<Card> cards(span.hidden_cards);
    for (int i = 0; i < span.hidden_cards; ++i)
        std::copy_n(serialized.begin() + span.draw_begin + 20 * i, 20, cards[i].begin());
    std::sort(cards.begin(), cards.end());
    for (int i = 0; i < span.hidden_cards; ++i)
        std::copy(cards[i].begin(), cards[i].end(), serialized.begin() + span.draw_begin + 20 * i);
    for (auto v : {span.rng_begin, span.rng_end, span.draw_begin, span.draw_end, span.hidden_cards})
        serialized.push_back(v);
    serialized.push_back(h[2]); // Search action depth on entry.
    serialized.push_back(h[4]); // Original selection prefix.
    serialized.push_back(h[6]); // Original chosen action.
    return serialized;
}

struct Hash {
    std::size_t operator()(const Words &words) const {
        std::uint64_t hash = 0xcbf29ce484222325ULL;
        for (auto word : words) {
            hash ^= word;
            hash *= 0x100000001b3ULL;
        }
        return hash;
    }
};

struct Successor {
    std::uint32_t decisions = 0, prefix = 0, last = 0;
    Words words;
    bool portable = false;
};

static Action forced(sts::BattleContext &b, int prefix) {
    const int group = split_target::pending(prefix);
    if (group < 0)
        return Action(Type::END_TURN);
    int target = -1;
    for (int i = 0; i < b.monsters.monsterCount; ++i)
        if (b.monsters.arr[i].isTargetable()) {
            device_state::require(target < 0);
            target = i;
        }
    device_state::require(target >= 0);
    return Action(group < 10 ? Type::CARD : Type::POTION, group < 10 ? group : group - 10, target);
}

static Successor native(sts::BattleContext &b, const Header &h, unsigned &access, long long &ns) {
    int prefix = int(h[4]);
    Action action(h[6]);
    rule_access::used = 0;
    const auto start = Clock::now();
    for (unsigned i = 0; i < h[3]; ++i) {
        if (i)
            action = forced(b, prefix);
        if ((action.bits >> 29) == 7)
            prefix |= (int(action.bits & 0xffff) + 1) << 10;
        else if (action.getActionType() == sts::search::kSelectNext)
            prefix |= 1 << action.getSourceIdx();
        else {
            if (action.getActionType() == sts::search::kSelectStop)
                Action(Type::MULTI_CARD_SELECT, prefix & split_target::hand_mask).execute(b);
            else
                action.execute(b);
            prefix &= split_target::mode;
        }
    }
    ns += measured_ns(start);
    access = rule_access::used;
    Successor out{h[3], unsigned(prefix), action.bits, Words(8192)};
    device_state::Archive<false> save{out.words.data(), int(out.words.size())};
    save.field(b);
    out.words.resize(save.at);
    out.portable = save.portable;
    return out;
}

struct Leader {
    unsigned read = 0;
    World initial;
    Successor result;
    Spans after{};
    bool accepts(const World &member) const {
        return result.portable && (!(read & 1) || member.rng == initial.rng) &&
               (!(read & 2) || member.hidden == initial.hidden);
    }
    Successor replay(const World &member) const {
        auto next = result;
        if (!(read & 1))
            std::copy(member.rng.begin(), member.rng.end(), next.words.begin() + after.rng_begin);
        if (!(read & 2))
            std::copy(member.hidden.begin(), member.hidden.end(), next.words.begin() + after.draw_begin);
        return next;
    }
};

static void verify_private_reads() {
    Leader leader;
    leader.initial.rng = {1, 2};
    leader.initial.hidden = {4, 5};
    leader.result = {1, 32768, 0, {88, 1, 2, 77, 4, 5, 66}, true};
    leader.after = {1, 3, 4, 6, 0};
    World other = leader.initial;
    other.rng = {9, 8};
    other.hidden = {5, 4};
    device_state::require(leader.accepts(other) &&
                          leader.replay(other).words == Words({88, 9, 8, 77, 5, 4, 66}));
    leader.read = 1;
    device_state::require(!leader.accepts(other));
    other.rng = leader.initial.rng;
    device_state::require(leader.accepts(other) &&
                          leader.replay(other).words == Words({88, 1, 2, 77, 5, 4, 66}));
    leader.read = 2;
    device_state::require(!leader.accepts(other));
    other.hidden = leader.initial.hidden;
    leader.read = 3;
    device_state::require(leader.accepts(other));
    leader.result.portable = false;
    device_state::require(!leader.accepts(other));
}

int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    try {
        verify_private_reads();
        const bool share = argc == 2 && std::string(argv[1]) == "shared";
        device_state::require(argc == 2 && (share || std::string(argv[1]) == "control"));
        std::unordered_map<Words, Leader, Hash> leaders; // unordered_map compares every word on a hit.
        std::map<std::string, long long> stat;
        std::map<std::uint32_t, long long> by_type;
        Header h{};
        std::array<std::uint32_t, 2> previous{};
        while (auto n = std::fread(h.data(), 1, sizeof(h), stdin)) {
            device_state::require(n == sizeof(h) && h[8] > 0 && h[8] <= 8192 && h[3] >= 1 && h[3] <= 4);
            const std::array<std::uint32_t, 2> frame{h[0], h[1]};
            if (!stat["frames"] || frame != previous) {
                leaders.clear();
                ++stat["frames"];
                previous = frame;
            }
            Words before(h[8]);
            device_state::require(std::fread(before.data(), 8, before.size(), stdin) == before.size());
            sts::BattleContext state{};
            const Spans span = restore(state, before);
            const World world(before, span);
            bool first = false, reused = false;
            Leader *leader = nullptr;
            Successor out;
            if (share) {
                const auto start = Clock::now();
                auto [where, inserted] = leaders.try_emplace(rule_key(before, span, h));
                first = inserted;
                leader = &where->second;
                if (!first && leader->accepts(world)) {
                    out = leader->replay(world);
                    reused = true;
                    ++stat["shared_access_" + std::to_string(leader->read)];
                    if (world.hidden != leader->initial.hidden)
                        ++stat["distinct_pile_order"];
                    if (world.rng != leader->initial.rng)
                        ++stat["distinct_rng_state"];
                } else if (!first) {
                    if (!leader->result.portable)
                        ++stat["declined_opaque"];
                    if ((leader->read & 1) && world.rng != leader->initial.rng)
                        ++stat["declined_rng_read"];
                    if ((leader->read & 2) && world.hidden != leader->initial.hidden)
                        ++stat["declined_draw_read"];
                }
                stat["group_and_copy_ns"] += measured_ns(start);
            }
            if (!reused) {
                unsigned read = 0;
                out = native(state, h, read, stat["native_rule_ns"]);
                if (first) {
                    const auto start = Clock::now();
                    leader->read = read;
                    leader->initial = world;
                    if (out.portable) {
                        sts::BattleContext successor{};
                        leader->after = restore(successor, out.words);
                        const World next(out.words, leader->after);
                        device_state::require(((read & 1) || next.rng == world.rng) &&
                                              ((read & 2) || next.hidden == world.hidden));
                        leader->result = out;
                    }
                    stat["prepare_leader_ns"] += measured_ns(start);
                }
                ++stat["native_rows"];
                ++stat["native_access_" + std::to_string(read)];
            }
            // No member successor, final prefix, or final action is used for admission.
            device_state::require(h[9] > 0 && h[9] <= 8192);
            Words expected(h[9]);
            device_state::require(std::fread(expected.data(), 8, expected.size(), stdin) == expected.size());
            if (out.words != expected || out.prefix != h[5] || out.last != h[7] || out.decisions != h[3]) {
                std::fprintf(stderr,
                             "mismatch row %lld step %u src %u depth %u sharing %d state %d control %u/%u "
                             "final %u/%u prefix %u/%u\n",
                             stat["rows"], h[0], h[6], h[2], int(reused), int(out.words != expected),
                             out.decisions, h[3], out.last, h[7], out.prefix, h[5]);
                return 2;
            }
            const int transitions = out.decisions - int((h[6] >> 29) == 5 || (h[6] >> 29) == 7);
            ++stat["rows"];
            stat["nonportable"] += !out.portable;
            stat["actions"] += out.decisions;
            stat["transitions"] += transitions;
            stat["checked_words"] += expected.size();
            if (reused) {
                ++by_type[h[6] >> 29];
                ++stat["shared_rows"];
                stat["shared_actions"] += out.decisions;
                stat["shared_transitions"] += transitions;
                stat["shared_checked_words"] += expected.size();
            }
        }
        if (std::ferror(stdin))
            return 3;
        for (const auto &[type, count] : by_type)
            stat["shared_type_" + std::to_string(type)] = count;
        for (const auto &[name, count] : stat)
            std::printf("%s %lld\n", name.c_str(), count);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
