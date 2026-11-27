#pragma once

namespace container_regression {
using StatusCount = std::pair<PlayerStatus, int16_t>;

inline void set(sts::search::Action &value, int n) { value.bits = n; }
inline void set(sts::CardInstance &value, int n) { value.uniqueId = n; }
inline void set(sts::RelicId &value, int n) { value = static_cast<sts::RelicId>(n % 32); }
inline void set(PlayerStatus &value, int n) { value = static_cast<PlayerStatus>(n % 32); }
inline void set(StatusCount &value, int n) { set(value.first, n); value.second = n; }
inline void set(sts::Player::Bomb &value, int n) { value.turns = n % 8; value.damage = n; }

inline bool matches(const sts::search::Action &v, int n) { return v.bits == unsigned(n); }
inline bool matches(const sts::CardInstance &v, int n) { return v.uniqueId == n; }
inline bool matches(sts::RelicId v, int n) { return int(v) == n % 32; }
inline bool matches(PlayerStatus v, int n) { return int(v) == n % 32; }
inline bool matches(const StatusCount &v, int n) { return matches(v.first, n) && v.second == n; }
inline bool matches(const sts::Player::Bomb &v, int n) { return v.turns == n % 8 && v.damage == n; }

template<class T> T element(int n) { T value{}; set(value, n); return value; }

template<class T, int Inline, int Count>
int check() {
    using Values = std::vector<T>;
    static_assert(Values::CAP == Inline);
    Values values;
    for (int i = 0; i < Inline; ++i) values.push_back(element<T>(i));
    auto *owned = values.data();
    values.push_back(values.front());
    if (values.data() == owned || !matches(values.back(), 0)) return 1;
    set(values.back(), Inline);
    for (int i = Inline + 1; i < Count; ++i) values.push_back(element<T>(i));
    if (values.size() != Count) return 2;

    Values copy(values), assigned;
    assigned = values;
    if (copy.data() == values.data() || assigned.data() == values.data() ||
        assigned.data() == copy.data()) return 3;
    for (int i = 0; i < Count; ++i) {
        if (!matches(values[i], i) || !matches(copy[i], i) || !matches(assigned[i], i)) return 4;
    }
    set(values.front(), 11);
    if (!matches(copy.front(), 0) || !matches(assigned.front(), 0)) return 5;

    owned = copy.data();
    Values moved(std::move(copy));
    if (!copy.empty() || moved.data() != owned) return 6;
    assigned = std::move(moved);
    if (!moved.empty() || assigned.data() != owned) return 7;
    assigned.insert(assigned.begin() + 1, assigned.back());
    if (assigned.size() != Count + 1 || !matches(assigned[1], Count - 1)) return 8;
    assigned.erase(assigned.begin() + 1, assigned.begin() + 3);
    for (int i = 0; i < Count - 1; ++i) {
        if (!matches(assigned[i], i == 0 ? 0 : i + 1)) return 9;
    }
    // Reuse both moved-from owners and another allocation which stays inline.
    copy.push_back(element<T>(7));
    moved = std::move(copy);
    return copy.empty() && moved.size() == 1 && matches(moved.front(), 7) ? 0 : 10;
}
}

extern "C" __global__ void check_container_growth(int *out) {
    if (threadIdx.x) return;
    using namespace container_regression;
    const int i = blockIdx.x;
    switch (i) {
        case 0: out[i] = check<sts::search::Action, 32, 2049>(); break;
        case 1: out[i] = check<sts::CardInstance, 32, 257>(); break;
        case 2: out[i] = check<sts::RelicId, 8, 257>(); break;
        case 3: out[i] = check<PlayerStatus, 8, 257>(); break;
        case 4: out[i] = check<StatusCount, 16, 257>(); break;
        case 5: out[i] = check<sts::Player::Bomb, 4, 257>(); break;
    }
}
