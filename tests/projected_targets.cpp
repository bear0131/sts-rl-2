#include "../cuda/projected_buttons.h"
#include "../cuda/split_targets.cuh"
#include <algorithm>
#include <iostream>

int main() {
    for (int group = 0; group < 15; ++group) {
        for (unsigned targets = 1; targets < 32; ++targets) {
            deck_input::ProjectedButtons moves{};
            moves.mask.add(0);
            moves.mask.add(6 * (group + 1));
            moves.mask.add(197);
            moves.sourceTargets[group] = static_cast<unsigned char>(targets);
            std::fill_n(moves.by_id, 198, ~0u);
            unsigned expected[6]{};
            for (int target = 0; target < 5; ++target) {
                if (!(targets & (1u << target))) continue;
                unsigned bits = (group < 10 ? 0u : 1u << 29) | (unsigned(target) << 16)
                              | unsigned(group < 10 ? group : group - 10);
                const int native = 6 * group + target + 1;
                moves.by_id[native] = bits;
                const int prefix = split_target::mode | ((group + 1) << 10);
                const int id = split_target::project(native, prefix, bits);
                if (id < 1 || id > 5) return 1;
                expected[id] = bits;
            }
            moves.selectTargets(group);
            int count = 0;
            for (int id = 0; id < 198; ++id) {
                const bool present = id >= 1 && id <= 5 && (targets & (1u << (id - 1)));
                if (moves.mask.has(id) != present || (present && moves.by_id[id] != expected[id])) {
                    std::cerr << "target mismatch at source " << group << " mask " << targets << " id " << id << '\n';
                    return 1;
                }
                count += present;
            }
            if (moves.count != count) return 1;
        }
    }
}
