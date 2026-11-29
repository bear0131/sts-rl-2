#include "../src/combat_snapshot.h"
#include "../src/packed_student.h"
#include "../src/student_graph.h"
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <cmath>
#include <iostream>

using namespace sts::train;
using namespace sts::train::driver;
template<class T> void upload(T *dst, const std::vector<T> &src) {
    check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(dst), src.data(), sizeof(T) * src.size()), "fixture upload");
}
int main(int argc, char **argv) {
    try {
        require(argc == 4, "expected checkpoint, current boundary and packed student module directory");
        c10::InferenceMode inference;
        std::ifstream in(argv[2], std::ios::binary);
        const auto packet = CombatSnapshot::read(in);
        require(packet.contexts.size() > 1, "two live prefix owners required");
        CombatTeacher model(Checkpoint::readModel(argv[1]), packet.contexts, at::Device(at::kCUDA, 0));
        model.bindStudentInputs();
        constexpr int rows = 3, width = 7;
        model.prepareStudentBank(packet.slots, 1);
        Arena mem;
        PackedStudentModel packed(mem, rows, rows * width, argv[3], model.packedStudentWeights());
        const auto f = PackedStudentModel::allocateFrame(mem, rows, rows * width);
        std::vector<StudentRow> reference(rows);
        const std::vector<std::vector<int>> publicKeys{{0, 6}, {187, 188, 197}, {0, 1, 2, 6, 66}};
        const std::vector<std::vector<int>> slots{{0, 1, 11, 21}, {0, 1, 2, 21, 22}, {0, 1, 11, 12, 16, 21, 22}};
        const std::vector<std::vector<int>> requested{{0, 1}, {0, 1, 2}, {0, 1, 11, 12, 16}};
        std::vector<long long> starts, lengths, query, symbols, slotIds;
        std::vector<int> visibility, blocks, keys, owners, meta, qmap(rows * 161, -1), legal(rows * 7);
        std::vector<float> encoded, dense(rows * width * 64), selected(rows * 10);
        std::vector<int> present(rows * width);
        for (int i = 0; i < rows; ++i) {
            const int first = symbols.size(), nq = query.size(), begin = keys.size();
            starts.insert(starts.end(), {first, nq, i, i});
            lengths.insert(lengths.end(), {static_cast<int>(slots[i].size()), static_cast<int>(requested[i].size()), 1, 1});
            blocks.insert(blocks.end(), {i, 0});
            auto &row = reference[i];
            row.owner = i == 1 ? 1 : 0;
            row.remaining = 2;
            row.prefix = i == 1 ? 1 : 0;
            selected[i * 10] = row.prefix;
            for (int a : publicKeys[i]) {
                row.legal[a] = 1;
                legal[7 * i + a / 32] |= int(1u << (a % 32));
                keys.push_back(a);
                owners.push_back(i);
            }
            meta.insert(meta.end(), {static_cast<int>(publicKeys[i].size()), static_cast<int>(slots[i].size()), begin, 1});
            for (int j = 0; j < int(slots[i].size()); ++j) {
                const int slot = slots[i][j], off = encoded.size();
                row.positions[slot] = j;
                symbols.push_back(off);
                slotIds.push_back(slot);
                visibility.push_back(1);
                present[i * width + j] = 1;
                if (std::find(requested[i].begin(), requested[i].end(), slot) != requested[i].end()) {
                    qmap[i * 161 + slot] = query.size() - nq;
                    query.push_back(first + j);
                }
                for (int d = 0; d < 64; ++d) {
                    const float value = std::sin(float(1 + 17 * i + 5 * j + d)) * .2f;
                    dense[(i * width + j) * 64 + d] = value;
                    encoded.push_back(value);
                }
            }
        }
        auto opts = at::TensorOptions().device(at::kCUDA);
        PrefixVariant changed{};
        changed.owner = 0;
        changed.destination = packet.slots;
        std::copy_n(packet.contexts[0].inventory.misc, packet.contexts[0].inventory.deckCount, changed.misc);
        changed.misc[0] += 200;
        std::copy_n(changed.misc, sts::Deck::MAX_SIZE, reference[2].misc);
        model.updateVariantPrefix(reinterpret_cast<const PrefixVariant *>(mem.upload(std::vector{changed})));
        auto bytes = mem.upload(encoded);
        upload(f.totals, std::vector{int(symbols.size()), int(query.size()), rows, rows, rows, int(keys.size())});
        upload(f.meta, meta); upload(f.keys, keys); upload(f.actionOwners, owners); upload(f.queryMap, qmap);
        upload(f.blocks1, blocks); upload(f.blocks2, blocks); upload(f.legal, legal);
        upload(f.selected, selected); upload(f.remaining, std::vector<int>(rows, 2));
        upload(f.prefixOwners, std::vector{0, 1, changed.destination}); upload(f.identity, std::vector{0, 1, 2});
        upload(f.starts, starts); upload(f.lengths, lengths); upload(f.queries, query);
        // The selection embedding is private to this packet and must survive
        // every QKV/head write, including repeated launches of the same graph.
        std::vector<float> selections(symbols.size() * 128);
        std::copy_n(encoded.begin() + symbols.back(), 64, selections.end() - 128);
        symbols.back() = -1;
        upload(f.features, selections);
        upload(f.symbols, symbols); upload(f.slots, slotIds);
        check(cuMemsetD8(reinterpret_cast<CUdeviceptr>(f.present), 1, visibility.size()), "mark dynamic keys");
        const auto original = reinterpret_cast<StudentRow *>(mem.upload(reference));
        const auto full = at::from_blob(dense.data(), {rows, width, 64}, at::kFloat).to(opts.dtype(at::kFloat));
        const auto mask = at::from_blob(present.data(), {rows, width}, at::kInt).to(opts.dtype(at::kBool));
        StudentDeviceGraph graph([&](GraphBody &body, StudentDeviceGraph &) {
            body.kernels([&](CUstream s) { packed.forward(s, bytes, f, 1); });
        });
        for (int pass = 0; pass < 2; ++pass) {
            graph.launch();
            const auto got = readback<float>(reinterpret_cast<CUdeviceptr>(f.scores), keys.size());
            double error = 0;
            for (int i = 0; i < rows; ++i) {
                const auto expected = model.scoreStudent(original + i, full.narrow(0, i, 1), mask.narrow(0, i, 1),
                    {1, width, maxPrefix, i == 2}).to(at::kCPU);
                for (int k = 0; k < int(publicKeys[i].size()); ++k) {
                    const float a = got[meta[4 * i + 2] + k], b = expected[0][publicKeys[i][k]].item<float>();
                    require(std::isfinite(a) && std::isfinite(b), "non-finite packed student score");
                    error = std::max(error, double(std::abs(a - b)));
                }
            }
            std::cout << "pass=" << pass << " legal_scores=" << keys.size() << " max_abs=" << error << std::endl;
            require(error < .01, "packed student diverged from dense reference");
        }
        for (int alter = 0; alter <= 1; ++alter) {
            ExitShape shape{0, 4, alter};
            ExitRow rows[2]{};
            for (int i = 0; i < 2; ++i) {
                rows[i].owner = i;
                rows[i].hp = .25f;
                rows[i].maxHp = .5f;
                rows[i].potions[2] = 1;
                const auto &inv = packet.contexts[i].inventory;
                std::copy_n(inv.misc, inv.deckCount, rows[i].misc);
                if (i == 1 && alter) rows[i].misc[0] += 200;
                if (inv.relicCount) {
                    rows[i].counters[inv.relicCount - 1] = 1;
                    shape.relics = 1;
                    shape.resources = 5;
                }
            }
            auto exit = reinterpret_cast<const ExitRow *>(mem.upload(std::vector<ExitRow>{rows[0], rows[1]}));
            auto compact = model.scoreExits(exit, 2, false, &shape);
            auto denseReference = model.scoreExits(exit, 2, true);
            const double error = (compact - denseReference).abs().max().item<double>();
            std::cout << "exit_changed=" << alter << " max_abs=" << error << std::endl;
            require(error < 1.e-4, "packed exit differs from independent full teacher");
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
