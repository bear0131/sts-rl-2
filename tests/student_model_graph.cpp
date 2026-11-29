#include "../src/combat_snapshot.h"
#include "../src/combat_teacher.h"
#include "../src/student_graph.h"
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    using namespace sts::train;
    using namespace sts::train::driver;
    try {
        require(argc == 3, "expected model checkpoint and current boundary");
        c10::InferenceMode inference;
        std::ifstream input(argv[2], std::ios::binary);
        const auto packet = CombatSnapshot::read(input);
        require(!packet.contexts.empty(), "expected a live combat owner");
        CombatTeacher model(Checkpoint::readModel(argv[1]), packet.contexts, at::Device(at::kCUDA, 0));
        model.bindStudentInputs();
        model.prepareStudentBank(packet.slots);
        Arena mem;
        struct Input {
            StudentTile tile;
            CUdeviceptr rows;
            at::Tensor x, present, actual;
        };
        std::vector<Input> inputs;
        const auto opts = at::TensorOptions().device(at::Device(at::kCUDA, 0));
        for (const auto tile : studentTiles) {
            StudentRow row{};
            row.legal[0] = row.legal[1] = 1;
            row.positions[11] = 1;
            row.changed = tile.changed;
            std::copy_n(packet.contexts[0].inventory.misc, packet.contexts[0].inventory.deckCount, row.misc);
            inputs.push_back({tile, mem.upload(std::vector<StudentRow>(tile.rows, row)),
                              at::zeros({tile.rows, tile.width, 64}, opts.dtype(at::kFloat)),
                              at::ones({tile.rows, tile.width}, opts.dtype(at::kBool)), {}});
        }
        auto forward = [&](const Input &in) {
            return model.scoreStudent(reinterpret_cast<StudentRow *>(in.rows), in.x, in.present, in.tile);
        };
        StudentDeviceGraph graph([&](GraphBody &body, StudentDeviceGraph &engine) {
            std::vector<CUgraphNode> branches;
            for (auto &in : inputs) {
                auto lane = body;
                auto active = lane.branch(lane.condition(1), CU_GRAPH_COND_TYPE_IF);
                const auto logits = engine.model(active, [&] { return forward(in); });
                in.actual = at::from_blob(reinterpret_cast<float *>(logits), {in.tile.rows, studentButtons},
                                          opts.dtype(at::kFloat));
                branches.push_back(lane.last);
            }
            body.join(branches);
        });
        for (int pass = 0; pass < 2; ++pass) {
            for (int g = 0; g < studentGroups; ++g)
                inputs[g].x.select(2, pass).fill_(1.f + pass + g);
            graph.launch();
            for (const auto &in : inputs)
                require(at::allclose(forward(in), in.actual, 1.e-5, 1.e-6),
                        "concurrent student graph differs from eager on the same inputs");
        }
        std::cout << "student_graph_shapes=" << studentGroups << " replays_per_shape=2\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
