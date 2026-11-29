#include "../src/training_checkpoint.h"
#include <iostream>
#include <set>
#include <stdexcept>

// Checks the archived input to the native sampler before any CUDA work.
int main(int argc, char **argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("expected checkpoint, rank, round");
        auto cp = sts::train::Checkpoint::read(argv[1]);
        if (cp.rank != std::stoi(argv[2]) || cp.round != std::stoi(argv[3]))
            throw std::runtime_error("wrong rank or round");
        std::set<std::string> names;
        std::size_t storage = 0, actions = 0;
        for (const auto &p : cp.parameters) {
            if (!names.insert(p.name).second)
                throw std::runtime_error("duplicate parameter " + p.name);
            storage += p.bytes;
        }
        for (const auto &episode : cp.episodes) {
            if (episode.expected_observation.size() != 64)
                throw std::runtime_error("missing observation digest");
            actions += episode.journal.size();
        }
        if (cp.episodes.size() != cp.lanes.size() || !storage)
            throw std::runtime_error("inconsistent sampler inputs");
        std::cout << "rank=" << cp.rank << " round=" << cp.round << " tensors=" << names.size()
                  << " bytes=" << storage << " lanes=" << cp.lanes.size() << " journal_actions=" << actions
                  << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
