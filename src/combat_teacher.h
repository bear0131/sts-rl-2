#pragma once
#include "combat_context.h"
#include "training/student_frame.h"
#include "training/student_tiles.h"
#include "training/packed_student.h"
#include "training/teacher_frame.h"
#include "training/upper_room.h"
#include "training_checkpoint.h"
#include <ATen/core/Tensor.h>

namespace sts::train {
// Storage is owned by the model for the lifetime of the collection. Each
// branch addresses the teacher and student memories by its original owner.
struct PrefixBank {
    at::Tensor tokens, present;
    std::vector<std::pair<at::Tensor, at::Tensor>> teacher, student;
};
class CombatTeacher {
    std::map<std::string, at::Tensor> weights;
    at::Tensor deckIds, deckUpgrades, deckMisc, relics, runKeys;
    std::vector<at::Tensor> inputTables;
    at::Tensor completionCounts;
    at::Tensor references;
    at::Tensor upperVerbs;
    PrefixBank studentBank;
    at::Tensor studentDeck, studentUp, studentLengths;
    void updateStudentBank(const at::Tensor &owners, const PrefixBank &, const at::Tensor &deck,
                           const at::Tensor &up);
    bool sharedHandSlot;
    at::Device device;
    const at::Tensor &w(const std::string &key) const;
    at::Tensor linear(const at::Tensor &x, const std::string &name, bool bias = true) const;
    at::Tensor cards(const at::Tensor &ids, const at::Tensor &upgrades, const at::Tensor &misc) const;
    at::Tensor cardEntities(const at::Tensor &ids, const at::Tensor &upgrades) const;
    struct Resources { at::Tensor vectors, present, potions; };
    Resources resourceTokens(const at::Tensor &owners, const at::Tensor &hp, const at::Tensor &gold,
                             const at::Tensor &flags, const at::Tensor &counters, const at::Tensor &potions,
                             const ExitShape *shape = nullptr) const;
    PrefixBank encodePrefix(at::Tensor x, at::Tensor present, bool projectStudent) const;
    PrefixBank combatPrefix(const at::Tensor &run, const at::Tensor &characters, const at::Tensor &bosses,
                            const at::Tensor &deck, const at::Tensor &up, const at::Tensor &misc,
                            const at::Tensor &owned, const at::Tensor &terrain, const at::Tensor &map,
                            int width) const;
    at::Tensor value(const PrefixBank &, const at::Tensor &owners, const at::Tensor &resources,
                     const at::Tensor &present, bool independent) const;

  public:
    PrefixBank roots;
    CombatTeacher(const Checkpoint &, const std::vector<CombatContext> &, at::Device);
    // Rows use the public ExitRow ABI in device memory. Returns one trained
    // teacher value per row in publication order.
    at::Tensor scoreExits(const ExitRow *rows, int count, bool independent = false,
                          const ExitShape *shape = nullptr) const;
    at::Tensor bindStudentInputs(bool transposedWeights = false);
    const at::Tensor &prepareStudentBank(int owners, int extraPrefixes = 0);
    std::map<std::string, at::Tensor> packedStudentWeights() const;
    at::Tensor updateVariantPrefix(const PrefixVariant *variant);
    std::pair<at::Tensor, at::Tensor> scoreLive(const TeacherRow *, int rows, int piles, int picks, int actions,
                                                bool changedDeck, bool independent = false) const;
    at::Tensor scoreStudent(const StudentRow *, const at::Tensor &features, const at::Tensor &present,
                            StudentTile tile) const;
    std::pair<at::Tensor, at::Tensor> scoreUpper(const UpperRow *, const UpperShape &) const;
    void enterRooms(const UpperRow *, const UpperShape &, int owners);
};
} // namespace sts::train
