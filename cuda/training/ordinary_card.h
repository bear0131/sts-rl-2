// A single-effect card that cannot schedule another effect before its
// after-card action can settle both operations directly in the current branch.
#pragma once
namespace training_battle {
using namespace sts;

struct QuietEffect {
    bool ready = false;
    int target = -1;
    int amount = 0;
    int blockAfter = 0;

    void apply(BattleContext &battle) const {
        if (target < 0) {
            battle.player.gainBlock(battle, amount);
            return;
        }
        auto &monster = battle.monsters.arr[target];
        monster.block = blockAfter;
        if (amount > 0) {
            monster.curHp -= amount;
            monster.onHpLost(battle, amount);
        }
    }
};

inline QuietEffect quietEffect(const BattleContext &battle, const PendingInstruction &effect) {
    const auto &args = effect.op.args;
    if (effect.op.id == emit_GainBlock(0).op.id)
        return {!battle.player.hasStatus<PS::JUGGERNAUT>(), -1, args[0], 0};
    if (effect.op.id != emit_AttackEnemy(0, 0).op.id) return {};

    const int target = args[0];
    const auto &monster = battle.monsters.arr[target];
    // The Guardian can enqueue block from onHpLost. Slimes still update their
    // intent through that same native method when crossing the split threshold.
    constexpr auto reactions = (1ull << int(MS::INVINCIBLE)) | (1ull << int(MS::ANGRY)) |
        (1ull << int(MS::THORNS)) | (1ull << int(MS::PLATED_ARMOR)) | (1ull << int(MS::CURL_UP)) |
        (1ull << int(MS::FLIGHT)) | (1ull << int(MS::MALLEABLE)) | (1ull << int(MS::REACTIVE)) |
        (1ull << int(MS::ASLEEP)) | (1ull << int(MS::SHIFTING));
    if ((monster.statusBits & reactions) || monster.id == MonsterId::THE_GUARDIAN ||
        monster.isDeadOrEscaped() || battle.player.hasStatus<PS::ENVENOM>()) return {};
    int attack = std::max(0, args[1]);
    if (monster.hasStatus<MS::INTANGIBLE>() && attack > 0) attack = 1;
    const int blockAfter = std::max(0, monster.block - attack);
    if (monster.block > 0 && !blockAfter && battle.player.hasRelic<R::HAND_DRILL>()) return {};
    int damage = std::max(0, attack - monster.block);
    if (damage > 0 && damage < 5 && battle.player.hasRelic<R::THE_BOOT>()) damage = 5;
    if (damage >= monster.curHp) return {};
    return {true, target, damage, blockAfter};
}
} // namespace training_battle
