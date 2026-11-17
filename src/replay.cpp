#include "game/GameContext.h"
#include "sim/search/Action.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <stdexcept>
using namespace sts;
using json = nlohmann::json;

static json snapshot(const BattleContext& battle) {
    json hand = json::array(), piles = json::array(), monsters = json::array();
    auto card = [](const auto& c) { return json::array({c.id, c.uniqueId, c.upgraded, c.costForTurn, c.specialData}); };
    for (int i = 0; i < battle.cards.cardsInHand; ++i) hand.push_back(card(battle.cards.hand[i]));
    for (auto pile : {&battle.cards.drawPile, &battle.cards.discardPile, &battle.cards.exhaustPile}) {
        json items = json::array();
        for (const auto& c : *pile) items.push_back(card(c));
        piles.push_back(items);
    }
    for (int i = 0; i < battle.monsters.monsterCount; ++i) {
        const auto& m = battle.monsters.arr[i];
        monsters.push_back({i, m.id, m.curHp, m.block});
    }
    json rng = json::array(), legal = json::array();
    for (const auto& r : {battle.aiRng, battle.cardRandomRng, battle.miscRng, battle.monsterHpRng,
                          battle.potionRng, battle.shuffleRng}) rng.push_back({r.seed0, r.seed1, r.counter});
    if (battle.outcome == Outcome::UNDECIDED)
        for (auto action : search::Action::enumerateCombatActions(battle)) legal.push_back(action.bits);
    return {{"hand", hand}, {"piles", piles}, {"monsters", monsters}, {"legal", legal},
            {"turn", battle.turn}, {"input", battle.inputState}, {"outcome", battle.outcome},
            {"hp", battle.player.curHp}, {"energy", battle.player.energy}, {"block", battle.player.block},
            {"queue", battle.actionQueue.size}, {"draw_events", battle.cards.drawEvents}, {"rng", rng}};
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: sts-replay FIXTURE.json");
        std::ifstream file(argv[1]);
        const auto spec = json::parse(file);
        const int ascension = spec.at("ascension").get<int>();
        const int encounter = spec.at("encounter").get<int>();
        if (ascension < 0 || ascension > 20 || encounter <= 0 ||
            static_cast<size_t>(encounter) >= std::size(monsterEncounterEnumNames))
            throw std::runtime_error("invalid ascension or encounter");
        GameContext game(CharacterClass::IRONCLAD, spec.at("seed").get<uint64_t>(), ascension);
        game.floorNum = 1;
        for (const auto& entry : spec.value("extra_cards", json::array())) {
            const int id = entry.at(0).get<int>();
            if (id <= 0 || static_cast<size_t>(id) >= std::size(cardEnumStrings) || game.deck.size() >= Deck::MAX_SIZE)
                throw std::runtime_error("invalid deck entry");
            game.deck.obtainRaw(Card(static_cast<CardId>(id), entry.at(1).get<bool>()));
        }
        BattleContext battle;
        battle.init(game, spec.at("encounter").get<MonsterEncounter>());
        json trace = json::array({snapshot(battle)});
        for (const auto& bits : spec.at("actions")) {
            const auto& legal = trace.back().at("legal");
            if (std::find(legal.begin(), legal.end(), bits) == legal.end())
                throw std::runtime_error("illegal action at decision " + std::to_string(trace.size()));
            search::Action(bits.get<uint32_t>()).execute(battle);
            trace.push_back(snapshot(battle));
        }
        if (spec.contains("expected") && spec.at("expected") != trace)
            throw std::runtime_error("recorded trajectory mismatch");
        std::cout << trace.dump() << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
