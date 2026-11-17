#include "sim/search/PlayoutEntities.h"
#include "sim/search/CombatChoices.h"
#include "game/GameContext.h"
#include <algorithm>
#include <tuple>

namespace sts::search {
namespace {
using K = PlayoutKind;
using Z = PlayoutZone;
PlayoutEntity row(K kind, int id, Z zone, int monster=-1) {
    if (id < 0 || id >= PLAYOUT_ENTITY_STRIDE) throw std::out_of_range("public playout entity ID");
    return {int(kind)*PLAYOUT_ENTITY_STRIDE + id, int(zone), monster, {}};
}
template<class F> void eachBit(std::uint64_t bits,int offset,F fn) {
    while(bits){
#if defined(__GNUC__) || defined(__clang__)
        const int i=__builtin_ctzll(bits);
#else
        int i=0;while(!((bits>>i)&1u))++i;
#endif
        fn(offset+i);bits&=bits-1;
    }
}
template<class T> float f(T x) { return static_cast<float>(x); }
}

std::vector<PlayoutEntity> playoutInventory(const GameContext &gc) {
    std::vector<PlayoutEntity> rows;
    int order=0;
    for (const auto &r: gc.relics.relics) {
        auto v=row(K::Relic,int(r.id),Z::OwnedRelic);
        v.numbers[0]=f(++order)/64; v.numbers[1]=f(r.data)/10;
        rows.push_back(v);
    }
    // The publicly inspectable master deck is a multiset, not RNG order.
    // Pair every bottle with its actual card without exposing physical UID.
    for (int i=0;i<gc.deck.size();++i) {
        const auto &card=gc.deck.cards[i];
        auto v=row(K::Card,int(card.id),Z::MasterDeck);
        v.numbers[0]=f(card.getUpgraded())/10; v.numbers[1]=f(card.misc)/100;
        for (int j=0;j<3;++j) v.numbers[2+j]=gc.deck.bottleIdxs[j]==i;
        rows.push_back(v);
    }
    std::sort(rows.begin()+order,rows.end(),[](const auto &a,const auto &b){
        return std::tie(a.id,a.numbers)<std::tie(b.id,b.numbers);
    });
    return rows;
}

}
