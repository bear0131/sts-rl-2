// Included in the native battle declaration alongside the game rule methods.
private:
    BattleBranchData &branch;
    BattleOrigin &origin;
    bool ownsOrigin;

    BattleContext(const BattleControl &control, BattleBranchData &data, BattleOrigin &source, bool owns)
        : BattleControl(control), branch(data), origin(source), ownsOrigin(owns),
          player(data.player), monsters(data.monsters), cards(data.cards),
          actionQueue(data.actionQueue), cardQueue(data.cardQueue), seed(source.seed),
          floorNum(source.floorNum), ascension(source.ascension), encounter(source.encounter),
          onUseRelicOrder(source.onUseRelicOrder), onEndTurnRelicOrder(source.onEndTurnRelicOrder),
          onPostDrawRelicOrder(source.onPostDrawRelicOrder) {}
public:
    inline static std::atomic<int> sum{0};
    Player &player;
    MonsterGroup &monsters;
    CardManager &cards;
    ActionQueue<50> &actionQueue;
    CardQueue &cardQueue;
    std::uint64_t &seed;
    int &floorNum, &ascension;
    MonsterEncounter &encounter;
    CardUseRelics &onUseRelicOrder;
    std::vector<RelicId> &onEndTurnRelicOrder, &onPostDrawRelicOrder;

    BattleContext(BattleBranchData *data, BattleOrigin *source)
        : BattleContext(BattleControl{}, *new (data) BattleBranchData{}, *new (source) BattleOrigin{}, true) {}
    BattleContext(BattleBranchData *data, const BattleContext &parent)
        : BattleContext(static_cast<const BattleControl &>(parent), *new (data) BattleBranchData(parent.branch),
                        parent.origin, false) {}
    BattleContext(const BattleContext &) = delete;
    BattleContext &operator=(const BattleContext &) = delete;
    ~BattleContext() {
        branch.~BattleBranchData();
        if (ownsOrigin) origin.~BattleOrigin();
    }

    // Saved games predate the native split. Their field order is independent
    // of physical lanes, branch ownership, padding and backing addresses.
    template<class Archive> friend void visit(Archive &a, BattleContext &b) {
        if constexpr (Archive::reading) assert(b.ownsOrigin);
        a.fields(b.haveUsedDiscoveryAction, b.undefinedBehaviorEvoked, b.seed, b.floorNum, b.encounter,
                 b.loopCount, b.energyWasted, b.cardsDrawn, b.aiRng, b.cardRandomRng, b.miscRng,
                 b.monsterHpRng, b.potionRng, b.shuffleRng, b.ascension, b.outcome, b.inputState,
                 b.cardSelectInfo, b.monsterTurnIdx, b.isBattleOver, b.endTurnQueued, b.turnHasEnded,
                 b.skipMonsterTurn, b.stopAfterEnemyTurn, b.postEnemyTurnBoundary, b.pocketwatchCardsAtBoundary,
                 b.actionQueue, b.cardQueue, b.potionCount, b.potionCapacity, b.potions, b.turn, b.player,
                 b.monsters, b.cards, b.onUseRelicOrder, b.onEndTurnRelicOrder, b.onPostDrawRelicOrder,
                 b.curCardQueueItem, b.miscBits);
    }
