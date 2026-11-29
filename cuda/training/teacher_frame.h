#pragma once
#include "training/resource_row.h"
namespace sts::train {
constexpr int teacherCards = 371, playerBuffs = 110, monsterBuffs = 50;
constexpr int playerInputs = 3 + playerBuffs + 24 + 5;
struct TeacherRow {
    int owner, cut, prefix, category[3], potionSlot;
    int step, anchor, pickHandle[96];
    float hpFraction;
    float player[playerInputs];
    int enemyId[5], enemyMove[5], intent[5];
    float enemy[5][6 + monsterBuffs];
    int handId[10], pickId[96], pickPresent[96];
    float handUp[10], handFeatures[10][5], pickUp[96], pickCost[96];
    int pileId[3 * teacherCards], pileZone[3 * teacherCards];
    float pileFields[3 * teacherCards][3];
    int nPile, nPick, nLegal, ids[198];
    unsigned bits[198];
    float search[198][2];
    ExitRow resources;
};
} // namespace sts::train
