"""Lower draw, discard and damage callbacks inside the native battle engine."""
import re

from training_battle import CARD_FIELDS, replace_once, write


def method(source, name):
    found = re.search(r"^(?:__noinline__ )?void " + re.escape(name) + r"\([^\n]*\) \{.*?^\}", source, re.M | re.S)
    if not found:
        raise ValueError(f"missing native card transition {name}")
    return found[0]


def hand_assignments(source, owner, expected):
    pattern = rf"^( +){re.escape(owner)}hand\[([^\]\n]+)\] = ([^;\n]+);"
    def store(m):
        return f"{m[1]}{owner}writeHandSlot({m[2]}, {m[3]});"
    source, count = re.subn(pattern, store, source, flags=re.M)
    if count != expected:
        raise ValueError(f"native hand membership writes changed: expected {expected}, got {count}")
    return source


def emit_card_transitions(game, program):
    existing = program / "combat/CardManager.h"
    header = (existing if existing.is_file() else game / "include/combat/CardManager.h").read_text()
    fields = ", ".join("c." + name for name in CARD_FIELDS)
    index = '''        #include "training/native_hand_slots.inc"
        template<class Archive> friend void visit(Archive &a, CardManager &c) {
            a.fields(FIELDS);
            if constexpr (Archive::reading) {
                c.mindBlastSlots = c.skillSlots = 0;
                for (int i = 0; i < c.cardsInHand; ++i) c.indexHandSlot(i);
            }
        }
'''.replace("FIELDS", fields)
    write(program / "combat/CardManager.h", replace_once(header, "        void init(", index + "        void init("))
    path = program / "src/combat/BattleContext.cpp"
    battle = path.read_text()
    battle = replace_once(battle, '#include "combat/BattleContext.h"',
                          '#include "combat/BattleContext.h"\n#include "training/native_hand_changes.h"')
    # A bulk discard always removes the last hand slot. Nothing in the
    # callback can change a different slot's identity, the draw pile, or the
    # next discard choice. Preserve the first removed card's unrefreshed value.
    name = "BattleContext::discardAtEndOfTurnHelper"
    old = method(battle, name)
    new = replace_once(old, "    for (int i = temp-1; i >= 0; --i) {", """    const bool corruption = player.hasStatus<PS::CORRUPTION>();
    const int drawSize = static_cast<int>(cards.drawPile.size());
    for (int i = temp-1; i >= 0; --i) {
        training_battle::refreshHandCard(cards.hand[i], drawSize, corruption, temp - 1 - i);""")
    battle = replace_once(battle, old, replace_once(new, "        onCardDrawOrDiscard();\n", ""))
    name = "BattleContext::onAfterUseCard"
    old = method(battle, name)
    battle = replace_once(battle, old, replace_once(old, "            onCardDrawOrDiscard();",
                                                    "            onCardDrawOrDiscard();\n            return;"))
    name = "BattleContext::onCardDrawOrDiscard"
    old = method(battle, name)
    guard = "if (player.hasStatus<PS::CORRUPTION>()) cards.onCorruptionDrawOrDiscard();\n    applyPowersToHand();"
    battle = replace_once(battle, old, replace_once(old, guard, "training_battle::finishDraw(*this, cards.cardsInHand, 1);"))
    old = method(battle, "BattleContext::applyPowersToHand")
    battle = replace_once(battle, old, old[:old.index("{")] +
                          "{ training_battle::refreshDamage(*this); }")
    write(path, hand_assignments(battle, "cards.", 9))

    path = program / "src/combat/CardManager.cpp"
    cards = (game / "src/combat/CardManager.cpp").read_text()
    cards = replace_once(cards, '#include "combat/BattleContext.h"',
                         '#include "combat/BattleContext.h"\n#include "training/native_hand_changes.h"')
    old = method(cards, "CardManager::draw")
    new = replace_once(old, "    int evolve =", "    const int originalHand = cardsInHand;\n    int evolve =")
    new = replace_once(new, "        bc.onCardDrawOrDiscard();\n", "")
    new = new[:new.rindex("}")] + "    training_battle::finishDraw(bc, originalHand, amount);\n}"
    cards = replace_once(cards, old, new)

    # Imported battles may carry stale derived counts. Repair the same fields
    # as the canonical engine, but visit each affected pile only once per hit.
    old = method(cards, "CardManager::recomputeDerivedState")
    scan = old[old.index("{") + 1:old.rindex("}")]
    scan = scan.replace("const auto &card", "auto &card")
    for counter in ("handBloodCardCount", "drawPileBloodCardCount", "discardPileBloodCardCount"):
        expr = counter + " += card.isBloodCard();"
        scan = replace_once(scan, expr, "if (card.isBloodCard()) {\n            ++" + counter +
                            ";\n            if (damage) card.tookDamage();\n        }")
    args = ("cardsInHand", "hand", "handNormalityCount", "handPainCount", "strikeCount",
            "handBloodCardCount", "drawPileBloodCardCount", "discardPileBloodCardCount", "drawPile", "discardPile")
    scan = re.sub(r"\b(" + "|".join(args) + r")\b", r"cards.\1", scan)
    helper = "template<bool damage> static void visitCombatCards(CardManager &cards) {" + scan + "}\n\n"
    cards = replace_once(cards, old, helper + old[:old.index("{")] + "{ visitCombatCards<false>(*this); }")
    old = method(cards, "CardManager::onTookDamage")
    cards = replace_once(cards, old, old[:old.index("{")] + "{ visitCombatCards<true>(*this); }")
    write(path, hand_assignments(cards, "", 2))
