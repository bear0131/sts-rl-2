"""Generate a short inline buffer for the GPU battle's variable-size containers."""
from training_battle import replace_once, write


def install(program, game, flex):
    # The device library already grows beyond the inline buffer with owned heap
    # storage. These are object sizes, independent of legal action or deck limits.
    header = (flex / "device_std.h").read_text()
    declarations = """enum class PlayerStatus : uint8_t;
namespace sts {
    enum class RelicId : uint8_t;
    struct CardInstance;
    struct PlayerBomb;
    namespace search { struct Action; }
}"""
    header = replace_once(header, "namespace sts {namespace search {struct Action;}}", declarations)
    capacities = [
        ("sts::search::Action", 32),
        ("sts::CardInstance", 32),
        ("sts::RelicId", 8),
        ("::PlayerStatus", 8),
        ("pair<::PlayerStatus,int16_t>", 16),
        ("sts::PlayerBomb", 4),
    ]
    specializations = "\n".join(
        f"template<> struct vector_capacity<{element}> {{ static constexpr int value = {count}; }};"
        for element, count in capacities
    )
    header = replace_once(header,
        "template<>struct vector_capacity<sts::search::Action>{static constexpr int value=2048;};",
        specializations)
    write(program / "device_std.h", header)

    # Give the element type a declaration before std::vector<Player::Bomb> is
    # instantiated. Keep Player::Bomb usable by the simulator and state codec.
    target = program / "combat/Player.h"
    player = (target if target.is_file() else game / "include/combat/Player.h").read_text()
    player = replace_once(player, """        struct Bomb {
            int turns;
            int damage;
        };""", "        using Bomb = PlayerBomb;")
    write(target, replace_once(player, "struct Player {",
        "struct PlayerBomb { int turns; int damage; };\n\nstruct Player {"))
