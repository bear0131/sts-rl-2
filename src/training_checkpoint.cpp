#include "training_checkpoint.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace sts::train {
namespace {
using Bytes = std::vector<unsigned char>;
using U64 = std::uint64_t;
void require(bool ok, const std::string &what) {
    if (!ok)
        throw std::runtime_error("checkpoint: " + what);
}
struct View {
    const unsigned char *data;
    std::size_t size;
    View part(U64 begin, U64 n) const {
        require(begin <= size && n <= size - begin, "truncated archive");
        return {data + begin, std::size_t(n)};
    }
    U64 number(U64 pos, unsigned n) const {
        auto p = part(pos, n);
        U64 v = 0;
        for (unsigned i = 0; i < n; ++i)
            v |= U64(p.data[i]) << (8 * i);
        return v;
    }
    std::string str() const { return {reinterpret_cast<const char *>(data), size}; }
};

class Records {
    std::map<std::string, View> files;

  public:
    explicit Records(View file) {
        require(file.size >= 22, "not a zip archive");
        auto end = file.size - 22;
        while (file.number(end, 4) != 0x06054b50 || file.number(end + 20, 2) != file.size - end - 22) {
            require(end > 0 && file.size - end < 65558, "missing zip directory");
            --end;
        }
        const auto count = file.number(end + 10, 2);
        require(count != 65535 && !file.number(end + 4, 4), "unsupported multi-volume or large zip directory");
        auto pos = file.number(end + 16, 4);
        std::string prefix;
        for (U64 i = 0; i < count; ++i) {
            require(file.number(pos, 4) == 0x02014b50, "invalid zip entry");
            const auto size = file.number(pos + 24, 4), nameSize = file.number(pos + 28, 2);
            const auto local = file.number(pos + 42, 4);
            require(file.number(pos + 10, 2) == 0 && !(file.number(pos + 8, 2) & 1) &&
                        size == file.number(pos + 20, 4) && file.number(local, 4) == 0x04034b50,
                    "expected a stored tensor record");
            const auto path = file.part(pos + 46, nameSize).str();
            const auto slash = path.find('/');
            require(slash != std::string::npos, "missing checkpoint folder");
            if (!i)
                prefix = path.substr(0, slash + 1);
            require(path.compare(0, prefix.size(), prefix) == 0, "inconsistent checkpoint root");
            const auto data = local + 30 + file.number(local + 26, 2) + file.number(local + 28, 2);
            require(files.emplace(path.substr(prefix.size()), file.part(data, size)).second,
                    "duplicate record");
            pos += 46 + nameSize + file.number(pos + 30, 2) + file.number(pos + 32, 2);
        }
        require(get("byteorder").str() == "little", "unsupported tensor byte order");
    }
    View get(const std::string &key) const {
        auto it = files.find(key);
        require(it != files.end(), "missing " + key);
        return it->second;
    }
};

// Protocol 2 is the format of the training checkpoints. Keep object identity for
// memoized dictionaries and lists. Rebuilds are represented as inert data nodes.
struct Node;
using N = std::shared_ptr<Node>;
enum class Kind { Mark, None, Integer, String, List, Dictionary, Global, Call, Storage, Other };
struct Node {
    Kind kind;
    std::string text;
    U64 lo = 0, hi = 0;
    bool negative = false;
    std::vector<N> items;
    explicit Node(Kind k) : kind(k) {}
};
N node(Kind k) { return std::make_shared<Node>(k); }
N stringNode(Kind k, std::string text) {
    auto v = node(k);
    v->text = std::move(text);
    return v;
}
N integer(U64 lo) {
    auto v = node(Kind::Integer);
    v->lo = lo;
    return v;
}
U64 natural(const N &n) {
    require(n->kind == Kind::Integer && !n->negative && !n->hi, "expected unsigned integer");
    return n->lo;
}
std::string text(const N &n) {
    require(n->kind == Kind::String, "expected text");
    return n->text;
}
N lookup(const N &dict, const std::string &name) {
    require(dict->kind == Kind::Dictionary && !(dict->items.size() % 2), "expected dictionary for " + name);
    for (std::size_t i = 0; i < dict->items.size(); i += 2)
        if (dict->items[i]->kind == Kind::String && dict->items[i]->text == name)
            return dict->items[i + 1];
    return {};
}
N field(const N &dict, const std::string &name) {
    if (auto entry = lookup(dict, name)) return entry;
    throw std::runtime_error("checkpoint: missing field " + name);
}
class Pickle {
    View data;
    std::size_t at = 0;
    std::vector<N> stack;
    std::vector<std::size_t> marks;
    std::unordered_map<U64, N> memo;
    View take(U64 n) {
        auto v = data.part(at, n);
        at += v.size;
        return v;
    }
    U64 word(unsigned n) { return take(n).number(0, n); }
    std::string line() {
        const auto start = at;
        while (at < data.size && data.data[at] != '\n')
            ++at;
        require(at < data.size, "truncated global name");
        ++at;
        return data.part(start, at - start - 1).str();
    }
    N pop() {
        require(!stack.empty() && stack.back()->kind != Kind::Mark, "invalid pickle stack");
        auto v = stack.back();
        stack.pop_back();
        return v;
    }
    std::vector<N> group() {
        require(!marks.empty(), "missing mark");
        const auto b = marks.back();
        marks.pop_back();
        require(b < stack.size() && stack[b]->kind == Kind::Mark, "invalid mark");
        std::vector<N> out(stack.begin() + b + 1, stack.end());
        stack.resize(b);
        return out;
    }
    void sequence(std::vector<N> values, Kind k = Kind::List) {
        auto v = node(k);
        v->items = std::move(values);
        stack.push_back(v);
    }
    void append(std::vector<N> values, Kind k) {
        require(!stack.empty() && stack.back()->kind == k && (k != Kind::Dictionary || values.size() % 2 == 0),
                "invalid collection update");
        auto &dest = stack.back()->items;
        dest.insert(dest.end(), values.begin(), values.end());
    }
    void save(U64 id) {
        require(!stack.empty() && memo.emplace(id, stack.back()).second, "invalid memo assignment");
    }
    void load(U64 id) {
        auto i = memo.find(id);
        require(i != memo.end(), "invalid memo reference");
        stack.push_back(i->second);
    }

  public:
    explicit Pickle(View file) : data(file) {}
    N read() {
        require(word(1) == 128 && word(1) == 2, "expected pickle protocol 2");
        while (at < data.size) {
            const auto code = word(1);
            switch (code) {
            case '.':
                require(stack.size() == 1 && marks.empty() && at == data.size, "invalid root");
                return stack.front();
            case '(':
                marks.push_back(stack.size());
                stack.push_back(node(Kind::Mark));
                break;
            case 'N':
                stack.push_back(node(Kind::None));
                break;
            case 'K':
            case 'M':
            case 'J': {
                auto n = integer(word(code == 'K' ? 1 : code == 'M' ? 2 : 4));
                if (code == 'J' && (n->lo >> 31)) {
                    n->lo |= 0xffffffff00000000ull;
                    n->negative = true;
                }
                stack.push_back(n);
                break;
            }
            case 0x88:
            case 0x89:
                stack.push_back(integer(code == 0x88));
                break;
            case 0x8a:
            case 0x8b: {
                const auto v = take(word(code == 0x8a ? 1 : 4));
                auto n = integer(0);
                n->negative = v.size && (v.data[v.size - 1] & 128);
                require(v.size <= 16 || (v.size == 17 && v.data[16] == 0), "integer exceeds 128 bits");
                n->lo = v.number(0, std::min<std::size_t>(8, v.size));
                if (v.size > 8)
                    n->hi = v.number(8, std::min<std::size_t>(8, v.size - 8));
                stack.push_back(n);
                break;
            }
            case 'G':
                take(8);
                stack.push_back(node(Kind::Other));
                break;
            case 'X':
            case 'T':
            case 'U':
                stack.push_back(stringNode(Kind::String, take(word(code == 'U' ? 1 : 4)).str()));
                break;
            case 'c': {
                auto mod = line();
                auto name = line();
                stack.push_back(stringNode(Kind::Global, mod + "." + name));
                break;
            }
            case ']':
            case ')':
                sequence({});
                break;
            case '}':
                sequence({}, Kind::Dictionary);
                break;
            case 't':
            case 'l':
                sequence(group());
                break;
            case 'd':
                sequence(group(), Kind::Dictionary);
                break;
            case 0x85:
            case 0x86:
            case 0x87: {
                std::vector<N> v(code - 0x84);
                for (auto i = v.rbegin(); i != v.rend(); ++i)
                    *i = pop();
                sequence(std::move(v));
                break;
            }
            case 'a':
                append({pop()}, Kind::List);
                break;
            case 'e':
                append(group(), Kind::List);
                break;
            case 's': {
                auto v = pop();
                auto k = pop();
                append({k, v}, Kind::Dictionary);
                break;
            }
            case 'u':
                append(group(), Kind::Dictionary);
                break;
            case 'q':
                save(word(1));
                break;
            case 'r':
                save(word(4));
                break;
            case 'h':
                load(word(1));
                break;
            case 'j':
                load(word(4));
                break;
            case 'R':
            case 0x81: {
                auto args = pop();
                auto ctor = pop();
                require(ctor->kind == Kind::Global, "invalid constructor tag");
                if (ctor->text == "collections.OrderedDict") {
                    require(args->items.empty(), "unexpected OrderedDict constructor");
                    sequence({}, Kind::Dictionary);
                } else {
                    auto v = stringNode(Kind::Call, ctor->text);
                    v->items = {args};
                    stack.push_back(v);
                }
                break;
            }
            case 'b': {
                auto attrs = pop();
                require(!stack.empty(), "invalid BUILD");
                if (stack.back()->kind == Kind::Call)
                    stack.back()->items.push_back(attrs);
                break;
            }
            case 'Q': {
                auto spec = pop();
                auto s = node(Kind::Storage);
                s->items = spec->items;
                stack.push_back(s);
                break;
            }
            default:
                throw std::runtime_error("checkpoint: unsupported data opcode " + std::to_string(code) +
                                         " at " + std::to_string(at - 1));
            }
        }
        throw std::runtime_error("checkpoint: missing pickle end");
    }
};
std::vector<std::int64_t> dimensions(const N &seq) {
    require(seq->kind == Kind::List, "invalid tensor dimensions");
    std::vector<std::int64_t> dims;
    for (auto &v : seq->items) {
        auto n = natural(v);
        require(n <= INT64_MAX, "dimension overflow");
        dims.push_back(n);
    }
    return dims;
}
Parameter tensor(const Records &records, const std::string &name, const N &value) {
    require(value->kind == Kind::Call && value->text == "torch._utils._rebuild_tensor_v2",
            "invalid tensor " + name);
    auto &args = value->items.at(0)->items;
    auto &store = args.at(0)->items;
    require(args.at(0)->kind == Kind::Storage && store.size() == 5 && text(store[0]) == "storage",
            "invalid storage " + name);
    const auto dtype = store[1]->text;
    static const std::map<std::string, unsigned> bytes = {
        {"torch.FloatStorage", 4}, {"torch.LongStorage", 8},    {"torch.IntStorage", 4},
        {"torch.BoolStorage", 1},  {"torch.ByteStorage", 1},    {"torch.DoubleStorage", 8},
        {"torch.HalfStorage", 2},  {"torch.BFloat16Storage", 2}};
    auto it = bytes.find(dtype);
    require(it != bytes.end(), "unsupported dtype " + dtype);
    auto raw = records.get("data/" + text(store[2]));
    auto shape = dimensions(args.at(2)), stride = dimensions(args.at(3));
    require(raw.size % it->second == 0 && natural(store[4]) == raw.size / it->second &&
                shape.size() == stride.size(),
            "invalid storage size");
    const auto offset = natural(args.at(1));
    U64 extent = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (!shape[i]) {
            extent = 0;
            break;
        }
        require(!stride[i] || U64(shape[i] - 1) <= (UINT64_MAX - extent) / stride[i], "tensor extent overflow");
        extent += U64(shape[i] - 1) * stride[i];
    }
    require(offset <= raw.size / it->second && extent <= raw.size / it->second - offset,
            "tensor view outside storage");
    return {name,
            dtype,
            std::move(shape),
            std::move(stride),
            raw.data + offset * it->second,
            std::size_t(extent * it->second)};
}
} // namespace
Checkpoint Checkpoint::read(const std::filesystem::path &path) { return decode(path,true); }
Checkpoint Checkpoint::readModel(const std::filesystem::path &path) { return decode(path,false); }
Checkpoint Checkpoint::decode(const std::filesystem::path &path, bool includeJournals) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    require(bool(in), "cannot open input");
    const auto length = in.tellg();
    require(length > 0, "empty input");
    in.seekg(0);
    auto contents = std::make_shared<Bytes>(static_cast<std::size_t>(length));
    in.read(reinterpret_cast<char *>(contents->data()), length);
    require(bool(in), "incomplete input");
    Records records({contents->data(), contents->size()});
    auto root = Pickle(records.get("data.pkl")).read();
    auto integerField = [](const N &dict, const char *key) {
        auto v = natural(field(dict, key));
        require(v <= INT32_MAX, std::string(key) + " out of range");
        return int(v);
    };
    Checkpoint cp;
    cp.archive = contents;
    cp.rank = integerField(root, "rank");
    cp.round = integerField(root, "round");
    if(auto digest=lookup(root,"native_boundary_sha256"))cp.nativeBoundaryDigest=text(digest);
    if(auto source=lookup(root,"starts")){
        // NumPy protocol 2 stores a bool vector as (shape, dtype, ..., raw bytes).
        // Decode only the uint8 values 0 and 1, without invoking pickle constructors.
        if(source->kind==Kind::List){
            for(const auto &v:source->items){
                auto bit=natural(v);require(bit<=1,"invalid episode start");cp.starts.push_back(bit);
            }
        } else {
            require(source->kind==Kind::Call && source->items.size()==2,"unsupported episode start vector");
            const auto &attrs=source->items[1]->items;
            require(attrs.size()==5 && attrs[1]->items.size()==1,"invalid episode start dimensions");
            const auto &dtype=attrs[2];
            require(dtype->kind==Kind::Call && !dtype->items.empty() && !dtype->items[0]->items.empty() &&
                    text(dtype->items[0]->items[0])=="b1","expected boolean episode starts");
            auto bytes=attrs[4];
            if(bytes->kind==Kind::Call){
                require(bytes->text=="_codecs.encode" && bytes->items.size()==1 &&
                        bytes->items[0]->items.size()==2 && text(bytes->items[0]->items[1])=="latin1",
                        "unsupported episode start storage");
                bytes=bytes->items[0]->items[0];
            }
            const auto data=text(bytes);
            require(data.size()==natural(attrs[1]->items[0]),"invalid episode start length");
            for(unsigned char bit:data){require(bit<=1,"invalid episode start bit");cp.starts.push_back(bit);}
        }
    }
    const auto signature = field(root, "signature");
    if (auto shared = lookup(signature, "shared_hand_slot"))
        cp.sharedHandSlot = natural(shared) != 0;
    const auto config = field(signature, "config");
    cp.normalBudget = integerField(config, "normal_budget");
    cp.bossBudget = integerField(config, "boss_budget");
    require(cp.normalBudget > 0 && cp.bossBudget >= cp.normalBudget && cp.bossBudget <= 100000,
            "invalid search budget");
    auto &weights = field(root, "agent")->items;
    require(!weights.empty() && weights.size() % 2 == 0, "invalid weights");
    for (std::size_t i = 0; i < weights.size(); i += 2)
        cp.parameters.push_back(tensor(records, text(weights[i]), weights[i + 1]));
    if(auto games=lookup(root,"games")){
        for(const auto &game:games->items){
            std::pair<int,int> clock{-1,0};
            const auto wrappers=lookup(game,"wrappers");
            if(wrappers) for(const auto &wrapper:wrappers->items){
                if(text(field(wrapper,"kind"))!="time_limit")continue;
                const auto state=field(wrapper,"state");
                clock={integerField(state,"elapsed_steps"),integerField(state,"max_episode_steps")};
                require(clock.first>=0 && clock.second>0 && clock.first<=clock.second,"invalid episode clock");
            }
            cp.episodeClocks.push_back(clock);
        }
    }
    if (!includeJournals) return cp;
    auto &games = field(root, "games")->items;
    auto &random = field(root, "rng")->items;
    require(!games.empty() && random.size() == games.size() + 2 &&
                games.size() <= INT32_MAX / (2 * cp.bossBudget),
            "unexpected number of games or random streams");
    for (std::size_t i = 0; i < games.size(); ++i) {
        auto base = field(games[i], "base");
        require(natural(field(base, "split_targets")) && natural(field(base, "combat_exit_anchor")) &&
                    text(field(base, "reward_flow")) == "sequential-v1" &&
                    text(field(base, "combat_rules")) == "heavenly-punishment-v1" &&
                    text(field(base, "combat_action_contract")) == "autoregressive-v2",
                "unsupported run contract");
        Episode e{natural(field(base, "backend_seed")),
                  {},
                  text(field(games[i], "visible_observation_sha256")),
                  text(field(base, "action_mask_sha256")),
                  std::size_t(natural(field(base, "combat_exit_anchor_start_action"))),
                  std::size_t(natural(field(base, "combat_rules_start_action")))};
        for (auto &record : field(base, "actions")->items) {
            auto kind = text(field(record, "kind"));
            require(kind == "thin" || kind == "native", "unknown episode action");
            auto id = natural(field(record, kind == "thin" ? "action" : "action_bits"));
            require(id <= UINT32_MAX, "invalid button");
            e.journal.push_back(
                {kind == "thin" ? EpisodeAction::Kind::PublicButton : EpisodeAction::Kind::NativeCombat,
                 std::uint32_t(id)});
        }
        cp.episodes.push_back(std::move(e));
        auto inc = field(field(random[i], "state"), "inc");
        require(text(field(random[i], "bit_generator")) == "PCG64" && inc->kind == Kind::Integer &&
                    !inc->negative,
                "invalid PCG stream");
        cp.lanes.push_back({rollout::importLaneKey(inc->lo, inc->hi), 0});
    }
    rollout::validateLanes(cp.lanes);
    return cp;
}
} // namespace sts::train
