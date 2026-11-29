#pragma once
namespace sts {
struct RuleOperands {
    int id;
    int args[8];
    template<int Id, class... T> static RuleOperands make(T... values) {
        static_assert(Id > 0 && sizeof...(T) <= 8);
        return {Id, {int(values)...}};
    }
};
} // namespace sts
