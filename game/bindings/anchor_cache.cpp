#include <future>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <list>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

class UpperValueRuntime {
    struct Entry { std::string key; float value; std::size_t cost; };
    using Entries=std::list<Entry>;
    Entries entries_;
    std::unordered_map<std::string_view,Entries::iterator> index_;
    std::map<std::string,std::uint64_t> arrayScopes_;
    std::deque<std::string> arrayScopeOrder_;
    int arrayThreads_;
    std::uint64_t nextScope_=0;
    std::size_t limit_,bytes_=0,peak_=0,requests_=0,misses_=0,hits_=0,duplicates_=0,evictions_=0;
    double keySeconds_=0,forwardSeconds_=0;
    bool busy_=false;
    static std::size_t entryCost(std::size_t rowBytes) { return rowBytes + sizeof(float) + 512; }
    void insert(std::string key,float value,std::size_t cost) {
        if(cost>limit_) return;
        while(!entries_.empty() && bytes_+cost>limit_) {
            const auto &entry=entries_.front();
            index_.erase(std::string_view(entry.key));bytes_-=entry.cost;
            entries_.pop_front();++evictions_;
        }
        entries_.push_back({std::move(key),value,cost});
        auto node=std::prev(entries_.end());index_.emplace(std::string_view(node->key),node);
        bytes_+=cost;peak_=std::max(peak_,bytes_);
    }
public:
    UpperValueRuntime(std::size_t maxBytes,int threads)
        :arrayThreads_(threads),limit_(maxBytes) {
        if(threads<1 || threads>256) throw std::invalid_argument("cache threads must be in [1,256]");
    }
    void clear() {
        if(busy_) throw std::runtime_error("cannot clear pending upper inference");
        index_.clear();entries_.clear();bytes_=0;
        nextScope_=0;
        arrayScopes_.clear();arrayScopeOrder_.clear();
    }
    py::dict stats() const {
        return py::dict("requests"_a=requests_,"misses"_a=misses_,"hits"_a=hits_,
            "batch_duplicates"_a=duplicates_,"evictions"_a=evictions_,"bytes"_a=bytes_,
            "peak_bytes"_a=peak_,"key_seconds"_a=keySeconds_,"forward_seconds"_a=forwardSeconds_);
    }
    std::size_t maxBytes() const { return limit_; }

    // A miss can take a different FP32 matrix shape after a restart. Persist
    // the exact values, schema IDs and LRU order for an in-flight frozen model.
    py::bytes checkpoint(const std::string &model) const {
        if (busy_ || model.empty()) throw std::invalid_argument("cache checkpoint requires an idle named model");
        std::string data("STSEXIT1", 8);
        auto word = [&](std::uint64_t value) {
            for (unsigned i=0; i<8; ++i) data.push_back(char(value >> (8*i)));
        };
        auto field = [&](const std::string &value) { word(value.size()); data.append(value); };
        field(model);
        word(limit_);
        word(nextScope_);
        word(arrayScopeOrder_.size());
        for (const auto &schema : arrayScopeOrder_) {
            field(schema);
            word(arrayScopes_.at(schema));
        }
        word(entries_.size());
        for (const auto &entry : entries_) {
            field(entry.key);
            std::uint32_t bits;
            static_assert(sizeof(bits) == sizeof(entry.value));
            std::memcpy(&bits, &entry.value, sizeof(bits));
            word(bits);
        }
        return py::bytes(data);
    }

    void restore(const py::bytes &saved, const std::string &model) {
        if (busy_ || model.empty()) throw std::invalid_argument("cache restore requires an idle named model");
        char *bytes;
        Py_ssize_t size;
        if (PyBytes_AsStringAndSize(saved.ptr(), &bytes, &size) != 0) throw py::error_already_set();
        std::string_view left(bytes, std::size_t(size));
        auto take = [&](std::uint64_t n) {
            if (n > left.size()) throw std::invalid_argument("truncated exit cache checkpoint");
            auto value = left.substr(0, std::size_t(n));
            left.remove_prefix(std::size_t(n));
            return value;
        };
        auto word = [&]() {
            const auto encoded = take(8);
            std::uint64_t value = 0;
            for (unsigned i=0; i<8; ++i) value |= std::uint64_t(static_cast<unsigned char>(encoded[i])) << (8*i);
            return value;
        };
        auto field = [&]() { return take(word()); };
        if (take(8) != "STSEXIT1" || field() != model || word() != limit_)
            throw std::invalid_argument("exit cache model, version or capacity differs");
        UpperValueRuntime restored(limit_, arrayThreads_);
        restored.nextScope_ = word();
        const auto schemas = word();
        if (schemas > 64) throw std::invalid_argument("invalid exit cache schema count");
        std::unordered_set<std::uint64_t> scopeIds;
        for (std::uint64_t i=0; i<schemas; ++i) {
            std::string schema(field());
            const auto id = word();
            if (id >= restored.nextScope_ || !scopeIds.insert(id).second ||
                !restored.arrayScopes_.emplace(schema, id).second)
                throw std::invalid_argument("invalid exit cache schema");
            restored.arrayScopeOrder_.push_back(std::move(schema));
        }
        const auto entries = word();
        for (std::uint64_t i=0; i<entries; ++i) {
            const auto key = field();
            const auto value = word();
            if (key.size() < sizeof(std::uint64_t) || value > UINT32_MAX || restored.index_.count(key))
                throw std::invalid_argument("invalid exit cache entry");
            std::uint64_t scope;
            std::memcpy(&scope, key.data(), sizeof(scope));
            const auto cost = entryCost(key.size() - sizeof(scope));
            if (scope >= restored.nextScope_ || cost > limit_ - restored.bytes_)
                throw std::invalid_argument("invalid exit cache entry size or scope");
            const auto bits = std::uint32_t(value);
            float score;
            std::memcpy(&score, &bits, sizeof(score));
            restored.insert(std::string(key), score, cost);
        }
        if (!left.empty()) throw std::invalid_argument("trailing exit cache checkpoint data");
        // Nodes stay at the same addresses across list::swap. Swap the index
        // with its nodes only once the entire checkpoint has been validated.
        entries_.swap(restored.entries_);
        index_.swap(restored.index_);
        arrayScopes_.swap(restored.arrayScopes_);
        arrayScopeOrder_.swap(restored.arrayScopeOrder_);
        nextScope_ = restored.nextScope_;
        bytes_ = restored.bytes_;
        peak_ = std::max(peak_, bytes_);
    }

    py::array_t<float> forwardArrays(py::dict observations,py::function callback) {
        return readArrays(observations,callback,false);
    }
    py::array_t<float> probeArrays(py::dict observations) {
        return readArrays(observations,py::none(),true);
    }
private:
    py::array_t<float> readArrays(py::dict observations,py::object callback,bool probe) {
        if(!arrayThreads_) throw std::runtime_error("array values require the array cache constructor");
        if(busy_) throw std::runtime_error("finish pending upper inference before another submission");
        struct Guard { bool &flag;explicit Guard(bool &f):flag(f){flag=true;}~Guard(){flag=false;} } guard(busy_);
        auto started=Clock::now();
        std::map<std::string,py::array> fields;
        py::ssize_t count=-1;
        for(auto item:observations) {
            auto a=py::array::ensure(item.second,py::array::c_style);
            if(!a || a.ndim()<1 || a.shape(0)<1 || (count>=0 && count!=a.shape(0)))
                throw std::invalid_argument("cache inputs require an equal nonempty batch");
            const auto kind=py::cast<std::string>(a.dtype().attr("kind"));
            if(kind.size()!=1 || std::string("biufc").find(kind[0])==std::string::npos)
                throw std::invalid_argument("cache inputs require numeric arrays");
            count=a.shape(0);fields.emplace(py::cast<std::string>(item.first),std::move(a));
        }
        if(fields.empty()) throw std::invalid_argument("cache inputs require an equal nonempty batch");
        auto predict=[&](py::dict batch,std::size_t size) {
            auto values=py::array_t<float,py::array::c_style>::ensure(callback(batch));
            if(!values || values.ndim()!=1 || values.size()!=static_cast<py::ssize_t>(size))
                throw std::invalid_argument("value callback must return one float32 value per missing row");
            return values;
        };
        py::array_t<float> result(count);auto *out=result.mutable_data();
        if(!probe) requests_+=count;
        if(probe) std::fill_n(out,count,std::numeric_limits<float>::quiet_NaN());
        if(!limit_) {
            if(probe) return result;
            misses_+=count;auto values=predict(observations,count);
            std::memcpy(out,values.data(),count*sizeof(float));forwardSeconds_+=elapsed(started);
            return result;
        }
        std::string schema;
        auto append=[&](const std::string &s) {schema+=std::to_string(s.size())+":"+s;};
        std::vector<const char *> inputs;
        std::vector<std::size_t> offsets{0};
        for(const auto &[name,a]:fields) {
            append(name);append(py::cast<std::string>(a.dtype().attr("str")));
            append(std::to_string(a.ndim()-1));
            for(py::ssize_t j=1;j<a.ndim();++j) append(std::to_string(a.shape(j)));
            inputs.push_back(static_cast<const char *>(a.data()));
            offsets.push_back(offsets.back()+a.nbytes()/count);
        }
        if(!arrayScopes_.count(schema)) {
            if(probe) return result;
            if(arrayScopes_.size()>=64) {arrayScopes_.erase(arrayScopeOrder_.front());arrayScopeOrder_.pop_front();}
            arrayScopes_[schema]=nextScope_++;arrayScopeOrder_.push_back(schema);
        }
        const auto header=arrayScopes_.at(schema);
        const std::size_t prefix=sizeof(header),cost=entryCost(offsets.back());
        std::vector<std::string> keys(count);
        std::vector<Entries::iterator> found(count,entries_.end());
        // Workers only read the original index. LRU touches and insertions
        // happen in input order after joining, preserving exact eviction.
        auto pack=[&](std::size_t i) {
            auto &key=keys[i];key.resize(prefix+offsets.back());std::memcpy(key.data(),&header,prefix);
            for(std::size_t k=0;k<inputs.size();++k) {
                const auto bytes=offsets[k+1]-offsets[k];
                if(bytes) std::memcpy(key.data()+prefix+offsets[k],inputs[k]+i*bytes,bytes);
            }
            const auto &index=index_;auto hit=index.find(key);
            if(hit!=index.end()) {found[i]=hit->second;out[i]=hit->second->value;}
        };
        {
            py::gil_scoped_release release;
            if(arrayThreads_>1 && count>=512) {
                const auto threads=std::min<std::size_t>(arrayThreads_, (count+63)/64);
                std::vector<std::future<void>> jobs;
                for(std::size_t lane=0;lane<threads;++lane){
                    jobs.push_back(std::async(std::launch::async,[&,lane] {
                        for(std::size_t i=lane;i<static_cast<std::size_t>(count);i+=threads) pack(i);
                    }));
                }
                for(auto &job:jobs) job.get();
            } else for(py::ssize_t i=0;i<count;++i) pack(i);
        }
        if(probe) return result;
        std::vector<std::size_t> missing,source(count);
        std::unordered_map<std::string_view,std::size_t> pending;
        for(py::ssize_t i=0;i<count;++i) {
            if(found[i]!=entries_.end()) {++hits_;entries_.splice(entries_.end(),entries_,found[i]);}
            else {
                const auto [entry,inserted]=pending.emplace(keys[i],missing.size());
                source[i]=entry->second;
                if(inserted) missing.push_back(i);else ++duplicates_;
            }
        }
        misses_+=missing.size();keySeconds_+=elapsed(started);
        if(missing.empty()) return result;
        started=Clock::now();py::dict batch;
        // Retain caller field order for the original graph input layout.
        for(auto item:observations) {
            const auto name=py::cast<std::string>(item.first);const auto &a=fields.at(name);
            std::vector<py::ssize_t> shape(a.shape(),a.shape()+a.ndim());shape[0]=missing.size();
            py::array selected(a.dtype(),shape);const auto bytes=a.nbytes()/count;
            for(std::size_t i=0;i<missing.size();++i) if(bytes)
                std::memcpy(static_cast<char *>(selected.mutable_data())+i*bytes,
                            static_cast<const char *>(a.data())+missing[i]*bytes,bytes);
            batch[item.first]=std::move(selected);
        }
        auto values=predict(batch,missing.size());forwardSeconds_+=elapsed(started);
        // Scatter before insertions can evict nodes referenced by found.
        for(py::ssize_t i=0;i<count;++i) if(found[i]==entries_.end()) out[i]=values.data()[source[i]];
        for(std::size_t i=0;i<missing.size();++i) insert(std::move(keys[missing[i]]),values.data()[i],cost);
        return result;
    }

};
} // namespace
void bind_anchor_cache(py::module_ &module) {
    py::class_<UpperValueRuntime>(module,"UpperValueRuntime")
        .def(py::init<std::size_t,int>())
        .def("forward_arrays",&UpperValueRuntime::forwardArrays)
        .def("probe_arrays",&UpperValueRuntime::probeArrays)
        .def("checkpoint",&UpperValueRuntime::checkpoint)
        .def("restore",&UpperValueRuntime::restore)
        .def("clear",&UpperValueRuntime::clear)
        .def_property_readonly("stats",&UpperValueRuntime::stats)
        .def_property_readonly("max_bytes",&UpperValueRuntime::maxBytes);
    module.attr("array_value_cache_version")=1;
}
