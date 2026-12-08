#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
#include <unordered_map>
#include <vector>
namespace manti::detail {
// Internal lattice accumulation: caller enforces V50 global signed force bound.
class SparseForce {
    using Point=std::array<std::int64_t,3>;
    std::unordered_map<std::size_t,Point> entries_;
public:
    void clear() noexcept {entries_.clear();}
    void pair(std::size_t i,std::size_t j,unsigned axis,std::int64_t value){
        if(!value || i==j)return;
        entries_[i][axis]+=value;
        entries_[j][axis]-=value;
    }
    void reduce(std::vector<std::int64_t>& out) const noexcept {
        for(const auto& e:entries_)for(unsigned t=0;t<3;++t)out[3*e.first+t]+=e.second[t];
    }
    std::size_t touched()const noexcept{return entries_.size();}
    // Lower bound: excludes hash node linkage, allocator overhead and object metadata.
    std::size_t payload_bytes()const noexcept{return entries_.size()*sizeof(typename decltype(entries_)::value_type)+entries_.bucket_count()*sizeof(void*);}
};
inline void force_pair(std::vector<std::int64_t>& out,std::size_t i,std::size_t j,unsigned t,std::int64_t v) noexcept {
    out[3*i+t]+=v;out[3*j+t]-=v;
}
inline void force_pair(SparseForce& out,std::size_t i,std::size_t j,unsigned t,std::int64_t v){out.pair(i,j,t,v);}
}
