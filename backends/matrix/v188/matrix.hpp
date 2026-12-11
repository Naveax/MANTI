#pragma once
#include "../v187/matrix.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace manti::matrix188 {
using matrix176::I;
using matrix176::Values;
using matrix176::Shape;

enum class Route : unsigned { dense=0, exact_axis=1 };
struct Stats {
    Route route=Route::dense;
    std::size_t sampled_reads=0;
    std::size_t row_matches=0;
    std::size_t col_matches=0;
    std::uint64_t products=0;
    unsigned isa=0;
};

// Deliberately tiny input-dependent dispatch with bounded evidence.
// Probe equality is *not* an equality proof and never enables elimination.
// Only the selected exact engine may certify identical axes.
template<class Read>
inline std::size_t hints(std::size_t count,std::size_t width,Read read,
                         std::size_t& reads) {
    const std::array<std::array<std::size_t,2>,4> pairs{{
        {{0,1}},{{0,count/2}},{{count/4,3*count/4}},{{count/2,count-1}}
    }};
    const std::array<std::size_t,4> sample{{0,width/3,width/2,width-1}};
    std::size_t hits=0;
    for(const auto& pair:pairs) {
        if(pair[0]==pair[1])continue;
        bool equal=true;
        for(auto k:sample) {
            reads+=2;
            if(read(pair[0],k)!=read(pair[1],k)){equal=false;break;}
        }
        hits+=equal;
    }
    return hits;
}

inline Values multiply(Shape s,const Values& a,const Values& b,Stats& st,bool allow=true) {
    if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
       a.size()!=s.m*s.k||b.size()!=s.k*s.n)
        throw std::invalid_argument("dispatcher shape");
    Stats next;
    const auto full=std::uint64_t(s.m)*s.k*s.n;
    next.products=full;
    // The dense shortcut avoids even sampling overhead on small matrices.
    if(full>32768&&s.m>=8&&s.n>=8&&s.k>=8) {
        next.row_matches=hints(s.m,s.k,
            [&](std::size_t i,std::size_t k){return a[i*s.k+k];},
            next.sampled_reads);
        next.col_matches=hints(s.n,s.k,
            [&](std::size_t j,std::size_t k){return b[k*s.n+j];},
            next.sampled_reads);
    }
    // A heuristic may select an engine, never alter exactness.
    if(next.row_matches>=2||next.col_matches>=2) {
        matrix178::Stats z;
        auto result=matrix178::multiply(s,a,b,z,allow,true);
        next.route=Route::exact_axis;
        next.isa=z.isa;
        next.products=z.products;
        st=next;
        return result;
    }
    const auto bounds=matrix176::validate(s,a,b);
    auto result=matrix176::dense(s,a,b,bounds,allow,next.isa);
    next.route=Route::dense;
    st=next;
    return result;
}
} // namespace manti::matrix188
