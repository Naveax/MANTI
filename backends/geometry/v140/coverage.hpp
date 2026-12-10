#pragma once
#include "../v139/tile.hpp"
#include <array>
#include <cstring>
#include <limits>
namespace manti::geometry140 {
using geometry139::Planes;using geometry139::PlaneRow;using geometry139::Bytes;
using geometry139::Location;
using ByteRows=std::vector<Bytes>;
using Count=std::array<std::size_t,4>;
struct Summary{
    std::vector<Count> rows;
    std::size_t covered=0;
    bool operator==(const Summary& b)const noexcept{return rows==b.rows&&covered==b.covered;}
};
inline unsigned pop(std::uint64_t x)noexcept{
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_popcountll(x));
#else
    unsigned n=0;while(x){x&=x-1;++n;}return n;
#endif
}
// Four 16-bit words, each with low and high bitplanes. Word order
// within the 64-bit value does not affect population count or union.
inline std::uint64_t load(const PlaneRow& row,std::size_t g)noexcept{
    std::uint64_t v=0;
    const auto n=std::min<std::size_t>(4,row.words().size()-g);
    if(n==4)std::memcpy(&v,row.words().data()+g,8);
    else for(std::size_t j=0;j<n;++j)v|=std::uint64_t(row.words()[g+j])<<(16*j);
    return v;
}
inline Summary summarize(const Planes& rows,std::size_t n){
    Summary out;out.rows.resize(rows.size());
    for(auto& row:rows)if(row.size()!=n)throw std::invalid_argument("row length");
    if(rows.empty())return out;
    constexpr std::uint64_t mask=UINT64_C(0x00ff00ff00ff00ff);
    const std::size_t words=n/8+(n%8!=0);
    for(std::size_t g=0;g<words;){
        std::uint64_t covered=0;
        for(std::size_t k=0;k<rows.size();++k){
            const auto w=load(rows[k],g),low=w&mask,high=(w>>8)&mask;
            const auto inside=high&~low,edge=low&~high,deg=low&high;
            auto& c=out.rows[k];c[1]+=pop(edge);c[2]+=pop(inside);c[3]+=pop(deg);
            covered|=low^high;
        }
        out.covered+=pop(covered);
        g+=std::min<std::size_t>(4,words-g);
    }
    for(auto& c:out.rows)c[0]=n-c[1]-c[2]-c[3];
    return out;
}
// Optimized comparison uses native byte rows without encoding or decoding.
// All public byte inputs are checked, including invalid values in SIMD lanes.
inline Summary scalar(const ByteRows& rows,std::size_t n){
    Summary out;out.rows.resize(rows.size());
    for(auto& row:rows)if(row.size()!=n)throw std::invalid_argument("row length");
    if(rows.empty())return out;
    for(std::size_t j=0;j<n;++j){
        bool covered=false;
        for(std::size_t k=0;k<rows.size();++k){
            const unsigned v=rows[k][j];if(v>3)throw std::invalid_argument("location code");
            ++out.rows[k][v];covered|=v==1||v==2;
        }
        out.covered+=covered;
    }return out;
}
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
__attribute__((target("avx2"))) inline Summary byte_simd(const ByteRows& rows,std::size_t n){
    Summary out;out.rows.resize(rows.size());
    for(auto& row:rows)if(row.size()!=n)throw std::invalid_argument("row length");
    if(rows.empty())return out;
    const auto zero=_mm256_setzero_si256(),one=_mm256_set1_epi8(1),two=_mm256_set1_epi8(2),three=_mm256_set1_epi8(3);
    std::size_t j=0;
    for(;n-j>=32;j+=32){
        unsigned covered=0;
        for(std::size_t k=0;k<rows.size();++k){
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[k].data()+j));
            const unsigned a=unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,zero)));
            const unsigned b=unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,one)));
            const unsigned c=unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,two)));
            const unsigned d=unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,three)));
            if((a|b|c|d)!=UINT32_MAX)throw std::invalid_argument("location code");
            out.rows[k][1]+=pop(b);out.rows[k][2]+=pop(c);out.rows[k][3]+=pop(d);
            covered|=b|c;
        }out.covered+=pop(covered);
    }
    for(;j<n;++j){
        bool covered=false;
        for(std::size_t k=0;k<rows.size();++k){
            unsigned v=rows[k][j];if(v>3)throw std::invalid_argument("location code");
            if(v)++out.rows[k][v];covered|=v==1||v==2;
        }out.covered+=covered;
    }
    for(auto& c:out.rows)c[0]=n-c[1]-c[2]-c[3];
    return out;
}
#endif
inline Summary summarize_bytes(const ByteRows& rows,std::size_t n){
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
    if(manti::geometry124::available())return byte_simd(rows,n);
#endif
    return scalar(rows,n);
}
}
