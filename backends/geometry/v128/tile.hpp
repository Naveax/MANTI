#pragma once
#include "../v124/triangle.hpp"
#include <cstring>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#define MANTI128_AVX2 1
#else
#define MANTI128_AVX2 0
#endif
namespace manti::geometry128 {
using geometry124::I;using geometry124::Point;using geometry124::Triangle;
using geometry124::Queries;using geometry124::Locations;using geometry124::Location;
using S=std::int32_t;using U=std::uint64_t;
enum class Mode{scalar,adaptive,avx2};
static_assert(std::is_same_v<std::underlying_type_t<Location>,int> && sizeof(Location)==4);
static_assert(int(Location::outside)==0&&int(Location::boundary)==1&&int(Location::inside)==2&&int(Location::degenerate)==3);
using Bytes=std::vector<std::uint8_t>;
inline Locations decode(const Bytes& bytes){
    Locations out(bytes.size());
    for(std::size_t i=0;i<bytes.size();++i){
        if(bytes[i]>3)throw std::invalid_argument("invalid location code");
        out[i]=static_cast<Location>(bytes[i]);
    }
    return out;
}
class Tile{
    Point lo_,hi_;
    std::vector<std::int16_t> x_,y_;
    friend class Prepared;
    bool contains(Point p)const noexcept{return p[0]>=lo_[0]&&p[0]<=hi_[0]&&p[1]>=lo_[1]&&p[1]<=hi_[1];}
public:
    Tile(Point lo,Point hi,const Queries& q):lo_(lo),hi_(hi){
        for(unsigned j=0;j<2;++j)if(lo[j]>hi[j]||U(hi[j])-U(lo[j])>(U(1)<<14))throw std::invalid_argument("tile extent");
        x_.reserve(q.size());y_.reserve(q.size());
        for(auto p:q){
            bool ok=contains(p);
            // -1 is disjoint from valid local x in [0,16384].
            x_.push_back(ok?std::int16_t(p[0]-lo[0]):-1);y_.push_back(ok?std::int16_t(p[1]-lo[1]):0);
        }
    }
    std::size_t size()const noexcept{return x_.size();}
};
class Prepared{
    Point lo_,hi_;
    struct Edge{S x,y,c;};
    std::array<Edge,3> edges_{};
    bool degenerate_=false;
    std::uint8_t scalar(const Tile& q,std::size_t i)const noexcept{
        if(q.x_[i]<0)return 0;
        bool boundary=false;
        for(auto e:edges_){
            S v=e.x*q.x_[i]+e.y*q.y_[i]+e.c;
            if(v<0)return Location::outside;boundary|=v==0;
        }return boundary?1:2;
    }
#if MANTI128_AVX2
    __attribute__((target("avx2"))) void batch(const Tile& q,Bytes& out,std::size_t& i)const noexcept{
        auto zero=_mm256_setzero_si256();
        __m256i ax[3],ay[3],ac[3];
        for(unsigned j=0;j<3;++j){ax[j]=_mm256_set1_epi32(edges_[j].x);ay[j]=_mm256_set1_epi32(edges_[j].y);ac[j]=_mm256_set1_epi32(edges_[j].c);}
        for(;q.size()-i>=8;i+=8){
            auto x=_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q.x_.data()+i)));
            auto reject=_mm256_cmpgt_epi32(zero,x);
            if(_mm256_movemask_ps(_mm256_castsi256_ps(reject))==255){
                std::memset(out.data()+i,0,8);continue;
            }
            auto y=_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q.y_.data()+i)));
            auto boundary=zero;
            for(unsigned j=0;j<3;++j){
                auto v=_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ax[j],x),_mm256_mullo_epi32(ay[j],y)),ac[j]);
                reject=_mm256_or_si256(reject,_mm256_cmpgt_epi32(zero,v));
                boundary=_mm256_or_si256(boundary,_mm256_cmpeq_epi32(zero,v));
            }
            auto code=_mm256_andnot_si256(reject,_mm256_add_epi32(_mm256_set1_epi32(2),boundary));
            // Each dword is already in [0,2]. Pack low/high halves
            // in query order; saturation is therefore exact.
            auto words=_mm_packus_epi32(_mm256_castsi256_si128(code),_mm256_extracti128_si256(code,1));
            auto bytes=_mm_packus_epi16(words,_mm_setzero_si128());
            std::memcpy(out.data()+i,&bytes,8);
        }
    }
#endif
public:
    Prepared(const Tile& q,const Triangle& t):lo_(q.lo_),hi_(q.hi_){
        Triangle local;
        for(unsigned i=0;i<3;++i){
            if(!q.contains(t[i]))throw std::invalid_argument("triangle outside tile");
            for(unsigned j=0;j<2;++j)local[i][j]=t[i][j]-lo_[j];
        }
        int sign=geometry71::sign(geometry71::det2(local[0],local[1],local[2]));
        degenerate_=sign==0;if(degenerate_)return;
        // All local coordinates in [0,2^14]. Four products bound each
        // signed edge expression by 2^30. No unchecked narrowing.
        for(unsigned i=0;i<3;++i){
            auto a=local[i],b=local[(i+1)%3];
            I x=(a[1]-b[1])*sign,y=(b[0]-a[0])*sign;
            edges_[i]={S(x),S(y),S(-(x*a[0]+y*a[1]))};
        }
    }
    Bytes locate(const Tile& q,Mode mode=Mode::adaptive)const{
        if(q.lo_!=lo_||q.hi_!=hi_)throw std::invalid_argument("tile domain mismatch");
        if(mode!=Mode::scalar&&mode!=Mode::adaptive&&mode!=Mode::avx2)throw std::invalid_argument("mode");
        const bool vec=mode!=Mode::scalar&&geometry124::available();
        if(mode==Mode::avx2&&!vec)throw std::invalid_argument("AVX2 unavailable");
        if(degenerate_)return Bytes(q.size(),3);
        Bytes out(q.size());std::size_t i=0;
#if MANTI128_AVX2
        if(vec)batch(q,out,i);
#endif
        for(;i<q.size();++i)out[i]=scalar(q,i);
        return out;
    }
};
}
#undef MANTI128_AVX2
