#pragma once
#include "../v124/triangle.hpp"
#include <cstring>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#define MANTI126_AVX2 1
#else
#define MANTI126_AVX2 0
#endif
namespace manti::geometry126 {
using geometry124::I;using geometry124::Point;using geometry124::Triangle;
using geometry124::Queries;using geometry124::Locations;using geometry124::Location;
using S=std::int32_t;using U=std::uint64_t;
enum class Mode{scalar,adaptive,avx2,legacy};
static_assert(std::is_same_v<std::underlying_type_t<Location>,int> && sizeof(Location)==4);
static_assert(int(Location::outside)==0&&int(Location::boundary)==1&&int(Location::inside)==2);
class Tile{
    Point lo_,hi_;
    std::vector<S> x_,y_,reject_;
    friend class Prepared;
    bool contains(Point p)const noexcept{return p[0]>=lo_[0]&&p[0]<=hi_[0]&&p[1]>=lo_[1]&&p[1]<=hi_[1];}
public:
    Tile(Point lo,Point hi,const Queries& q):lo_(lo),hi_(hi){
        for(unsigned j=0;j<2;++j)if(lo[j]>hi[j]||U(hi[j])-U(lo[j])>(U(1)<<14))throw std::invalid_argument("tile extent");
        x_.reserve(q.size());y_.reserve(q.size());reject_.reserve(q.size());
        for(auto p:q){
            bool ok=contains(p);
            x_.push_back(ok?S(p[0]-lo[0]):0);y_.push_back(ok?S(p[1]-lo[1]):0);reject_.push_back(ok?0:-1);
        }
    }
    std::size_t size()const noexcept{return x_.size();}
};
class Prepared{
    Point lo_,hi_;
    struct Edge{S x,y,c;};
    std::array<Edge,3> edges_{};
    bool degenerate_=false;
    Location scalar(const Tile& q,std::size_t i)const noexcept{
        if(q.reject_[i])return Location::outside;
        bool boundary=false;
        for(auto e:edges_){
            S v=e.x*q.x_[i]+e.y*q.y_[i]+e.c;
            if(v<0)return Location::outside;boundary|=v==0;
        }return boundary?Location::boundary:Location::inside;
    }
#if MANTI126_AVX2
    template<bool Legacy> __attribute__((target("avx2"))) void batch(const Tile& q,Locations& out,std::size_t& i)const noexcept{
        auto zero=_mm256_setzero_si256();
        __m256i ax[3],ay[3],ac[3];
        for(unsigned j=0;j<3;++j){ax[j]=_mm256_set1_epi32(edges_[j].x);ay[j]=_mm256_set1_epi32(edges_[j].y);ac[j]=_mm256_set1_epi32(edges_[j].c);}
        for(;q.size()-i>=8;i+=8){
            auto reject=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.reject_.data()+i));
            if(_mm256_movemask_ps(_mm256_castsi256_ps(reject))==255){
                if constexpr(Legacy){for(unsigned j=0;j<8;++j)out[i+j]=Location::outside;}
                else std::memcpy(out.data()+i,&zero,sizeof(zero));
                continue;
            }
            auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.x_.data()+i));
            auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.y_.data()+i));
            auto boundary=zero;
            for(unsigned j=0;j<3;++j){
                auto v=_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(ax[j],x),_mm256_mullo_epi32(ay[j],y)),ac[j]);
                reject=_mm256_or_si256(reject,_mm256_cmpgt_epi32(zero,v));
                boundary=_mm256_or_si256(boundary,_mm256_cmpeq_epi32(zero,v));
            }
            if constexpr(Legacy){
                unsigned r=_mm256_movemask_ps(_mm256_castsi256_ps(reject)),b=_mm256_movemask_ps(_mm256_castsi256_ps(boundary));
                for(unsigned j=0;j<8;++j)out[i+j]=(r&(1u<<j))?Location::outside:(b&(1u<<j))?Location::boundary:Location::inside;
            }else{
                // boundary = -1 or 0; adding 2 yields boundary=1, inside=2.
                // Outside always overrides boundary. Copy trivially copyable
                // valid enum representations, no aliasing through enum storage.
                auto code=_mm256_andnot_si256(reject,_mm256_add_epi32(_mm256_set1_epi32(2),boundary));
                std::memcpy(out.data()+i,&code,sizeof(code));
            }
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
    Locations locate(const Tile& q,Mode mode=Mode::adaptive)const{
        if(q.lo_!=lo_||q.hi_!=hi_)throw std::invalid_argument("tile domain mismatch");
        if(mode!=Mode::scalar&&mode!=Mode::adaptive&&mode!=Mode::avx2&&mode!=Mode::legacy)throw std::invalid_argument("mode");
        const bool vec=mode!=Mode::scalar&&geometry124::available();
        if((mode==Mode::avx2||mode==Mode::legacy)&&!vec)throw std::invalid_argument("AVX2 unavailable");
        if(degenerate_)return Locations(q.size(),Location::degenerate);
        Locations out(q.size());std::size_t i=0;
#if MANTI126_AVX2
        if(vec){if(mode==Mode::legacy)batch<true>(q,out,i);else batch<false>(q,out,i);}
#endif
        for(;i<q.size();++i)out[i]=scalar(q,i);
        return out;
    }
};
}
#undef MANTI126_AVX2
