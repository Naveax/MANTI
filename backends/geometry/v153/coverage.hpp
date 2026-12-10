#pragma once
#include "../v140/coverage.hpp"
#include "../v124/triangle.hpp"
#include <cstring>
#include <type_traits>
#include <map>
#include <tuple>
#include <algorithm>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#define MANTI153_AVX2 1
#else
#define MANTI153_AVX2 0
#endif
namespace manti::geometry153 {
using geometry124::I;using geometry124::Point;using geometry124::Triangle;
using geometry124::Queries;using geometry124::Locations;using geometry124::Location;
using S=std::int32_t;using U=std::uint64_t;
enum class Mode{scalar,adaptive,avx2};
enum class PackMode{scalar,adaptive,avx2};
static_assert(std::is_same_v<std::underlying_type_t<Location>,int> && sizeof(Location)==4);
static_assert(int(Location::outside)==0&&int(Location::boundary)==1&&int(Location::inside)==2&&int(Location::degenerate)==3);
using Bytes=std::vector<std::uint8_t>;
class Tile{
    Point lo_,hi_;
    using Pair=std::array<std::int16_t,2>;
    static_assert(sizeof(Pair)==4);
    std::vector<Pair> xy_;
    friend class Prepared;
    friend class Batch;
    bool contains(Point p)const noexcept{return p[0]>=lo_[0]&&p[0]<=hi_[0]&&p[1]>=lo_[1]&&p[1]<=hi_[1];}
#if MANTI153_AVX2
    // Each 256-bit load contains two (int64 x,int64 y) points.
    // Full-width comparisons precede narrowing, and a rejection in either
    // coordinate replaces the entire point with the exact sentinel (-1,0).
    static_assert(sizeof(Point)==16&&std::is_trivially_copyable_v<Point>);
    __attribute__((target("avx2"))) static __m128i pack2(const Point* p,__m256i lo,__m256i hi)noexcept{
        __m256i v;std::memcpy(&v,p,sizeof(v));
        auto reject=_mm256_or_si256(_mm256_cmpgt_epi64(lo,v),_mm256_cmpgt_epi64(v,hi));
        reject=_mm256_or_si256(reject,_mm256_permute4x64_epi64(reject,_MM_SHUFFLE(2,3,0,1)));
        auto local=_mm256_sub_epi64(v,lo);
        local=_mm256_blendv_epi8(local,_mm256_setr_epi64x(-1,0,-1,0),reject);
        const auto select=_mm256_setr_epi8(0,1,8,9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
                                           0,1,8,9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
        auto small=_mm256_shuffle_epi8(local,select);
        return _mm_unpacklo_epi32(_mm256_castsi256_si128(small),_mm256_extracti128_si256(small,1));
    }
    __attribute__((target("avx2"))) void pack_batch(const Queries& q,std::size_t& i)noexcept{
        auto lo=_mm256_setr_epi64x(lo_[0],lo_[1],lo_[0],lo_[1]);
        auto hi=_mm256_setr_epi64x(hi_[0],hi_[1],hi_[0],hi_[1]);
        for(;q.size()-i>=4;i+=4){
            auto a=pack2(q.data()+i,lo,hi),b=pack2(q.data()+i+2,lo,hi);
            auto packed=_mm_unpacklo_epi64(a,b);
            std::memcpy(xy_.data()+i,&packed,sizeof(packed));
        }
    }
#endif
    Pair pack_scalar(Point p)const noexcept{
        return contains(p)?Pair{std::int16_t(p[0]-lo_[0]),std::int16_t(p[1]-lo_[1])}:Pair{-1,0};
    }
public:
    Tile(Point lo,Point hi,const Queries& q,PackMode mode=PackMode::adaptive):lo_(lo),hi_(hi){
        for(unsigned j=0;j<2;++j)if(lo[j]>hi[j]||U(hi[j])-U(lo[j])>(U(1)<<14))throw std::invalid_argument("tile extent");
        if(mode!=PackMode::scalar&&mode!=PackMode::adaptive&&mode!=PackMode::avx2)throw std::invalid_argument("pack mode");
        const bool vec=mode!=PackMode::scalar&&geometry124::available();
        if(mode==PackMode::avx2&&!vec)throw std::invalid_argument("AVX2 pack unavailable");
        if(vec){
            xy_.resize(q.size());std::size_t i=0;
#if MANTI153_AVX2
            pack_batch(q,i);
#endif
            for(;i<q.size();++i)xy_[i]=pack_scalar(q[i]);
        }else{
            xy_.reserve(q.size());for(auto p:q)xy_.push_back(pack_scalar(p));
        }
    }
    std::size_t size()const noexcept{return xy_.size();}
    bool same_encoding(const Tile& other)const noexcept{return lo_==other.lo_&&hi_==other.hi_&&xy_==other.xy_;}
};
class Prepared{
    friend class Batch;
    Point lo_,hi_;
    struct Edge{std::int16_t x,y;S c;};
    std::array<Edge,3> edges_{};
    bool degenerate_=false;
    Location scalar(const Tile::Pair& p)const noexcept{
        if(p[0]<0)return Location::outside;
        bool boundary=false;
        for(auto e:edges_){
            S v=e.x*p[0]+e.y*p[1]+e.c;
            if(v<0)return Location::outside;boundary|=v==0;
        }return boundary?Location::boundary:Location::inside;
    }
#if MANTI153_AVX2
    template<class T,class Q> __attribute__((target("avx2"))) void batch(const Q& q,std::vector<T>& out,std::size_t& i)const noexcept{
        auto zero=_mm256_setzero_si256();
        __m256i coeff[3],ac[3];
        for(unsigned j=0;j<3;++j){
            const auto x=edges_[j].x,y=edges_[j].y;
            coeff[j]=_mm256_setr_epi16(x,y,x,y,x,y,x,y,x,y,x,y,x,y,x,y);
            ac[j]=_mm256_set1_epi32(edges_[j].c);
        }
        const auto lo=_mm256_setr_epi64x(lo_[0],lo_[1],lo_[0],lo_[1]);
        const auto hi=_mm256_setr_epi64x(hi_[0],hi_[1],hi_[0],hi_[1]);
        for(;q.size()-i>=8;i+=8){
            __m256i xy;
            if constexpr(std::is_same_v<Q,Queries>){
                auto a=Tile::pack2(q.data()+i,lo,hi),b=Tile::pack2(q.data()+i+2,lo,hi);
                auto c=Tile::pack2(q.data()+i+4,lo,hi),d=Tile::pack2(q.data()+i+6,lo,hi);
                xy=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a,b)),_mm_unpacklo_epi64(c,d),1);
            }else xy=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.xy_.data()+i));
            // x is the low 16-bit lane of each pair on this x86 path.
            // Valid x in [0,16384]; -1 sentinel alone marks rejection.
            auto reject=_mm256_srai_epi32(_mm256_slli_epi32(xy,16),31);
            if(_mm256_movemask_ps(_mm256_castsi256_ps(reject))==255){
                std::memset(out.data()+i,0,8*sizeof(T));continue;
            }
            auto boundary=zero;
            for(unsigned j=0;j<3;++j){
                // Signed16 coefficients/coordinates have magnitude <=2^14.
                // Pair sum <=2^29, plus constant <=2^29: no overflow.
                auto v=_mm256_add_epi32(_mm256_madd_epi16(xy,coeff[j]),ac[j]);
                reject=_mm256_or_si256(reject,_mm256_cmpgt_epi32(zero,v));
                boundary=_mm256_or_si256(boundary,_mm256_cmpeq_epi32(zero,v));
            }
            auto code=_mm256_andnot_si256(reject,_mm256_add_epi32(_mm256_set1_epi32(2),boundary));
            if constexpr(std::is_same_v<T,Location>)std::memcpy(out.data()+i,&code,sizeof(code));
            else{
                auto words=_mm_packus_epi32(_mm256_castsi256_si128(code),_mm256_extracti128_si256(code,1));
                auto bytes=_mm_packus_epi16(words,_mm_setzero_si128());
                std::memcpy(out.data()+i,&bytes,8);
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
            edges_[i]={std::int16_t(x),std::int16_t(y),S(-(x*a[0]+y*a[1]))};
        }
    }
    Prepared(Point lo,Point hi,const Triangle& t):Prepared(Tile(lo,hi,Queries{},PackMode::scalar),t){}
private:
    Tile::Pair raw_pair(Point p)const noexcept{
        const bool ok=p[0]>=lo_[0]&&p[0]<=hi_[0]&&p[1]>=lo_[1]&&p[1]<=hi_[1];
        return ok?Tile::Pair{std::int16_t(p[0]-lo_[0]),std::int16_t(p[1]-lo_[1])}:Tile::Pair{-1,0};
    }
    template<class T,class Q> std::vector<T> run(const Q& q,Mode mode)const{
        if constexpr(std::is_same_v<Q,Tile>){
            if(q.lo_!=lo_||q.hi_!=hi_)throw std::invalid_argument("tile domain mismatch");
        }
        if(mode!=Mode::scalar&&mode!=Mode::adaptive&&mode!=Mode::avx2)throw std::invalid_argument("mode");
        const bool vec=mode!=Mode::scalar&&geometry124::available();
        if(mode==Mode::avx2&&!vec)throw std::invalid_argument("AVX2 unavailable");
        if(degenerate_)return std::vector<T>(q.size(),static_cast<T>(Location::degenerate));
        std::vector<T> out(q.size());std::size_t i=0;
#if MANTI153_AVX2
        if(vec)batch(q,out,i);
#endif
        for(;i<q.size();++i){
            if constexpr(std::is_same_v<Q,Queries>)out[i]=static_cast<T>(scalar(raw_pair(q[i])));
            else out[i]=static_cast<T>(scalar(q.xy_[i]));
        }
        return out;
    }
public:
    Locations locate(const Tile& q,Mode mode=Mode::adaptive)const{return run<Location>(q,mode);}
    Bytes locate_bytes(const Tile& q,Mode mode=Mode::adaptive)const{return run<std::uint8_t>(q,mode);}
    Locations locate_direct(const Queries& q,Mode mode=Mode::adaptive)const{return run<Location>(q,mode);}
    Bytes locate_direct_bytes(const Queries& q,Mode mode=Mode::adaptive)const{return run<std::uint8_t>(q,mode);}
};
// A single bounded window shared by all triangles. Each raw point is
// validated and narrowed once per call, then reused for all result rows.
// Each uint16 holds two eight-lane bitplanes, low byte = code bit 0.
// The final word has canonical zero padding; no host byte-order dependency
// in the logical representation. Access through checked methods.
using geometry140::Summary;using geometry140::Planes;
inline bool native_available()noexcept{
#if MANTI153_AVX2
    return geometry124::available()&&__builtin_cpu_supports("popcnt");
#else
    return false;
#endif
}
#if MANTI153_AVX2
__attribute__((target("popcnt"))) inline Summary resident_popcnt(const Planes& rows,std::size_t n){
    Summary out;out.rows.resize(rows.size());
    for(auto& r:rows)if(r.size()!=n)throw std::invalid_argument("row length");
    if(rows.empty())return out;
    constexpr std::uint64_t mask=UINT64_C(0x00ff00ff00ff00ff);
    const std::size_t words=n/8+(n%8!=0);
    for(std::size_t g=0;g<words;){
        std::uint64_t coverage=0;
        for(std::size_t k=0;k<rows.size();++k){
            const auto w=geometry140::load(rows[k],g);
            const auto low=w&mask,high=(w>>8)&mask;
            auto& c=out.rows[k];
            c[1]+=__builtin_popcountll(low&~high);
            c[2]+=__builtin_popcountll(high&~low);
            c[3]+=__builtin_popcountll(low&high);
            coverage|=low^high;
        }
        out.covered+=__builtin_popcountll(coverage);
        g+=std::min<std::size_t>(4,words-g);
    }
    for(auto& c:out.rows)c[0]=n-c[1]-c[2]-c[3];
    return out;
}
#endif
inline Summary summarize_resident(const Planes& rows,std::size_t n){
#if MANTI153_AVX2
    if(__builtin_cpu_supports("popcnt"))return resident_popcnt(rows,n);
#endif
    return geometry140::summarize(rows,n);
}
enum class CachePolicy{off,prepared};
enum class SinglePolicy{off,direct,early,accumulate};
enum class MultiPolicy{off,accumulate,compact,saturated,shared,partial};
class Batch{
    Point lo_,hi_;std::vector<Prepared> triangles_;
    SinglePolicy single_;
    MultiPolicy multi_;
#if MANTI153_AVX2
    struct alignas(32) Coeff{__m256i xy[3],c[3];};
    std::vector<Coeff> cached_;
    // Canonical affine key, equal only under exact sign reversal (no division).
    // Cache at most eight repeated edges; no per-query heap or unbounded scratch.
    static constexpr unsigned shared_limit=8;
    using EdgeKey=std::tuple<I,I,I>;
    struct EdgeRef{int slot=-1;bool reversed=false;};
    std::vector<std::array<EdgeRef,3>> shared_refs_;
    unsigned shared_count_=0;
    static std::pair<EdgeKey,bool> canonical(Prepared::Edge e)noexcept{
        I x=e.x,y=e.y,c=e.c;
        bool rev=x<0||(x==0&&(y<0||(y==0&&c<0)));
        return {{rev?-x:x,rev?-y:y,rev?-c:c},rev};
    }
    void make_shared_plan(){
        std::map<EdgeKey,std::size_t> counts;
        for(const auto& t:triangles_)if(!t.degenerate_)for(auto e:t.edges_)++counts[canonical(e).first];
        std::vector<std::pair<EdgeKey,std::size_t>> ranked;
        for(const auto& x:counts)if(x.second>1)ranked.push_back(x);
        std::sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b){return a.second!=b.second?a.second>b.second:a.first<b.first;});
        shared_count_=unsigned(std::min<std::size_t>(shared_limit,ranked.size()));
        if(!shared_count_)return;
        shared_refs_.resize(triangles_.size());
        for(std::size_t k=0;k<triangles_.size();++k)if(!triangles_[k].degenerate_)for(unsigned j=0;j<3;++j){
            auto key=canonical(triangles_[k].edges_[j]);
            for(unsigned s=0;s<shared_count_;++s)if(ranked[s].first==key.first){
                shared_refs_[k][j]={int(s),key.second};break;
            }
        }
    }
    struct alignas(32) SharedValues{
        __m256i values[shared_limit][32];
        std::uint32_t ready[shared_limit]{};
    };
    __attribute__((target("avx2,popcnt"))) static __m256i shared_edge(__m256i xy,const Coeff& cf,unsigned j,EdgeRef ref,SharedValues& cache,unsigned group)noexcept{
        if(ref.slot<0)return _mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[j]),cf.c[j]);
        const unsigned s=unsigned(ref.slot);
        const std::uint32_t bit=std::uint32_t(1)<<group;
        const auto zero=_mm256_setzero_si256();
        if(cache.ready[s]&bit){
            const auto v=cache.values[s][group];
            return ref.reversed?_mm256_sub_epi32(zero,v):v;
        }
        const auto v=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[j]),cf.c[j]);
        cache.values[s][group]=ref.reversed?_mm256_sub_epi32(zero,v):v;
        cache.ready[s]|=bit;
        return v;
    }
    __attribute__((target("avx2,popcnt"))) std::vector<Coeff> make_coefficients()const{
        std::vector<Coeff> coefficients(triangles_.size());
        for(std::size_t k=0;k<triangles_.size();++k){
            if(triangles_[k].degenerate_)continue;
            for(unsigned j=0;j<3;++j){
                auto e=triangles_[k].edges_[j];auto x=e.x,y=e.y;
                coefficients[k].xy[j]=_mm256_setr_epi16(x,y,x,y,x,y,x,y,x,y,x,y,x,y,x,y);
                coefficients[k].c[j]=_mm256_set1_epi32(e.c);
            }
        }
        return coefficients;
    }
    // Exactly one nondegenerate triangle: coverage is the sum of its
    // boundary and interior counts. No block scratch or union mask needed.
    __attribute__((target("avx2,popcnt"))) void direct_single(const Queries& q,Summary& out,std::size_t& i,std::size_t k)const{
        Coeff local;
        if(cached_.empty())for(unsigned j=0;j<3;++j){
            auto e=triangles_[k].edges_[j];auto x=e.x,y=e.y;
            local.xy[j]=_mm256_setr_epi16(x,y,x,y,x,y,x,y,x,y,x,y,x,y,x,y);
            local.c[j]=_mm256_set1_epi32(e.c);
        }
        const auto& cf=cached_.empty()?local:cached_[k];
        const auto lo=_mm256_setr_epi64x(lo_[0],lo_[1],lo_[0],lo_[1]);
        const auto hi=_mm256_setr_epi64x(hi_[0],hi_[1],hi_[0],hi_[1]);
        const auto zero=_mm256_setzero_si256();
        std::size_t boundaries=0,interiors=0;
        for(;q.size()-i>=8;i+=8){
            const auto* p=q.data()+i;
            auto a=Tile::pack2(p,lo,hi),b=Tile::pack2(p+2,lo,hi);
            auto c=Tile::pack2(p+4,lo,hi),d=Tile::pack2(p+6,lo,hi);
            auto xy=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a,b)),_mm_unpacklo_epi64(c,d),1);
            const auto exterior=_mm256_srai_epi32(_mm256_slli_epi32(xy,16),31);
            if(_mm256_movemask_ps(_mm256_castsi256_ps(exterior))==255)continue;
            const auto e0=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[0]),cf.c[0]);
            const auto e1=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[1]),cf.c[1]);
            const auto e2=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[2]),cf.c[2]);
            const auto least=_mm256_min_epi32(_mm256_min_epi32(e0,e1),e2);
            const auto reject=_mm256_or_si256(exterior,_mm256_cmpgt_epi32(zero,least));
            const unsigned bad=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(reject)));
            const unsigned edge=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(zero,least))));
            boundaries+=__builtin_popcount(edge&(255u^bad));
            interiors+=__builtin_popcount(255u^(bad|edge));
        }
        out.rows[k][1]+=boundaries;out.rows[k][2]+=interiors;
        out.covered+=boundaries+interiors;
    }
    __attribute__((target("avx2,popcnt"))) void accumulated_single(const Queries& q,Summary& out,std::size_t& i,std::size_t k)const{
        Coeff local;
        if(cached_.empty())for(unsigned j=0;j<3;++j){
            auto e=triangles_[k].edges_[j];auto x=e.x,y=e.y;
            local.xy[j]=_mm256_setr_epi16(x,y,x,y,x,y,x,y,x,y,x,y,x,y,x,y);
            local.c[j]=_mm256_set1_epi32(e.c);
        }
        const auto& cf=cached_.empty()?local:cached_[k];
        const auto lo=_mm256_setr_epi64x(lo_[0],lo_[1],lo_[0],lo_[1]);
        const auto hi=_mm256_setr_epi64x(hi_[0],hi_[1],hi_[0],hi_[1]);
        const auto zero=_mm256_setzero_si256();
        std::size_t covered=0,interiors=0;
        // Each lane accumulates at most 256 increments before reduction.
        // No intermediate signed32 overflow; totals <= logical query count.
        constexpr std::size_t groups_per_flush=256;
        for(;q.size()-i>=8;){
            const auto groups=std::min(groups_per_flush,(q.size()-i)/8);
            auto coverage_count=zero,inside_count=zero;
            for(std::size_t g=0;g<groups;++g,i+=8){
                const auto* p=q.data()+i;
                auto a=Tile::pack2(p,lo,hi),b=Tile::pack2(p+2,lo,hi);
                auto c=Tile::pack2(p+4,lo,hi),d=Tile::pack2(p+6,lo,hi);
                const auto xy=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a,b)),_mm_unpacklo_epi64(c,d),1);
                const auto exterior=_mm256_srai_epi32(_mm256_slli_epi32(xy,16),31);
                const auto e0=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[0]),cf.c[0]);
                const auto e1=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[1]),cf.c[1]);
                const auto e2=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[2]),cf.c[2]);
                const auto least=_mm256_min_epi32(_mm256_min_epi32(e0,e1),e2);
                const auto reject=_mm256_or_si256(exterior,_mm256_cmpgt_epi32(zero,least));
                const auto accepted=_mm256_xor_si256(reject,_mm256_set1_epi32(-1));
                const auto inside=_mm256_andnot_si256(exterior,_mm256_cmpgt_epi32(least,zero));
                // True masks are -1. Subtracting them increments by one.
                coverage_count=_mm256_sub_epi32(coverage_count,accepted);
                inside_count=_mm256_sub_epi32(inside_count,inside);
            }
            std::array<std::uint32_t,8> c,v;
            std::memcpy(c.data(),&coverage_count,32);std::memcpy(v.data(),&inside_count,32);
            for(unsigned j=0;j<8;++j){covered+=c[j];interiors+=v[j];}
        }
        out.rows[k][1]+=covered-interiors;out.rows[k][2]+=interiors;
        out.covered+=covered;
    }
    __attribute__((target("avx2,popcnt"))) void early_single(const Queries& q,Summary& out,std::size_t& i,std::size_t k)const{
        Coeff local;
        if(cached_.empty())for(unsigned j=0;j<3;++j){
            auto e=triangles_[k].edges_[j];auto x=e.x,y=e.y;
            local.xy[j]=_mm256_setr_epi16(x,y,x,y,x,y,x,y,x,y,x,y,x,y,x,y);
            local.c[j]=_mm256_set1_epi32(e.c);
        }
        const auto& cf=cached_.empty()?local:cached_[k];
        const auto lo=_mm256_setr_epi64x(lo_[0],lo_[1],lo_[0],lo_[1]);
        const auto hi=_mm256_setr_epi64x(hi_[0],hi_[1],hi_[0],hi_[1]);
        const auto zero=_mm256_setzero_si256();
        unsigned first=0;I best=-1;
        for(unsigned j=0;j<3;++j){
            auto e=triangles_[k].edges_[j];I x=e.x,y=e.y;
            I weight=(x<0?-x:x)+(y<0?-y:y);
            if(weight>best){best=weight;first=j;}
        }
        const unsigned second=(first+1)%3,third=(first+2)%3;
        const auto x0=cf.xy[first],x1=cf.xy[second],x2=cf.xy[third];
        const auto c0=cf.c[first],c1=cf.c[second],c2=cf.c[third];
        std::size_t boundaries=0,interiors=0;
        for(;q.size()-i>=8;i+=8){
            const auto* p=q.data()+i;
            auto a=Tile::pack2(p,lo,hi),b=Tile::pack2(p+2,lo,hi);
            auto c=Tile::pack2(p+4,lo,hi),d=Tile::pack2(p+6,lo,hi);
            auto xy=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a,b)),_mm_unpacklo_epi64(c,d),1);
            const auto exterior=_mm256_srai_epi32(_mm256_slli_epi32(xy,16),31);
            if(_mm256_movemask_ps(_mm256_castsi256_ps(exterior))==255)continue;
            const auto e0=_mm256_add_epi32(_mm256_madd_epi16(xy,x0),c0);
            // Negative on any inward edge proves exterior. Zero does not.
            const auto reject0=_mm256_or_si256(exterior,_mm256_cmpgt_epi32(zero,e0));
            if(_mm256_movemask_ps(_mm256_castsi256_ps(reject0))==255)continue;
            const auto e1=_mm256_add_epi32(_mm256_madd_epi16(xy,x1),c1);
            const auto e2=_mm256_add_epi32(_mm256_madd_epi16(xy,x2),c2);
            const auto least=_mm256_min_epi32(_mm256_min_epi32(e0,e1),e2);
            const auto reject=_mm256_or_si256(exterior,_mm256_cmpgt_epi32(zero,least));
            const unsigned bad=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(reject)));
            const unsigned edge=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(zero,least))));
            boundaries+=__builtin_popcount(edge&(255u^bad));
            interiors+=__builtin_popcount(255u^(bad|edge));
        }
        out.rows[k][1]+=boundaries;out.rows[k][2]+=interiors;
        out.covered+=boundaries+interiors;
    }
    // Byte order does not affect population count. All unused groups are
    // initialized to zero, and the four loads remain inside the array.
    __attribute__((target("popcnt"))) static unsigned packed_popcount(const std::array<std::uint8_t,32>& masks)noexcept{
        unsigned total=0;
        for(unsigned g=0;g<32;g+=8){std::uint64_t w;std::memcpy(&w,masks.data()+g,8);total+=__builtin_popcountll(w);}
        return total;
    }
    // Strictly positive omitted edges cannot change the sign class of
    // the remaining minimum. Invalid lanes are still explicitly rejected.
    // Dispatch once per triangle/block, not once per SIMD group.
    template<unsigned N,class Group,class Counts> __attribute__((target("avx2,popcnt"))) static void partial_counts(
        const Group* scratch,const std::uint8_t* good,std::uint8_t* coverage,
        std::size_t groups,const Coeff& cf,const std::array<unsigned,3>& ids,Counts& counts)noexcept{
        static_assert(N==1||N==2,"partial edge count");
        const auto zero=_mm256_setzero_si256();
        const auto ones=_mm256_set1_epi32(-1);
        const auto x0=cf.xy[ids[0]],c0=cf.c[ids[0]];
        auto x1=zero,c1=zero;
        if constexpr(N==2){x1=cf.xy[ids[1]];c1=cf.c[ids[1]];}
        auto cov=zero,interior=zero;
        for(std::size_t g=0;g<groups;++g){
            if(!good[g])continue;
            const auto xy=scratch[g].xy,exterior=scratch[g].exterior;
            auto least=_mm256_add_epi32(_mm256_madd_epi16(xy,x0),c0);
            if constexpr(N==2)least=_mm256_min_epi32(least,_mm256_add_epi32(_mm256_madd_epi16(xy,x1),c1));
            const auto rejected=_mm256_or_si256(exterior,_mm256_cmpgt_epi32(zero,least));
            const auto accepted=_mm256_xor_si256(rejected,ones);
            const auto inside=_mm256_andnot_si256(exterior,_mm256_cmpgt_epi32(least,zero));
            cov=_mm256_sub_epi32(cov,accepted);
            interior=_mm256_sub_epi32(interior,inside);
            coverage[g]|=static_cast<std::uint8_t>(_mm256_movemask_ps(_mm256_castsi256_ps(accepted)));
        }
        // 32 groups x eight lanes: counts never exceed 256.
        auto cv=_mm_add_epi32(_mm256_castsi256_si128(cov),_mm256_extracti128_si256(cov,1));
        auto iv=_mm_add_epi32(_mm256_castsi256_si128(interior),_mm256_extracti128_si256(interior,1));
        auto sums=_mm_hadd_epi32(cv,iv);
        sums=_mm_hadd_epi32(sums,sums);
        const unsigned covered=unsigned(_mm_cvtsi128_si32(sums));
        const unsigned inside=unsigned(_mm_extract_epi32(sums,1));
        counts[1]+=covered-inside;counts[2]+=inside;
    }
    template<bool Accumulate,bool Compact=false,bool Saturated=false,bool Shared=false,bool Partial=false> __attribute__((target("avx2,popcnt"))) void vector_run(const Queries& q,Summary& out,std::size_t& i)const{
        static_assert(!Saturated || (Accumulate && Compact),"saturation requires compact vector counts");
        static_assert(!Shared || (Accumulate && Compact && !Saturated),"shared requires matched compact path");
        static_assert(!Partial || (Accumulate && Compact && !Saturated && !Shared),"partial requires matched compact path");
        // Temporary allocation only when the caller did not request caching.
        // Cached coefficients are immutable after construction.
        std::vector<Coeff> temporary;
        if(cached_.empty())temporary=make_coefficients();
        const auto& coefficients=cached_.empty()?temporary:cached_;
        const auto lo=_mm256_setr_epi64x(lo_[0],lo_[1],lo_[0],lo_[1]);
        const auto hi=_mm256_setr_epi64x(hi_[0],hi_[1],hi_[0],hi_[1]);
        const auto zero=_mm256_setzero_si256();
        // Bound scratch independently of query and triangle counts.
        // Each group is packed exactly once; output stores are row-contiguous
        // within a block, rather than interleaving every triangle per group.
        struct alignas(32) Group{__m256i xy,exterior;};
        constexpr std::size_t groups_per_block=32;
        std::array<Group,groups_per_block> scratch;
        for(;q.size()-i>=8;){
            const std::size_t groups=std::min(groups_per_block,(q.size()-i)/8);
            bool any=false;
            using Mask=std::conditional_t<Compact,std::uint8_t,unsigned>;
            std::array<Mask,groups_per_block> coverage{},good{};
            bool saturated=false; // local to this block; never shared across calls
            struct EmptyCache{};
            std::conditional_t<Shared,SharedValues,EmptyCache> edge_cache;
            auto mn=_mm256_set1_epi16(32767),mx=_mm256_set1_epi16(-32768);
            for(std::size_t g=0;g<groups;++g){
                const auto* p=q.data()+i+g*8;
                auto a=Tile::pack2(p,lo,hi),b=Tile::pack2(p+2,lo,hi);
                auto c=Tile::pack2(p+4,lo,hi),d=Tile::pack2(p+6,lo,hi);
                auto xy=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a,b)),_mm_unpacklo_epi64(c,d),1);
                auto exterior=_mm256_srai_epi32(_mm256_slli_epi32(xy,16),31);
                scratch[g]={xy,exterior};
                // Include sentinel (-1,0) in conservative bounds. This
                // can only reduce pruning, never exclude an accepted point.
                mn=_mm256_min_epi16(mn,xy);mx=_mm256_max_epi16(mx,xy);
                const unsigned valid_mask=255u^unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(exterior)));
                if constexpr(Compact)good[g]=static_cast<Mask>(valid_mask);
                any|=valid_mask!=0;
            }
            if(!any){i+=groups*8;continue;}
            std::size_t valid=0;
            if constexpr(Compact)valid=packed_popcount(good);
            else for(std::size_t g=0;g<groups;++g){good[g]=255u^unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(scratch[g].exterior)));valid+=__builtin_popcount(good[g]);}
            std::array<std::int16_t,16> mins,maxs;
            std::memcpy(mins.data(),&mn,32);std::memcpy(maxs.data(),&mx,32);
            I xmin=mins[0],ymin=mins[1],xmax=maxs[0],ymax=maxs[1];
            for(unsigned j=2;j<16;j+=2){
                xmin=std::min(xmin,I(mins[j]));ymin=std::min(ymin,I(mins[j+1]));
                xmax=std::max(xmax,I(maxs[j]));ymax=std::max(ymax,I(maxs[j+1]));
            }
            for(std::size_t k=0;k<triangles_.size();++k){
                if(triangles_[k].degenerate_)continue;
                // Exact affine extrema over the enclosing rectangle.
                // For each edge, choose the minimizing/maximizing corner
                // independently by coefficient sign. Use signed64 here.
                // Outside dominates boundary; inside must be strict.
                bool outside=false,inside=true;
                std::array<unsigned,3> uncertain{};
                unsigned unresolved=0;
                for(unsigned edge=0;edge<3;++edge){
                    const auto e=triangles_[k].edges_[edge];
                    const I low=I(e.x)*(e.x<0?xmax:xmin)+I(e.y)*(e.y<0?ymax:ymin)+e.c;
                    const I high=I(e.x)*(e.x<0?xmin:xmax)+I(e.y)*(e.y<0?ymin:ymax)+e.c;
                    if(high<0){outside=true;break;}
                    inside&=low>0;
                    if constexpr(Partial){if(low<=0)uncertain[unresolved++]=edge;}
                }
                if(outside)continue;
                const auto& cf=coefficients[k];
                auto& counts=out.rows[k];
                if(inside){
                    counts[2]+=valid;
                    if constexpr(Saturated) saturated=true;
                    else for(std::size_t g=0;g<groups;++g)coverage[g]|=good[g];
                    continue;
                }
                if constexpr(Partial){
                    if(unresolved==1){partial_counts<1>(scratch.data(),good.data(),coverage.data(),groups,cf,uncertain,counts);continue;}
                    if(unresolved==2){partial_counts<2>(scratch.data(),good.data(),coverage.data(),groups,cf,uncertain,counts);continue;}
                }
                auto cov_count=zero,inside_count=zero;
                for(std::size_t g=0;g<groups;++g){
                    const auto xy=scratch[g].xy;
                    const auto exterior=scratch[g].exterior;
                    if constexpr(Compact){if(!good[g])continue;}
                    else if(_mm256_movemask_ps(_mm256_castsi256_ps(exterior))==255)continue;
                    // For inward exact edge values e0,e1,e2:
                    // min<0 => outside; min==0 => boundary; min>0 => inside.
                    // Exterior sentinel overrides every edge value.
                    // All signed32 sums are within the established 2^30 bound.
                    __m256i e0,e1,e2;
                    if constexpr(Shared){
                        const auto& refs=shared_refs_[k];
                        e0=shared_edge(xy,cf,0,refs[0],edge_cache,unsigned(g));
                        e1=shared_edge(xy,cf,1,refs[1],edge_cache,unsigned(g));
                        e2=shared_edge(xy,cf,2,refs[2],edge_cache,unsigned(g));
                    }else{
                        e0=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[0]),cf.c[0]);
                        e1=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[1]),cf.c[1]);
                        e2=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[2]),cf.c[2]);
                    }
                    const auto least=_mm256_min_epi32(_mm256_min_epi32(e0,e1),e2);
                    const auto reject=_mm256_or_si256(exterior,_mm256_cmpgt_epi32(zero,least));
                    if constexpr(Accumulate){
                        const auto accepted=_mm256_xor_si256(reject,_mm256_set1_epi32(-1));
                        const auto inside=_mm256_andnot_si256(exterior,_mm256_cmpgt_epi32(least,zero));
                        cov_count=_mm256_sub_epi32(cov_count,accepted);
                        inside_count=_mm256_sub_epi32(inside_count,inside);
                        if constexpr(Saturated){
                            if(!saturated)coverage[g]|=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(accepted)));
                        }else coverage[g]|=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(accepted)));
                    }else{
                        const auto boundary=_mm256_cmpeq_epi32(zero,least);
                        const unsigned bad=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(reject)));
                        const unsigned edge=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(boundary)));
                        const unsigned low=edge&(255u^bad);
                        const unsigned high=255u^(bad|edge);
                        counts[1]+=__builtin_popcount(low);counts[2]+=__builtin_popcount(high);
                        coverage[g]|=low|high;
                    }
                }
                if constexpr(Accumulate){
                    // Each lane <=32; horizontal sum <=256. Two independent
                    // counters preserve boundary = accepted - strictly inside.
                    auto cv=_mm_add_epi32(_mm256_castsi256_si128(cov_count),_mm256_extracti128_si256(cov_count,1));
                    auto iv=_mm_add_epi32(_mm256_castsi256_si128(inside_count),_mm256_extracti128_si256(inside_count,1));
                    auto sums=_mm_hadd_epi32(cv,iv);
                    sums=_mm_hadd_epi32(sums,sums);
                    const unsigned covered=unsigned(_mm_cvtsi128_si32(sums));
                    const unsigned interior=unsigned(_mm_extract_epi32(sums,1));
                    counts[1]+=covered-interior;counts[2]+=interior;
                }
            }
            if constexpr(Saturated)out.covered+=saturated?valid:packed_popcount(coverage);
            else if constexpr(Compact)out.covered+=packed_popcount(coverage);
            else for(std::size_t g=0;g<groups;++g)out.covered+=__builtin_popcount(coverage[g]);
            i+=groups*8;
        }
    }
#endif
    Summary run(const Queries& q,Mode mode)const{
        if(mode!=Mode::scalar&&mode!=Mode::adaptive&&mode!=Mode::avx2)throw std::invalid_argument("mode");
        const bool vec=mode!=Mode::scalar&&native_available();
        if(mode==Mode::avx2&&!vec)throw std::invalid_argument("AVX2/POPCNT unavailable");
        Summary out;out.rows.resize(triangles_.size());
        std::size_t active=0,last=0;
        for(std::size_t k=0;k<triangles_.size();++k){if(triangles_[k].degenerate_)out.rows[k][3]=q.size();else{++active;last=k;}}
        if(!active||q.empty())return out;
        std::size_t i=0;
#if MANTI153_AVX2
        if(vec&&q.size()>=8){
            if(single_==SinglePolicy::accumulate&&active==1)accumulated_single(q,out,i,last);
            else if(single_==SinglePolicy::early&&active==1)early_single(q,out,i,last);
            else if(single_==SinglePolicy::direct&&active==1)direct_single(q,out,i,last);
            else if(multi_==MultiPolicy::partial&&active>1)vector_run<true,true,false,false,true>(q,out,i);
            else if(multi_==MultiPolicy::shared&&active>1){
                if(shared_count_)vector_run<true,true,false,true>(q,out,i);
                else vector_run<true,true>(q,out,i);
            }
            else if(multi_==MultiPolicy::saturated&&active>1)vector_run<true,true,true>(q,out,i);
            else if(multi_==MultiPolicy::compact&&active>1)vector_run<true,true>(q,out,i);
            else if(multi_==MultiPolicy::accumulate&&active>1)vector_run<true>(q,out,i);
            else vector_run<false>(q,out,i);
        }
#endif
        for(;i<q.size();++i){
            auto p=triangles_.front().raw_pair(q[i]);
            if(p[0]<0)continue;
            bool covered=false;
            for(std::size_t k=0;k<triangles_.size();++k)if(!triangles_[k].degenerate_){
                const auto c=static_cast<unsigned>(triangles_[k].scalar(p));
                if(c)++out.rows[k][c];covered|=c==1||c==2;
            }
            out.covered+=covered;
        }
        for(auto& c:out.rows)c[0]=q.size()-c[1]-c[2]-c[3];
        return out;
    }
public:
    Batch(Point lo,Point hi,const std::vector<Triangle>& ts,CachePolicy policy=CachePolicy::off,SinglePolicy single=SinglePolicy::off,MultiPolicy multi=MultiPolicy::off):lo_(lo),hi_(hi),single_(single),multi_(multi){
        if(multi!=MultiPolicy::off&&multi!=MultiPolicy::accumulate&&multi!=MultiPolicy::compact&&multi!=MultiPolicy::saturated&&multi!=MultiPolicy::shared&&multi!=MultiPolicy::partial)throw std::invalid_argument("multi policy");
        if(single!=SinglePolicy::off&&single!=SinglePolicy::direct&&single!=SinglePolicy::early&&single!=SinglePolicy::accumulate)throw std::invalid_argument("single policy");
        if(policy!=CachePolicy::off&&policy!=CachePolicy::prepared)throw std::invalid_argument("cache policy");
        Tile domain(lo,hi,Queries{},PackMode::scalar);
        triangles_.reserve(ts.size());for(auto& t:ts)triangles_.emplace_back(domain,t);
#if MANTI153_AVX2
        if(multi==MultiPolicy::shared&&native_available())make_shared_plan();
        if(policy==CachePolicy::prepared&&native_available()&&std::any_of(triangles_.begin(),triangles_.end(),[](const Prepared& t){return !t.degenerate_;}))cached_=make_coefficients();
#endif
    }
    unsigned shared_edges()const noexcept{
#if MANTI153_AVX2
        return shared_count_;
#else
        return 0;
#endif
    }
    std::size_t cached_triangles()const noexcept{
#if MANTI153_AVX2
        return cached_.size();
#else
        return 0;
#endif
    }
    Summary summarize(const Queries& q,Mode mode=Mode::adaptive)const{return run(q,mode);}
};

}
#undef MANTI153_AVX2
