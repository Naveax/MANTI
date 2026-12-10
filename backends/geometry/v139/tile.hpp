#pragma once
#include "../v124/triangle.hpp"
#include <cstring>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#define MANTI139_AVX2 1
#else
#define MANTI139_AVX2 0
#endif
namespace manti::geometry139 {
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
#if MANTI139_AVX2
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
#if MANTI139_AVX2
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
#if MANTI139_AVX2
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
#if MANTI139_AVX2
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
class PlaneRow{
    std::size_t n_;
    std::vector<std::uint16_t> words_;
    friend class Batch;
    static unsigned mask(std::size_t count)noexcept{return (1u<<count)-1u;}
    void set(std::size_t i,unsigned code)noexcept{
        const unsigned bit=1u<<(i%8),both=bit|(bit<<8);
        auto& w=words_[i/8];
        w=static_cast<std::uint16_t>((w&~both)|((code&1)?bit:0)|((code&2)?bit<<8:0));
    }
public:
    explicit PlaneRow(std::size_t n,Location fill=Location::outside):n_(n),words_(n/8+(n%8!=0)){
        const unsigned c=static_cast<unsigned>(fill);
        if(c>3)throw std::invalid_argument("location code");
        const auto w=static_cast<std::uint16_t>(((c&1)?255:0)|((c&2)?65280:0));
        std::fill(words_.begin(),words_.end(),w);
        if(n%8){const unsigned a=mask(n%8);words_.back()=static_cast<std::uint16_t>(words_.back()&(a|(a<<8)));}
    }
    std::size_t size()const noexcept{return n_;}
    const std::vector<std::uint16_t>& words()const noexcept{return words_;}
    std::uint8_t at(std::size_t i)const{
        if(i>=n_)throw std::out_of_range("plane index");
        const unsigned w=words_[i/8],b=unsigned(i%8);
        return static_cast<std::uint8_t>(((w>>b)&1u)|(((w>>(b+8))&1u)<<1));
    }
    Bytes bytes()const{
        Bytes out(n_);
        for(std::size_t g=0;g<words_.size();++g){
            const unsigned w=words_[g];
            const auto count=std::min<std::size_t>(8,n_-g*8);
            for(unsigned j=0;j<count;++j)out[g*8+j]=static_cast<std::uint8_t>(((w>>j)&1u)|(((w>>(j+8))&1u)<<1));
        }return out;
    }
    static PlaneRow encode(const Bytes& src){
        PlaneRow r(src.size());
        for(std::size_t i=0;i<src.size();++i){if(src[i]>3)throw std::invalid_argument("location code");r.set(i,src[i]);}
        return r;
    }
    bool operator==(const PlaneRow& other)const noexcept{return n_==other.n_&&words_==other.words_;}
};
using Planes=std::vector<PlaneRow>;
inline Planes encode_rows(const std::vector<Bytes>& src){
    Planes out;out.reserve(src.size());for(auto& row:src)out.push_back(PlaneRow::encode(row));return out;
}
inline std::vector<Bytes> decode_rows(const Planes& src){
    std::vector<Bytes> out;out.reserve(src.size());for(auto& row:src)out.push_back(row.bytes());return out;
}
class Batch{
    Point lo_,hi_;std::vector<Prepared> triangles_;
#if MANTI139_AVX2
    struct alignas(32) Coeff{__m256i xy[3],c[3];};
    __attribute__((target("avx2"))) void vector_run(const Queries& q,Planes& out,std::size_t& i)const{
        std::vector<Coeff> coefficients(triangles_.size());
        for(std::size_t k=0;k<triangles_.size();++k){
            if(triangles_[k].degenerate_)continue;
            for(unsigned j=0;j<3;++j){
                auto e=triangles_[k].edges_[j];auto x=e.x,y=e.y;
                coefficients[k].xy[j]=_mm256_setr_epi16(x,y,x,y,x,y,x,y,x,y,x,y,x,y,x,y);
                coefficients[k].c[j]=_mm256_set1_epi32(e.c);
            }
        }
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
                any|=_mm256_movemask_ps(_mm256_castsi256_ps(exterior))!=255;
            }
            if(!any){i+=groups*8;continue;}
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
                for(auto e:triangles_[k].edges_){
                    const I low=I(e.x)*(e.x<0?xmax:xmin)+I(e.y)*(e.y<0?ymax:ymin)+e.c;
                    const I high=I(e.x)*(e.x<0?xmin:xmax)+I(e.y)*(e.y<0?ymin:ymax)+e.c;
                    if(high<0){outside=true;break;}
                    inside&=low>0;
                }
                if(outside)continue;
                const auto& cf=coefficients[k];
                auto* dst=out[k].words_.data()+i/8;
                if(inside){
                    for(std::size_t g=0;g<groups;++g){
                        const unsigned good=255u^unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(scratch[g].exterior)));
                        dst[g]=static_cast<std::uint16_t>(good<<8);
                    }
                    continue;
                }
                for(std::size_t g=0;g<groups;++g){
                    const auto xy=scratch[g].xy;
                    const auto exterior=scratch[g].exterior;
                    if(_mm256_movemask_ps(_mm256_castsi256_ps(exterior))==255)continue;
                    // For inward exact edge values e0,e1,e2:
                    // min<0 => outside; min==0 => boundary; min>0 => inside.
                    // Exterior sentinel overrides every edge value.
                    // All signed32 sums are within the established 2^30 bound.
                    const auto e0=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[0]),cf.c[0]);
                    const auto e1=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[1]),cf.c[1]);
                    const auto e2=_mm256_add_epi32(_mm256_madd_epi16(xy,cf.xy[2]),cf.c[2]);
                    const auto least=_mm256_min_epi32(_mm256_min_epi32(e0,e1),e2);
                    const auto reject=_mm256_or_si256(exterior,_mm256_cmpgt_epi32(zero,least));
                    const auto boundary=_mm256_cmpeq_epi32(zero,least);
                    const unsigned bad=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(reject)));
                    const unsigned edge=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(boundary)));
                    const unsigned low=edge&(255u^bad);
                    const unsigned high=255u^(bad|edge);
                    dst[g]=static_cast<std::uint16_t>(low|(high<<8));
                }
            }
            i+=groups*8;
        }
    }
#endif
    Planes run(const Queries& q,Mode mode)const{
        if(mode!=Mode::scalar&&mode!=Mode::adaptive&&mode!=Mode::avx2)throw std::invalid_argument("mode");
        const bool vec=mode!=Mode::scalar&&geometry124::available();
        if(mode==Mode::avx2&&!vec)throw std::invalid_argument("AVX2 unavailable");
        Planes out;out.reserve(triangles_.size());
        bool active=false;
        for(auto& t:triangles_){out.emplace_back(q.size(),t.degenerate_?Location::degenerate:Location::outside);active|=!t.degenerate_;}
        if(!active||q.empty())return out;
        std::size_t i=0;
#if MANTI139_AVX2
        if(vec)vector_run(q,out,i);
#endif
        for(;i<q.size();++i){
            auto p=triangles_.front().raw_pair(q[i]);
            if(p[0]<0)continue;
            for(std::size_t k=0;k<triangles_.size();++k)if(!triangles_[k].degenerate_)out[k].set(i,static_cast<unsigned>(triangles_[k].scalar(p)));
        }
        return out;
    }
public:
    Batch(Point lo,Point hi,const std::vector<Triangle>& ts):lo_(lo),hi_(hi){
        Tile domain(lo,hi,Queries{},PackMode::scalar);
        triangles_.reserve(ts.size());for(auto& t:ts)triangles_.emplace_back(domain,t);
    }
    Planes locate_planes(const Queries& q,Mode mode=Mode::adaptive)const{return run(q,mode);}
    std::vector<Bytes> locate_bytes(const Queries& q,Mode mode=Mode::adaptive)const{return decode_rows(run(q,mode));}
};

}
#undef MANTI139_AVX2
