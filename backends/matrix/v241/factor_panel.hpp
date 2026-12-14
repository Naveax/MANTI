#pragma once
#include "../v239/matrix.hpp"
#include <cstring>
#include <numeric>
namespace manti::matrix241factor {
using matrix235::I;using matrix235::Values;using matrix235::Shape;
using matrix235::Workspace;using matrix235::Stats;using matrix235::Route;
using matrix235::Isa;using matrix235::available;
class RatioPanel {
    Shape s_;
    struct Entry{std::uint16_t index;std::int16_t weight;};
    static_assert(sizeof(Entry)==4,"compact weighted entry");
    std::vector<Entry> entries_;
    std::vector<std::uint16_t> offsets_;
    std::vector<std::int32_t> b_;
    std::size_t groups_,pairs_,active_;
    static constexpr std::uint16_t skip=65535;
    struct Ref{std::uint16_t row,anchor_col;I anchor,gcd;};
    RatioPanel(Shape s,const std::vector<std::int16_t>& bases,const std::vector<std::uint16_t>& map,
               const std::vector<I>& weights,const std::vector<Ref>& refs,std::size_t active):
        s_(s),entries_(active),offsets_(refs.size()+1,0),b_(((refs.size()+1)/2)*s.n),groups_(refs.size()),pairs_((groups_+1)/2),active_(active){
        for(auto g:map)if(g!=skip)++offsets_[g+1];
        for(std::size_t g=0;g<groups_;++g)offsets_[g+1]+=offsets_[g];
        std::uint16_t cursor[16]{};
        for(std::size_t g=0;g<groups_;++g)cursor[g]=offsets_[g];
        for(std::size_t k=0;k<map.size();++k)if(map[k]!=skip){
            const auto g=map[k];
            entries_[cursor[g]++]={static_cast<std::uint16_t>(k),static_cast<std::int16_t>(weights[k])};
        }
        const auto base=[&](std::size_t g,std::size_t col)->I{return bases[g*s.n+col];};
        for(std::size_t j=0;j<s.n;j+=16)for(std::size_t p=0;p<pairs_;++p)
            for(unsigned l=0;l<16;++l){
                const I lo=base(2*p,j+l),hi=2*p+1<groups_?base(2*p+1,j+l):0;
                b_[j*pairs_+p*16+l]=matrix215::word(lo,hi);
            }
    }
    // All original coordinates are validated before reduction; at most
    // 512 terms * 3 * 2^20 = 3*2^29. Four independent i64 chains.
    I reduce(const I* row,std::size_t g)const noexcept{
        const auto* e=entries_.data()+offsets_[g];
        const std::size_t n=offsets_[g+1]-offsets_[g];
        I a=0,b=0,c=0,d=0;std::size_t k=0;
        for(;k+4<=n;k+=4){
            a+=row[e[k].index]*e[k].weight;
            b+=row[e[k+1].index]*e[k+1].weight;
            c+=row[e[k+2].index]*e[k+2].weight;
            d+=row[e[k+3].index]*e[k+3].weight;
        }
        for(;k<n;++k)a+=row[e[k].index]*e[k].weight;
        return (a+b)+(c+d);
    }
    // Bounded rejection-only gate: first-column ratios 1:2, 1:3 or 2:3.
    // No unvalidated value is multiplied or negated.
    static bool candidate(Shape s,const Values& b)noexcept{
        const auto bounded=[](I v){return v>=-127&&v<=127;};
        const auto lim=std::min(s.k,std::size_t(32));
        for(std::size_t k=0;k<lim;++k){
            const I* row=b.data()+k*s.n;I x=row[0];
            if(!x||!bounded(x))continue;
            for(std::size_t q=0;q<k;++q){
                const I* ref=b.data()+q*s.n;I y=ref[0];
                if(!y||!bounded(y)||x==y||x==-y)continue;
                I ax=x<0?-x:x,ay=y<0?-y:y;
                if(!(ax==2*ay||ay==2*ax||ax==3*ay||ay==3*ax||2*ax==3*ay||2*ay==3*ax))continue;
                bool equal=true;
                for(std::size_t j:{std::size_t(1),s.n/2,s.n-1})
                    if(!bounded(row[j])||!bounded(ref[j])||row[j]*y!=ref[j]*x){equal=false;break;}
                if(!equal)continue;
                for(std::size_t j=0;j<s.n;++j)
                    if(!bounded(row[j])||!bounded(ref[j])||row[j]*y!=ref[j]*x){equal=false;break;}
                if(equal)return true;
            }
        }
        return false;
    }
    static std::pair<I,I> digit(I x)noexcept{
        I lo=I(std::uint64_t(x)&65535);if(lo>=32768)lo-=65536;
        return {lo,(x-lo)/65536};
    }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2"),noinline)) static unsigned prefix_row(const I* p,std::size_t n){
        const auto bias=_mm256_set1_epi64x(std::numeric_limits<I>::min()+127),limit=_mm256_set1_epi64x(std::numeric_limits<I>::min()+254);
        __m256i bad[4],bits[4];for(unsigned j=0;j<4;++j)bad[j]=bits[j]=_mm256_setzero_si256();std::size_t i=0;
        for(;i+16<=n;i+=16)for(unsigned j=0;j<4;++j){auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i+j*4));bits[j]=_mm256_or_si256(bits[j],x);bad[j]=_mm256_or_si256(bad[j],_mm256_cmpgt_epi64(_mm256_add_epi64(x,bias),limit));}
        for(unsigned j=1;j<4;++j){bits[0]=_mm256_or_si256(bits[0],bits[j]);bad[0]=_mm256_or_si256(bad[0],bad[j]);}
        for(;i+4<=n;i+=4){auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i));bits[0]=_mm256_or_si256(bits[0],x);bad[0]=_mm256_or_si256(bad[0],_mm256_cmpgt_epi64(_mm256_add_epi64(x,bias),limit));}
        if(!_mm256_testz_si256(bad[0],bad[0]))return 2;
        bool nonzero=!_mm256_testz_si256(bits[0],bits[0]);
        for(;i<n;++i){if(p[i]<-127||p[i]>127)return 2;nonzero|=p[i]!=0;}return nonzero?1:0;
    }


    __attribute__((target("avx2"))) static bool cross_equal(const I* a,const I* b,std::size_t n,I y,I x){
        const auto vy=_mm256_set1_epi64x(y),vx=_mm256_set1_epi64x(x);
        std::size_t j=0;
        for(;j+16<=n;j+=16){
            __m256i diff=_mm256_setzero_si256();
            for(unsigned l=0;l<16;l+=4){
                auto av=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+j+l));
                auto bv=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+j+l));
                diff=_mm256_or_si256(diff,_mm256_xor_si256(_mm256_mul_epi32(av,vy),_mm256_mul_epi32(bv,vx)));
            }
            if(!_mm256_testz_si256(diff,diff))return false;
        }
        for(;j<n;++j)if(a[j]*y!=b[j]*x)return false;
        return true;
    }
    // Reconstruct in signed64 lanes. Shifts here are hardware bit shifts
    // with defined modular semantics, not signed C++ shifts.
#define MANTI241FACTOR_STEPBW(a,x,y) _mm512_add_epi32(a,_mm512_madd_epi16(x,y))
#define MANTI241FACTOR_STEPVNNI(a,x,y) _mm512_dpwssd_epi32(a,x,y)
#define MANTI241FACTOR_DUAL512(NAME,TARGET,STEP) \
    template<unsigned R> __attribute__((target(TARGET))) void NAME(Workspace& w,std::size_t i)const{ \
        const auto* l=w.packed_a.data();const auto* h=l+s_.m*pairs_; \
        for(std::size_t j=0;j<s_.n;j+=16){ \
            __m512i a[R],b[R];for(unsigned r=0;r<R;++r)a[r]=b[r]=_mm512_setzero_si512(); \
            const auto* rhs=b_.data()+j*pairs_; \
            for(std::size_t p=0;p<pairs_;++p){auto y=_mm512_loadu_si512(rhs+p*16); \
                for(unsigned r=0;r<R;++r){a[r]=STEP(a[r],_mm512_set1_epi32(l[(i+r)*pairs_+p]),y); \
                    b[r]=STEP(b[r],_mm512_set1_epi32(h[(i+r)*pairs_+p]),y);}} \
            for(unsigned r=0;r<R;++r){auto* dst=w.panel_output.data()+(i+r)*s_.n+j; \
                auto a0=_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a[r])),a1=_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a[r],1)); \
                auto b0=_mm512_cvtepi32_epi64(_mm512_castsi512_si256(b[r])),b1=_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(b[r],1)); \
                _mm512_storeu_si512(dst,_mm512_add_epi64(a0,_mm512_slli_epi64(b0,16))); \
                _mm512_storeu_si512(dst+8,_mm512_add_epi64(a1,_mm512_slli_epi64(b1,16)));} \
        } \
    }
    MANTI241FACTOR_DUAL512(dualbw,"avx512f,avx512bw",MANTI241FACTOR_STEPBW)
    MANTI241FACTOR_DUAL512(dualvnni,"avx512f,avx512bw,avx512vnni",MANTI241FACTOR_STEPVNNI)
#undef MANTI241FACTOR_DUAL512
#undef MANTI241FACTOR_STEPBW
#undef MANTI241FACTOR_STEPVNNI
    template<unsigned R> __attribute__((target("avx2"))) void dual256(Workspace& w,std::size_t i)const{
        const auto* l=w.packed_a.data();const auto* h=l+s_.m*pairs_;
        for(std::size_t j=0;j<s_.n;j+=16){
            __m256i a[R][2],b[R][2];
            for(unsigned r=0;r<R;++r)for(unsigned k=0;k<2;++k)a[r][k]=b[r][k]=_mm256_setzero_si256();
            for(std::size_t p=0;p<pairs_;++p)for(unsigned k=0;k<2;++k){
                auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_.data()+j*pairs_+p*16+k*8));
                for(unsigned r=0;r<R;++r){
                    a[r][k]=_mm256_add_epi32(a[r][k],_mm256_madd_epi16(_mm256_set1_epi32(l[(i+r)*pairs_+p]),y));
                    b[r][k]=_mm256_add_epi32(b[r][k],_mm256_madd_epi16(_mm256_set1_epi32(h[(i+r)*pairs_+p]),y));
                }
            }
            for(unsigned r=0;r<R;++r)for(unsigned k=0;k<2;++k){
                auto* dst=w.panel_output.data()+(i+r)*s_.n+j+k*8;
                auto a0=_mm256_cvtepi32_epi64(_mm256_castsi256_si128(a[r][k])),a1=_mm256_cvtepi32_epi64(_mm256_extracti128_si256(a[r][k],1));
                auto b0=_mm256_cvtepi32_epi64(_mm256_castsi256_si128(b[r][k])),b1=_mm256_cvtepi32_epi64(_mm256_extracti128_si256(b[r][k],1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),_mm256_add_epi64(a0,_mm256_slli_epi64(b0,16)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+4),_mm256_add_epi64(a1,_mm256_slli_epi64(b1,16)));
            }
        }
    }
#endif
public:
    static std::optional<RatioPanel> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v241 B shape");
        if(s.m<128||s.k<128||s.n<128||s.n%16||!available(Isa::avx2))return std::nullopt;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(!candidate(s,b))return std::nullopt;
        const std::size_t cap=std::min(std::size_t(16),s.k/16);
        std::vector<Ref> refs;refs.reserve(cap);
        std::vector<std::uint16_t> map(s.k,skip);
        std::vector<I> anchors(s.k,0);
        std::size_t active=0;
        // At most 512 source rows. The cache is preparation-local; no
        // caller pointer survives construction. A first-column bucket is
        // only a lookup hint. A complete byte comparison is mandatory.
        std::int16_t heads[255],links[512];
        std::fill_n(heads,255,std::int16_t(-1));
        std::fill_n(links,512,std::int16_t(-1));
        for(std::size_t k=0;k<s.k;++k){
            const I* row=b.data()+k*s.n;
            const I leading=row[0];
            if(leading<-127||leading>127)return std::nullopt;
            const unsigned key=unsigned(leading+127);
            if(leading!=0){
                bool found=false;
                for(int q=heads[key];q>=0;q=links[q]){
                    const I* other=b.data()+std::size_t(q)*s.n;
                    // Three cheap rejection-only comparisons.
                    if(row[1]!=other[1]||row[s.n/2]!=other[s.n/2]||row[s.n-1]!=other[s.n-1])continue;
                    if(std::memcmp(row,other,s.n*sizeof(I)))continue;
                    map[k]=map[q];anchors[k]=anchors[q];++active;found=true;break;
                }
                if(found)continue;
            }
            auto p=prefix_row(row,s.n);
            if(p==2)return std::nullopt;
            if(p==0)continue;
            ++active;
            std::size_t first=0;while(!row[first])++first;
            std::size_t g=0;
            for(;g<refs.size();++g){
                const auto& r=refs[g];if(first!=r.anchor_col)continue;
                const I* ref=b.data()+std::size_t(r.row)*s.n;
                I x=row[first],y=r.anchor;
                if(row[1]*y!=ref[1]*x||row[s.n/2]*y!=ref[s.n/2]*x||row[s.n-1]*y!=ref[s.n-1]*x)continue;
                if(cross_equal(row,ref,s.n,y,x))break;
            }
            I x=row[first],abs=x<0?-x:x;
            if(g==refs.size()){
                if(g==cap)return std::nullopt;
                refs.push_back({static_cast<std::uint16_t>(k),static_cast<std::uint16_t>(first),x,abs});
            }else refs[g].gcd=std::gcd(refs[g].gcd,abs);
            map[k]=static_cast<std::uint16_t>(g);anchors[k]=x;
            if(leading!=0){
                links[k]=heads[key];heads[key]=static_cast<std::int16_t>(k);
            }
        }
        if(refs.empty()||active<s.k/4||refs.size()*8>active)return std::nullopt;
        bool nonunit=false;
        unsigned mask[16]{};
        for(std::size_t k=0;k<s.k;++k)if(map[k]!=skip){
            const auto g=map[k];const I d=refs[g].gcd;
            if(anchors[k]%d)return std::nullopt;
            const I w=anchors[k]/d;
            if(!w||w<-3||w>3)return std::nullopt;
            anchors[k]=w;mask[g]|=1u<<unsigned(w+3);
            nonunit|=w!=1&&w!=-1;
        }
        // Each group must contain at least two distinct absolute scales;
        // pure sign grouping remains V238's job. Reject mixed workloads
        // rather than silently increasing general dispatcher overhead.
        for(std::size_t g=0;g<refs.size();++g){
            unsigned abs_count=0;
            for(unsigned v=1;v<=3;++v)abs_count+=bool(mask[g]&((1u<<(3-v))|(1u<<(3+v))));
            if(abs_count<2)return std::nullopt;
        }
        if(!nonunit)return std::nullopt;
        // With coefficient proof complete, divide each reference by
        // its own signed weight exactly once, with specialized 1/2/3
        // denominators. No intermediate exceeds signed [-127,127].
        std::vector<std::int16_t> bases(refs.size()*s.n);
        for(std::size_t g=0;g<refs.size();++g){
            const auto& r=refs[g];const I* ref=b.data()+std::size_t(r.row)*s.n;
            const I w=r.anchor/r.gcd;
            auto* dst=bases.data()+g*s.n;
            const auto fill=[&](auto divisor){
                constexpr I div=decltype(divisor)::value;
                const bool neg=w<0;
                for(std::size_t j=0;j<s.n;++j){
                    I x=ref[j];I v=x/div;
                    if(v*div!=x)return false;
                    dst[j]=static_cast<std::int16_t>(neg?-v:v);
                }
                return true;
            };
            switch(w<0?-w:w){
            case 1:if(!fill(std::integral_constant<I,1>{}))return std::nullopt;break;
            case 2:if(!fill(std::integral_constant<I,2>{}))return std::nullopt;break;
            case 3:if(!fill(std::integral_constant<I,3>{}))return std::nullopt;break;
            default:return std::nullopt;
            }
        }
        return RatioPanel(s,bases,map,anchors,refs,active);

#else
        return std::nullopt;
#endif
    }
    std::size_t unique_rows()const noexcept{return groups_;}
    std::size_t active_rows()const noexcept{return active_;}
    std::size_t retained_bytes()const noexcept{return b_.capacity()*sizeof(std::int32_t)+entries_.capacity()*sizeof(Entry)+offsets_.capacity()*sizeof(std::uint16_t);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v241 alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v241 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&request!=Isa::avx512bw&&request!=Isa::avx512vnni)||!available(request)))
            throw std::invalid_argument("v241 unavailable ISA");
        // Complete original signed20 proof, including eliminated coordinates,
        // BEFORE any workspace mutation. Group sums are not original inputs.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){if(!matrix218::biased_bound<1048576,2097152>(a.data(),a.size()))throw std::range_error("v241 signed20 A range");}
        else
#endif
            matrix215::inspect_values(a.data(),a.size(),false);
        Stats next;next.route=Route::integer_panel;next.exact_panel=true;
        next.active_b_rows=active_;next.original_a_reads=a.size();next.products=std::uint64_t(s_.m)*groups_*s_.n;
        next.retained_right_payload_bytes=retained_bytes();next.validation_avx2=simd;
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        // Each group sum is bounded by 3*512*2^20=3*2^29.
        // SIMD preparation fuses each row's group reduction and digit pack,
        // without retaining the full compact A matrix.
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            const std::size_t plane=s_.m*pairs_;
            w.packed_a.resize(2*plane);bool wide=false;
            for(std::size_t i=0;i<s_.m;++i){
                I sums[16]{};
                const I* row=a.data()+i*s_.k;
                for(std::size_t g=0;g<groups_;++g)sums[g]=reduce(row,g);
                for(std::size_t p=0;p<pairs_;++p){
                    auto x=digit(sums[2*p]);
                    auto y=2*p+1<groups_?digit(sums[2*p+1]):std::pair<I,I>{0,0};
                    const auto at=i*pairs_+p;
                    w.packed_a[at]=matrix215::word(x.first,y.first);
                    w.packed_a[plane+at]=matrix215::word(x.second,y.second);
                    wide|=w.packed_a[plane+at]!=0;
                }
            }
            // Low digit [-32768,32767], high digit [-24576,24576].
            // <=16 unique rows: every i32 partial sum <=16*32768*127.
            // The exact reconstructed result is bounded by 512*2^20*127.
            const auto isa=request==Isa::automatic?matrix215::preferred():request;
            next.pair_budget_used=pairs_;next.panel_avx2=true;
#define MANTI241FACTOR_NARROW(TILE) do { \
    std::size_t i=0;for(;i+4<=s_.m;i+=4)matrix215::TILE<4>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i+2<=s_.m;i+=2)matrix215::TILE<2>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i<s_.m;++i)matrix215::TILE<1>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
}while(false)
#define MANTI241FACTOR_WIDE(TILE,R) do { \
    std::size_t i=0;for(;i+R<=s_.m;i+=R)TILE<R>(w,i); \
    for(;i<s_.m;++i)TILE<1>(w,i); \
}while(false)
            if(!wide){
                if(isa==Isa::avx512vnni){MANTI241FACTOR_NARROW(tilevnni);next.isa=133;}
                else if(isa==Isa::avx512bw){MANTI241FACTOR_NARROW(tile512);next.isa=132;}
                else{MANTI241FACTOR_NARROW(tile256);next.isa=131;}
            }else{
                next.products*=2;
                if(isa==Isa::avx512vnni){MANTI241FACTOR_WIDE(dualvnni,4);next.isa=136;}
                else if(isa==Isa::avx512bw){MANTI241FACTOR_WIDE(dualbw,4);next.isa=135;}
                else{MANTI241FACTOR_WIDE(dual256,2);next.isa=134;}
            }
#undef MANTI241FACTOR_NARROW
#undef MANTI241FACTOR_WIDE
            next.workspace_capacity_bytes=matrix215::PreparedRight::workspace_capacity_bytes(w);st=next;return;
        }
#endif
        w.compact_a.resize(s_.m*groups_);
        for(std::size_t i=0;i<s_.m;++i)for(std::size_t g=0;g<groups_;++g)
            w.compact_a[i*groups_+g]=reduce(a.data()+i*s_.k,g);
        for(std::size_t i=0;i<s_.m;++i)for(std::size_t j=0;j<s_.n;j+=16){
            I acc[16]{};const auto* rhs=b_.data()+j*pairs_;
            for(std::size_t p=0;p<pairs_;++p){
                const I x=w.compact_a[i*groups_+2*p],y=2*p+1<groups_?w.compact_a[i*groups_+2*p+1]:0;
                for(unsigned l=0;l<16;++l){const auto word=rhs[p*16+l];acc[l]+=x*matrix215::low(word)+y*matrix215::high(word);}
            }
            std::copy_n(acc,16,w.panel_output.data()+i*s_.n+j);
        }
        next.workspace_capacity_bytes=matrix215::PreparedRight::workspace_capacity_bytes(w);st=next;
    }
};
}
