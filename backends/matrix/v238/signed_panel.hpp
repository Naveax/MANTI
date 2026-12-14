#pragma once
#include "../v237/matrix.hpp"
namespace manti::matrix238signed {
using matrix235::I;using matrix235::Values;using matrix235::Shape;
using matrix235::Workspace;using matrix235::Stats;using matrix235::Route;
using matrix235::Isa;using matrix235::available;
class SignedPanel {
    Shape s_;
    std::vector<std::int32_t> indices_;
    std::vector<std::uint16_t> offsets_;
    std::vector<std::int32_t> b_;
    std::size_t groups_,pairs_,active_;
    static constexpr std::uint16_t skip=65535;
    SignedPanel(Shape s,const Values& b,std::vector<std::uint16_t> map,const std::vector<std::uint16_t>& reps,std::size_t active):
        s_(s),indices_(active),offsets_(2*reps.size()+1,0),b_(((reps.size()+1)/2)*s.n),groups_(reps.size()),pairs_((groups_+1)/2),active_(active){
        // All map entries are exact admission witnesses, each original
        // nonzero row occurs once; zero rows occur in no group.
        for(auto g:map)if(g!=skip)++offsets_[g+1];
        for(std::size_t g=0;g<2*groups_;++g)offsets_[g+1]+=offsets_[g];
        std::uint16_t cursor[32]{};
        for(std::size_t g=0;g<2*groups_;++g)cursor[g]=offsets_[g];
        for(std::size_t k=0;k<map.size();++k)if(map[k]!=skip)indices_[cursor[map[k]]++]=static_cast<std::int32_t>(k);
        for(std::size_t j=0;j<s.n;j+=16)for(std::size_t p=0;p<pairs_;++p)
            for(unsigned l=0;l<16;++l){
                const I lo=b[std::size_t(reps[2*p])*s.n+j+l];
                const I hi=2*p+1<groups_?b[std::size_t(reps[2*p+1])*s.n+j+l]:0;
                b_[j*pairs_+p*16+l]=matrix215::word(lo,hi);
            }
    }
    // Four independent chains per sign segment, no branch on zero membership and no scatter
    // into a shared accumulator. Each subset and signed difference are bounded by 2^29.
    I reduce_segment(const I* row,std::size_t g)const noexcept{
        const auto* idx=indices_.data()+offsets_[g];
        const std::size_t n=offsets_[g+1]-offsets_[g];
        I s0=0,s1=0,s2=0,s3=0;std::size_t k=0;
        for(;k+4<=n;k+=4){s0+=row[idx[k]];s1+=row[idx[k+1]];s2+=row[idx[k+2]];s3+=row[idx[k+3]];}
        for(;k<n;++k)s0+=row[idx[k]];
        return (s0+s1)+(s2+s3);
    }
    I reduce(const I* row,std::size_t g)const noexcept{
        return reduce_segment(row,2*g)-reduce_segment(row,2*g+1);
    }
    // Rejection-only bounded sample. A matching first column is NOT a
    // proof of equivalence: compare the whole sampled opposite pair.
    // Never negate an unvalidated signed64 value.
    static bool candidate(Shape s,const Values& b)noexcept{
        std::uint16_t seen[2][128]{};
        for(std::size_t k=0;k<std::min(s.k,std::size_t(32));++k){
            const auto* row=b.data()+k*s.n;const I first=row[0];
            if(first<-127||first>127||first==0)continue;
            const unsigned sign=first<0,mag=static_cast<unsigned>(sign?-first:first);
            if(auto previous=seen[1-sign][mag]){
                const auto* other=b.data()+std::size_t(previous-1)*s.n;
                bool opposite=true;
                for(std::size_t j=0;j<s.n;++j)
                    if(row[j]<-127||row[j]>127||other[j]!=-row[j]){opposite=false;break;}
                if(opposite)return true;
            }
            if(!seen[sign][mag])seen[sign][mag]=static_cast<std::uint16_t>(k+1);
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


    // Reconstruct in signed64 lanes. Shifts here are hardware bit shifts
    // with defined modular semantics, not signed C++ shifts.
#define MANTI238_STEPBW(a,x,y) _mm512_add_epi32(a,_mm512_madd_epi16(x,y))
#define MANTI238_STEPVNNI(a,x,y) _mm512_dpwssd_epi32(a,x,y)
#define MANTI238_DUAL512(NAME,TARGET,STEP) \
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
    MANTI238_DUAL512(dualbw,"avx512f,avx512bw",MANTI238_STEPBW)
    MANTI238_DUAL512(dualvnni,"avx512f,avx512bw,avx512vnni",MANTI238_STEPVNNI)
#undef MANTI238_DUAL512
#undef MANTI238_STEPBW
#undef MANTI238_STEPVNNI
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
    static std::optional<SignedPanel> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v238 B shape");
        if(s.m<128||s.k<128||s.n<128||s.n%16||!available(Isa::avx2))return std::nullopt;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(!candidate(s,b))return std::nullopt;
        const std::size_t cap=std::min(std::size_t(16),s.k/16);
        std::vector<std::uint16_t> reps,map(s.k,skip);
        reps.reserve(cap);
        std::size_t active=0;
        unsigned signs[16]{};
        for(std::size_t k=0;k<s.k;++k){
            const auto* row=b.data()+k*s.n;
            const auto p=prefix_row(row,s.n);
            if(p==2)return std::nullopt;
            if(p==0)continue;
            ++active;
            std::size_t g=0;unsigned neg=0;
            for(;g<reps.size();++g){
                const auto* ref=b.data()+std::size_t(reps[g])*s.n;
                if(std::equal(row,row+s.n,ref))break;
                // Both complete rows have already passed signed [-127,127].
                if(std::equal(row,row+s.n,ref,[](I x,I y){return x==-y;})){neg=1;break;}
            }
            if(g==reps.size()){
                if(g==cap)return std::nullopt;
                reps.push_back(static_cast<std::uint16_t>(k));
            }
            signs[g]|=1u<<neg;
            map[k]=static_cast<std::uint16_t>(2*g+neg);
        }
        // Only fully proved nonzero rows are grouped. Require substantial
        // savings even against a sparse-only baseline, not just dense.
        if(reps.empty()||active<s.k/4||reps.size()*8>active)return std::nullopt;
        // Require both signs in EVERY group; this proves 2x fewer distinct
        // nonzero rows than unsigned duplicate grouping. Otherwise fallback.
        for(std::size_t g=0;g<reps.size();++g)if(signs[g]!=3)return std::nullopt;
        return SignedPanel(s,b,std::move(map),reps,active);
#else
        return std::nullopt;
#endif
    }
    std::size_t unique_rows()const noexcept{return groups_;}
    std::size_t active_rows()const noexcept{return active_;}
    std::size_t retained_bytes()const noexcept{return (b_.capacity()+indices_.capacity())*sizeof(std::int32_t)+offsets_.capacity()*sizeof(std::uint16_t);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v238 alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v238 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&request!=Isa::avx512bw&&request!=Isa::avx512vnni)||!available(request)))
            throw std::invalid_argument("v238 unavailable ISA");
        // Complete original signed20 proof, including eliminated coordinates,
        // BEFORE any workspace mutation. Group sums are not original inputs.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){if(!matrix218::biased_bound<1048576,2097152>(a.data(),a.size()))throw std::range_error("v238 signed20 A range");}
        else
#endif
            matrix215::inspect_values(a.data(),a.size(),false);
        Stats next;next.route=Route::integer_panel;next.exact_panel=true;
        next.active_b_rows=active_;next.original_a_reads=a.size();next.products=std::uint64_t(s_.m)*groups_*s_.n;
        next.retained_right_payload_bytes=retained_bytes();next.validation_avx2=simd;
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        // Each group sum is bounded by 512*2^20=2^29.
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
            // Low digit [-32768,32767], high digit [-8192,8192].
            // <=16 unique rows: every i32 partial sum <=16*32768*127.
            // The exact reconstructed result is bounded by 512*2^20*127.
            const auto isa=request==Isa::automatic?matrix215::preferred():request;
            next.pair_budget_used=pairs_;next.panel_avx2=true;
#define MANTI238_NARROW(TILE) do { \
    std::size_t i=0;for(;i+4<=s_.m;i+=4)matrix215::TILE<4>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i+2<=s_.m;i+=2)matrix215::TILE<2>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i<s_.m;++i)matrix215::TILE<1>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
}while(false)
#define MANTI238_WIDE(TILE,R) do { \
    std::size_t i=0;for(;i+R<=s_.m;i+=R)TILE<R>(w,i); \
    for(;i<s_.m;++i)TILE<1>(w,i); \
}while(false)
            if(!wide){
                if(isa==Isa::avx512vnni){MANTI238_NARROW(tilevnni);next.isa=93;}
                else if(isa==Isa::avx512bw){MANTI238_NARROW(tile512);next.isa=92;}
                else{MANTI238_NARROW(tile256);next.isa=91;}
            }else{
                next.products*=2;
                if(isa==Isa::avx512vnni){MANTI238_WIDE(dualvnni,4);next.isa=96;}
                else if(isa==Isa::avx512bw){MANTI238_WIDE(dualbw,4);next.isa=95;}
                else{MANTI238_WIDE(dual256,2);next.isa=94;}
            }
#undef MANTI238_NARROW
#undef MANTI238_WIDE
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
