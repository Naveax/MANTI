#pragma once
#include "../v229/matrix.hpp"
#include "prefix_periodic.hpp"
#include "narrow_periodic.hpp"
#include <limits>
namespace manti::matrix230 {
using matrix226::I;using matrix226::Values;using matrix226::Shape;
using matrix226::Stats;using matrix226::Workspace;using matrix226::Route;
using matrix226::Isa;using matrix226::available;using matrix226::TinyPeriodic;
using NarrowPeriodic=matrix230narrow::NarrowPeriodic;using matrix226::FlatEntry;using matrix226::TinyEntry;
// Restore actual V219 wide engine after V227 negative performance evidence.
// Contiguous nonzero row prefix, narrow B. Exact proof of every original
// coordinate precedes narrowing. No sampled row may authorize omission.
class PrefixPanel {
    Shape s_{};
    std::size_t active_=0,pairs_=0;
    std::vector<std::int32_t> b_;
    PrefixPanel(Shape s,std::size_t active,const Values& b):s_(s),active_(active),pairs_((active+1)/2),b_(pairs_*s.n){
        for(std::size_t j=0;j<s_.n;j+=16)
            for(std::size_t p=0;p<pairs_;++p)
                for(unsigned l=0;l<16;++l){
                    const I lo=b[(2*p)*s_.n+j+l];
                    const I hi=2*p+1<active_?b[(2*p+1)*s_.n+j+l]:0;
                    b_[(j/16)*pairs_*16+p*16+l]=matrix215::word(lo,hi);
                }
    }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // Exact range test via modulo-2^64 bias: signed comparison against
    // INT64_MIN+254 accepts precisely original signed values in [-127,127].
    // Vector addition wraps by instruction semantics, not C++ signed overflow.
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
    __attribute__((target("avx2"),noinline)) static bool zero_suffix(const I* p,std::size_t n){
        std::size_t i=0;
        for(;i+32<=n;i+=32){auto a=_mm256_or_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i)),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i+4)));for(unsigned j=8;j<32;j+=4)a=_mm256_or_si256(a,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i+j)));if(!_mm256_testz_si256(a,a))return false;}
        for(;i+4<=n;i+=4){auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i));if(!_mm256_testz_si256(a,a))return false;}
        for(;i<n;++i)if(p[i])return false;return true;
    }
    __attribute__((target("avx2"))) static inline __m128i low4(const I* p){
        return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)),
            _mm256_setr_epi32(0,2,4,6,0,0,0,0)));
    }
    __attribute__((target("avx2"))) void pack(const Values& a,std::vector<std::int32_t>& dst)const{
        for(std::size_t i=0;i<s_.m;++i){
            const auto* src=a.data()+i*s_.k;
            auto* out=dst.data()+i*pairs_;
            std::size_t k=0;
            for(;k+8<=active_;k+=8){
                const auto x=_mm_packs_epi32(low4(src+k),low4(src+k+4));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out+k/2),x);
            }
            for(;k<active_;k+=2)out[k/2]=matrix215::word(src[k],k+1<active_?src[k+1]:0);
        }
    }
#endif
public:
    static std::optional<PrefixPanel> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v230 B shape");
        if(s.m<64||s.k<64||s.n<64||s.n%16||!available(Isa::avx2))return std::nullopt;
        // Reject dense input without extra full scan. All rejected inputs
        // use the existing checked engine; accepted input is fully proved.
        if(std::any_of(b.end()-s.n,b.end(),[](I x){return x!=0;}))return std::nullopt;
        // Decline is not a validation receipt: fallback fully validates B.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        std::size_t active=0;
        for(;active<s.k;++active){
            const auto proof=prefix_row(b.data()+active*s.n,s.n);
            if(proof==2)return std::nullopt;
            if(proof==0)break;
            if(active+1>3*s.k/4)return std::nullopt;
        }
        if(active<16)return std::nullopt;
        // Exact zero proof over ALL omitted original coordinates.
        if(!zero_suffix(b.data()+active*s.n,(s.k-active)*s.n))return std::nullopt;
        return PrefixPanel(s,active,b);
#else
        return std::nullopt;
#endif
    }
    std::size_t retained_bytes()const noexcept{return b_.capacity()*sizeof(std::int32_t);}
    std::size_t active_rows()const noexcept{return active_;}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v230 alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v230 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&request!=Isa::avx512bw&&request!=Isa::avx512vnni)||!available(request)))
            throw std::invalid_argument("v230 unavailable ISA");
        // Validate even eliminated A suffix coordinates. Full signed16
        // proof implies signed20. B<=127 makes every signed32 lane safe:
        // 512*32768*127=2130706432 < INT32_MAX.
        const bool narrow=matrix218::validate_narrow(a.data(),a.size(),simd);
        Stats next;next.route=Route::integer_panel;next.exact_panel=true;
        next.active_b_rows=active_;next.original_a_reads=a.size();
        next.products=std::uint64_t(s_.m)*active_*s_.n;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        next.validation_avx2=simd;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd&&narrow){
            w.packed_a.resize(s_.m*pairs_);
            pack(a,w.packed_a);
            const auto isa=request==Isa::automatic?matrix215::preferred():request;
            // Full budget needs no chunking; reuse existing exact tiles.
            next.pair_budget_used=pairs_;
#define MANTI230_RUN(TILE) do { \
    std::size_t i=0; \
    for(;i+4<=s_.m;i+=4)matrix215::TILE<4>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i+2<=s_.m;i+=2)matrix215::TILE<2>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i<s_.m;++i)matrix215::TILE<1>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
} while(false)
            if(isa==Isa::avx512vnni){MANTI230_RUN(tilevnni);next.isa=74;}
            else if(isa==Isa::avx512bw){MANTI230_RUN(tile512);next.isa=73;}
            else{MANTI230_RUN(tile256);next.isa=72;}
#undef MANTI230_RUN
            next.panel_avx2=true;
            next.workspace_capacity_bytes=matrix215::PreparedRight::workspace_capacity_bytes(w);
            st=next;return;
        }
#endif
        // Wide A or scalar: exact signed64, no narrowing. Every term and
        // partial sum is bounded by 512*2^20*127 < 2^49.
        for(std::size_t i=0;i<s_.m;++i)for(std::size_t j=0;j<s_.n;j+=16){
            I acc[16]{};const auto* rhs=b_.data()+(j/16)*pairs_*16;
            for(std::size_t p=0;p<pairs_;++p){
                const I x=a[i*s_.k+2*p],y=2*p+1<active_?a[i*s_.k+2*p+1]:0;
                for(unsigned l=0;l<16;++l){auto word=rhs[p*16+l];acc[l]+=x*matrix215::low(word)+y*matrix215::high(word);}
            }
            std::copy_n(acc,16,w.panel_output.data()+i*s_.n+j);
        }
        next.workspace_capacity_bytes=matrix215::PreparedRight::workspace_capacity_bytes(w);st=next;
    }
};

class PreparedRight {
    using Engine=std::variant<matrix215::PreparedRight,matrix230prefix::PrefixPeriodic,
        matrix219::WidePeriodic,NarrowPeriodic,FlatEntry,TinyPeriodic,TinyEntry,PrefixPanel>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v230 B shape");
        // Every V216–V220 special admission requires all dimensions >=64.
        // Directly invoke the exact same original fallback below that bound.
        if(s.m<64||s.k<64||s.n<64){
            if(s.m<=32&&s.k<=32&&s.n<=32)
                if(auto p=TinyEntry::admit(s,b))return Engine(std::in_place_index<6>,std::move(*p));
            if(s.m>=8&&s.k>=8&&s.n>=8&&s.m<=32&&s.k<=32&&s.n<=32&&s.n%4==0)
                if(auto p=TinyPeriodic::admit(s,b))
                    return Engine(std::in_place_index<5>,std::move(*p));
            return Engine(std::in_place_index<0>,s,b);
        }
        if(auto p=matrix230prefix::PrefixPeriodic::admit(s,b))
            return Engine(std::in_place_index<1>,std::move(*p));
        if(auto p=matrix219::WidePeriodic::admit(s,b))
            return Engine(std::in_place_index<2>,std::move(*p));
        if(auto p=NarrowPeriodic::admit(s,b))
            return Engine(std::in_place_index<3>,std::move(*p));
        if(auto p=PrefixPanel::admit(s,b))
            return Engine(std::in_place_index<7>,std::move(*p));
        if(auto p=FlatEntry::admit(s,b))
            return Engine(std::in_place_index<4>,std::move(*p));
        return Engine(std::in_place_index<0>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):engine_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    // Diagnostic only, selected before A or benchmark results are known.
    unsigned engine_index()const noexcept{return unsigned(engine_.index());}
    Route route()const noexcept{
        switch(engine_.index()){
        case 0:return std::get<0>(engine_).route();
        case 4:return std::get<4>(engine_).route();
        case 5:return Route::tiny_exact;
        case 6:return std::get<6>(engine_).route();
        case 7:return Route::integer_panel;
        default:return Route::periodic_exact;
        }
    }
    std::size_t right_payload_bytes()const noexcept{
        switch(engine_.index()){
        case 0:return std::get<0>(engine_).right_payload_bytes();
        case 1:return std::get<1>(engine_).retained_bytes();
        case 2:return std::get<2>(engine_).retained_bytes();
        case 3:return std::get<3>(engine_).retained_bytes();
        case 4:return std::get<4>(engine_).retained_bytes();
        case 5:return std::get<5>(engine_).retained_bytes();
        case 6:return std::get<6>(engine_).retained_bytes();
        case 7:return std::get<7>(engine_).retained_bytes();
        default:return 0; // immutable, never valueless after construction
        }
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{return matrix215::PreparedRight::workspace_capacity_bytes(w);}
    const Values& output(const Workspace& w)const noexcept{
        return engine_.index()==0?std::get<0>(engine_).output(w):w.panel_output;
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true)const{
        switch(engine_.index()){
        case 0:std::get<0>(engine_).multiply_into(a,w,st,simd);return;
        case 1:std::get<1>(engine_).multiply_into(a,w,st,simd);break;
        case 2:std::get<2>(engine_).multiply_into(a,w,st,simd);return;
        case 3:std::get<3>(engine_).multiply_into(a,w,st,simd);break;
        case 4:std::get<4>(engine_).multiply_into(a,w,st,simd);return;
        case 5:std::get<5>(engine_).multiply_into(a,w,st,simd);return;
        case 6:std::get<6>(engine_).multiply_into(a,w,st,simd);return;
        case 7:std::get<7>(engine_).multiply_into(a,w,st,simd);return;
        default:throw std::logic_error("v230 invalid engine");
        }
        // Match the V218/V220 outer wrapper's receipt finalization.
        st.workspace_capacity_bytes=workspace_capacity_bytes(w);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==0)return std::get<0>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};



} // namespace manti::matrix230
