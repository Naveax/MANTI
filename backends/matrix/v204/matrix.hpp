#pragma once
#include "../v202/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace manti::matrix204 {
using matrix202::I;
using matrix202::Values;
using matrix202::Shape;
enum class Route : unsigned { integer_panel=0, previous202=1 };
enum class Isa : unsigned { scalar=0, avx2=46, avx512bw=47, avx512vnni=48, automatic=99 };
inline bool available(Isa isa) noexcept {
    if(isa==Isa::scalar||isa==Isa::automatic)return true;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if(isa==Isa::avx2)return __builtin_cpu_supports("avx2");
    if(isa==Isa::avx512bw)return __builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw");
    if(isa==Isa::avx512vnni)return available(Isa::avx512bw)&&__builtin_cpu_supports("avx512vnni");
#endif
    return false;
}
inline Isa preferred() noexcept {
    for(auto isa:{Isa::avx512vnni,Isa::avx512bw,Isa::avx2})
        if(available(isa))return isa;
    return Isa::scalar;
}
// A pair instruction computes TWO signed16 products in one signed32 lane.
// This conservative bound also proves every intermediate partial sum,
// not only the final value. In particular (-32768)*(-32768) twice is
// 2^31 and is rejected BEFORE issuing any pair instruction.
inline std::size_t pair_budget(I max_a,I max_b,std::size_t pairs) noexcept {
    if(max_a<0||max_b<0||max_a>32768||max_b>32768)return 0;
    const auto bound=2*max_a*max_b;
    return bound?std::min(pairs,std::size_t(INT32_MAX/bound)):pairs;
}
inline std::int32_t word(I lo,I hi) noexcept {
    return std::int32_t(hi)*65536+std::uint16_t(lo);
}
inline I low(std::int32_t x) noexcept {
    const auto u=std::uint32_t(x)&65535u;
    return u>=32768u?I(u)-65536:I(u);
}
inline I high(std::int32_t x) noexcept {
    const auto u=std::uint32_t(x)>>16;
    return u>=32768u?I(u)-65536:I(u);
}
struct Stats {
    Route route=Route::previous202;
    std::size_t original_a_reads=0,active_b_rows=0,pair_budget_used=0;
    std::size_t retained_right_payload_bytes=0,workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool panel_avx2=false,reused_output=false,exact_panel=false;
};
struct Workspace {
    Values panel_output;
    std::vector<std::int32_t> packed_a;
    matrix202::Workspace legacy;
};

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
// All three implementations consume the same panel-major 16-column
// B layout. Four independent row accumulators share each B vector load.
// Widen every proven chunk BEFORE adding it to the signed64 output.
#define MANTI204_TILE(NAME,TARGET,VEC,LANES,ZERO,LOAD,BROADCAST,STEP,STORE) \
template<unsigned R> __attribute__((target(TARGET))) inline void NAME( \
    Shape s,const std::vector<std::int32_t>& a,const std::vector<std::int32_t>& b, \
    Values& out,std::size_t pairs,std::size_t budget,std::size_t i) { \
    for(std::size_t j=0;j<s.n;j+=16) { \
        const auto* rhs=b.data()+(j/16)*pairs*16; \
        for(unsigned offset=0;offset<16;offset+=LANES) { \
            for(std::size_t p=0;p<pairs;) { \
                const auto end=std::min(p+budget,pairs); \
                const bool first=p==0; \
                VEC acc[R]; \
                for(unsigned row=0;row<R;++row)acc[row]=ZERO(); \
                for(;p<end;++p) { \
                    const auto y=LOAD(rhs+p*16+offset); \
                    for(unsigned row=0;row<R;++row) { \
                        const auto x=BROADCAST(a[(i+row)*pairs+p]); \
                        acc[row]=STEP(acc[row],x,y); \
                    } \
                } \
                for(unsigned row=0;row<R;++row) { \
                    std::int32_t lanes[LANES]; STORE(lanes,acc[row]); \
                    auto* dst=out.data()+(i+row)*s.n+j+offset; \
                    for(unsigned l=0;l<LANES;++l) { \
                        if(first)dst[l]=I(lanes[l]);else dst[l]+=I(lanes[l]); \
                    } \
                } \
            } \
        } \
    } \
}
#define MANTI204_LOAD256(p) _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))
#define MANTI204_STORE256(p,v) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p),v)
#define MANTI204_STEP256(a,x,y) _mm256_add_epi32(a,_mm256_madd_epi16(x,y))
#define MANTI204_LOAD512(p) _mm512_loadu_si512(static_cast<const void*>(p))
#define MANTI204_STORE512(p,v) _mm512_storeu_si512(static_cast<void*>(p),v)
#define MANTI204_STEP512(a,x,y) _mm512_add_epi32(a,_mm512_madd_epi16(x,y))
MANTI204_TILE(tile256,"avx2",__m256i,8,_mm256_setzero_si256,MANTI204_LOAD256,_mm256_set1_epi32,MANTI204_STEP256,MANTI204_STORE256)
MANTI204_TILE(tile512,"avx512f,avx512bw",__m512i,16,_mm512_setzero_si512,MANTI204_LOAD512,_mm512_set1_epi32,MANTI204_STEP512,MANTI204_STORE512)
MANTI204_TILE(tilevnni,"avx512f,avx512bw,avx512vnni",__m512i,16,_mm512_setzero_si512,MANTI204_LOAD512,_mm512_set1_epi32,_mm512_dpwssd_epi32,MANTI204_STORE512)
#undef MANTI204_TILE
#undef MANTI204_LOAD256
#undef MANTI204_STORE256
#undef MANTI204_STEP256
#undef MANTI204_LOAD512
#undef MANTI204_STORE512
#undef MANTI204_STEP512
#endif

class NarrowRight {
    Shape s_{};
    std::vector<std::uint16_t> active_;
    std::vector<std::int32_t> packed_;
    I max_b_=0;
    struct Proof {
        std::array<std::uint16_t,512> rows{};
        std::size_t count=0;
        I magnitude=0;
        bool narrow=true;
    };
    static void shape_check(Shape s,const Values& b) {
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v204 B shape");
    }
    static Proof prove(Shape s,const Values& b) {
        shape_check(s,b);
        Proof proof;
        for(std::size_t k=0;k<s.k;++k) {
            bool nonzero=false;
            for(std::size_t j=0;j<s.n;++j) {
                const I x=b[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))throw std::range_error("v204 B range");
                proof.narrow&=x>=-32768&&x<=32767;
                proof.magnitude=std::max(proof.magnitude,x<0?-x:x);
                nonzero|=x!=0;
            }
            if(nonzero)proof.rows[proof.count++]=std::uint16_t(k);
        }
        return proof;
    }
    NarrowRight(Shape s,const Values& b,const Proof& proof):
        s_(s),active_(proof.rows.begin(),proof.rows.begin()+proof.count),max_b_(proof.magnitude) {
        if(s.n%16||!proof.narrow||proof.count<2)
            throw std::invalid_argument("v204 narrow panel admission");
        const auto pairs=(active_.size()+1)/2;
        packed_.resize(pairs*s.n);
        for(std::size_t j=0;j<s.n;j+=16)
            for(std::size_t p=0;p<pairs;++p)
                for(unsigned l=0;l<16;++l) {
                    const auto lo=b[std::size_t(active_[2*p])*s.n+j+l];
                    const auto hi=2*p+1<active_.size()?b[std::size_t(active_[2*p+1])*s.n+j+l]:0;
                    packed_[(j/16)*pairs*16+p*16+l]=word(lo,hi);
                }
    }
public:
    NarrowRight(Shape s,const Values& b):NarrowRight(s,b,prove(s,b)) {}
    static std::optional<NarrowRight> admit(Shape s,const Values& b) {
        shape_check(s,b);
        if(s.m<64||s.k<32||s.n<64||s.n%16||preferred()==Isa::scalar)return std::nullopt;
        // Sampling can reject a performance route only. It cannot prove
        // support, equality, narrowness or any arithmetic precondition.
        std::array<std::uint64_t,512> sig{};
        std::fill_n(sig.begin(),s.n,14695981039346656037ull);
        unsigned sampled_active=0;
        for(unsigned t=0;t<4;++t) {
            const auto k=t*(s.k-1)/3;
            bool active=false;
            for(std::size_t j=0;j<s.n;++j) {
                const I x=b[k*s.n+j];
                if(x<-32768||x>32767)return std::nullopt;
                active|=x!=0;
                sig[j]^=std::uint64_t(x);
                sig[j]*=1099511628211ull;
            }
            sampled_active+=unsigned(active);
        }
        if(sampled_active<2)return std::nullopt;
        std::sort(sig.begin(),sig.begin()+s.n);
        if(std::adjacent_find(sig.begin(),sig.begin()+s.n)!=sig.begin()+s.n)return std::nullopt;
        const auto proof=prove(s,b);
        if(!proof.narrow||proof.count<8)return std::nullopt;
        return NarrowRight(s,b,proof);
    }
    std::size_t retained_bytes() const noexcept {
        return packed_.capacity()*sizeof(std::int32_t)+active_.capacity()*sizeof(std::uint16_t);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,Isa request=Isa::automatic)const {
        if(&a==&w.panel_output||&a==&w.legacy.panel_output||
           &a==&w.legacy.legacy.panel_output||&a==&w.legacy.legacy.legacy.output||
           matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v204 workspace alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v204 A shape");
        I max_a=0;bool narrow_a=true;
        for(I x:a) {
            if(x<-(I(1)<<20)||x>(I(1)<<20))throw std::range_error("v204 A range");
            max_a=std::max(max_a,x<0?-x:x);
            narrow_a&=x>=-32768&&x<=32767;
        }
        auto isa=request==Isa::automatic?preferred():request;
        if(!available(isa))throw std::invalid_argument("v204 unsupported ISA");
        const auto pairs=(active_.size()+1)/2;
        const auto budget=narrow_a?pair_budget(max_a,max_b_,pairs):0;
        if(!budget)isa=Isa::scalar;
        Stats next;
        next.route=Route::integer_panel;next.exact_panel=true;
        next.original_a_reads=a.size();next.active_b_rows=active_.size();
        next.products=std::uint64_t(s_.m)*active_.size()*s_.n;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        next.pair_budget_used=budget;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(isa!=Isa::scalar) {
            w.packed_a.resize(s_.m*pairs);
            for(std::size_t i=0;i<s_.m;++i)
                for(std::size_t p=0;p<pairs;++p)
                    w.packed_a[i*pairs+p]=word(a[i*s_.k+active_[2*p]],
                        2*p+1<active_.size()?a[i*s_.k+active_[2*p+1]]:0);
#define MANTI204_RUN(TILE) do { \
    std::size_t i=0; \
    for(;i+4<=s_.m;i+=4)TILE<4>(s_,w.packed_a,packed_,w.panel_output,pairs,budget,i); \
    for(;i+2<=s_.m;i+=2)TILE<2>(s_,w.packed_a,packed_,w.panel_output,pairs,budget,i); \
    for(;i<s_.m;++i)TILE<1>(s_,w.packed_a,packed_,w.panel_output,pairs,budget,i); \
} while(false)
            if(isa==Isa::avx512vnni)MANTI204_RUN(tilevnni);
            else if(isa==Isa::avx512bw)MANTI204_RUN(tile512);
            else MANTI204_RUN(tile256);
#undef MANTI204_RUN
            next.panel_avx2=true;next.isa=unsigned(isa);
            st=next;return;
        }
#endif
        // Full signed20 A and the exceptional unsafe pair use signed64.
        // No truncation, saturation, or attempted overflowing instruction.
        for(std::size_t i=0;i<s_.m;++i)
            for(std::size_t j=0;j<s_.n;j+=16) {
                I acc[16]{};
                const auto* rhs=packed_.data()+(j/16)*pairs*16;
                for(std::size_t p=0;p<pairs;++p) {
                    const I x=a[i*s_.k+active_[2*p]];
                    const I y=2*p+1<active_.size()?a[i*s_.k+active_[2*p+1]]:0;
                    for(unsigned l=0;l<16;++l) {
                        const auto v=rhs[p*16+l];
                        acc[l]+=x*low(v)+y*high(v);
                    }
                }
                std::copy_n(acc,16,w.panel_output.data()+i*s_.n+j);
            }
        st=next;
    }
};
class PreparedRight {
    using Engines=std::variant<NarrowRight,matrix202::PreparedRight>;
    Shape s_{};
    Engines engine_;
    static Engines make(Shape s,const Values& b) {
        auto candidate=NarrowRight::admit(s,b);
        if(candidate)return Engines(std::in_place_index<0>,std::move(*candidate));
        return Engines(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):s_(s),engine_(make(s,b)) {}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return engine_.index()==0?Route::integer_panel:Route::previous202;}
    std::size_t right_payload_bytes()const noexcept {
        return engine_.index()==0?std::get<0>(engine_).retained_bytes():std::get<1>(engine_).right_payload_bytes();
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept {
        return w.panel_output.capacity()*sizeof(I)+w.packed_a.capacity()*sizeof(std::int32_t)+
               matrix202::PreparedRight::workspace_capacity_bytes(w.legacy);
    }
    const Values& output(const Workspace& w)const noexcept {
        return engine_.index()==0?w.panel_output:std::get<1>(engine_).output(w.legacy);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool allow_simd=true)const {
        if(&a==&w.panel_output)throw std::invalid_argument("v204 A aliases output");
        Stats next;
        if(engine_.index()==0)
            std::get<0>(engine_).multiply_into(a,w,next,allow_simd?Isa::automatic:Isa::scalar);
        else {
            matrix202::Stats p;
            std::get<1>(engine_).multiply_into(a,w.legacy,p,allow_simd);
            next.original_a_reads=p.original_a_reads;next.products=p.products;
            next.isa=p.isa;next.panel_avx2=p.panel_avx2;next.reused_output=p.reused_output;
            next.retained_right_payload_bytes=p.retained_right_payload_bytes;
        }
        next.workspace_capacity_bytes=workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,bool allow_simd=true)const {
        Workspace w;multiply_into(a,w,st,allow_simd);
        if(engine_.index()==0)return std::move(w.panel_output);
        return std::get<1>(engine_).output(w.legacy);
    }
};
} // namespace manti::matrix204
