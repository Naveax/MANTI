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

namespace manti::matrix215 {
using matrix202::I;
using matrix202::Values;
using matrix202::Shape;
enum class Route : unsigned { integer_panel=0, previous202=1, fma_panel=2, exact_zero=3, exact_singleton=4, tiny_exact=5, periodic_exact=6 };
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
    std::size_t original_a_reads=0,active_b_rows=0,pair_budget_used=0,unique_columns=0;
    std::size_t retained_right_payload_bytes=0,workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool panel_avx2=false,reused_output=false,exact_panel=false,validation_avx2=false,single_entry=false;
};
struct Workspace {
    Values panel_output, compact_a, tiny_output;
    std::vector<double> fma_scratch;
    std::vector<std::int32_t> packed_a;
    matrix202::Workspace legacy;
};

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
// All three implementations consume the same panel-major 16-column
// B layout. Four independent row accumulators share each B vector load.
// Widen every proven chunk BEFORE adding it to the signed64 output.
#define MANTI215_TILE(NAME,TARGET,VEC,LANES,ZERO,LOAD,BROADCAST,STEP,STORE) \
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
#define MANTI215_LOAD256(p) _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))
#define MANTI215_STORE256(p,v) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p),v)
#define MANTI215_STEP256(a,x,y) _mm256_add_epi32(a,_mm256_madd_epi16(x,y))
#define MANTI215_LOAD512(p) _mm512_loadu_si512(static_cast<const void*>(p))
#define MANTI215_STORE512(p,v) _mm512_storeu_si512(static_cast<void*>(p),v)
#define MANTI215_STEP512(a,x,y) _mm512_add_epi32(a,_mm512_madd_epi16(x,y))
// Fused 16-column AVX2 tile: two B loads and one A broadcast per
// row/pair. Two groups of signed32 lanes obey the SAME proven budget.
// Each chunk is widened to i64 in registers before any output addition.
__attribute__((target("avx2"))) inline void store8_wide(
    I* dst,__m256i sum,bool first) {
    auto lo=_mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum));
    auto hi=_mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum,1));
    if(!first) {
        lo=_mm256_add_epi64(lo,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)));
        hi=_mm256_add_epi64(hi,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst+4)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+4),hi);
}
template<unsigned R> __attribute__((target("avx2"))) inline void tile256(
    Shape s,const std::vector<std::int32_t>& a,const std::vector<std::int32_t>& b,
    Values& out,std::size_t pairs,std::size_t budget,std::size_t i) {
    static_assert(R==1||R==2||R==4,"V215 tile rows");
    for(std::size_t j=0;j<s.n;j+=16){
        const auto* rhs=b.data()+(j/16)*pairs*16;
        for(std::size_t p=0;p<pairs;){
            const auto end=std::min(p+budget,pairs);
            const bool first=p==0;
            __m256i lo[R],hi[R];
            for(unsigned row=0;row<R;++row){lo[row]=_mm256_setzero_si256();hi[row]=_mm256_setzero_si256();}
            for(;p<end;++p){
                const auto b0=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs+p*16));
                const auto b1=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs+p*16+8));
                for(unsigned row=0;row<R;++row){
                    const auto x=_mm256_set1_epi32(a[(i+row)*pairs+p]);
                    lo[row]=_mm256_add_epi32(lo[row],_mm256_madd_epi16(x,b0));
                    hi[row]=_mm256_add_epi32(hi[row],_mm256_madd_epi16(x,b1));
                }
            }
            for(unsigned row=0;row<R;++row){
                auto* dst=out.data()+(i+row)*s.n+j;
                store8_wide(dst,lo[row],first);
                store8_wide(dst+8,hi[row],first);
            }
        }
    }
}
MANTI215_TILE(tile512,"avx512f,avx512bw",__m512i,16,_mm512_setzero_si512,MANTI215_LOAD512,_mm512_set1_epi32,MANTI215_STEP512,MANTI215_STORE512)
MANTI215_TILE(tilevnni,"avx512f,avx512bw,avx512vnni",__m512i,16,_mm512_setzero_si512,MANTI215_LOAD512,_mm512_set1_epi32,_mm512_dpwssd_epi32,MANTI215_STORE512)
#undef MANTI215_TILE
#undef MANTI215_LOAD256
#undef MANTI215_STORE256
#undef MANTI215_STEP256
#undef MANTI215_LOAD512
#undef MANTI215_STORE512
#undef MANTI215_STEP512
#endif

// Sample only to reject the degenerate route. Samples never authorize
// omission of a row or validation of a coordinate.
inline unsigned sample_activity(Shape s,const Values& b){
    unsigned seen=0;
    std::size_t previous=s.k;
    for(unsigned t=0;t<8;++t){
        const auto k=t*(s.k-1)/7;
        if(k==previous)continue;
        previous=k;
        const auto* row=b.data()+k*s.n;
        if(std::any_of(row,row+s.n,[](I x){return x!=0;})&&++seen==2)return seen;
    }
    return seen;
}
inline bool inspect_scalar(const I* p,std::size_t n){
    bool active=false;
    for(std::size_t i=0;i<n;++i){
        const I x=p[i];
        if(x<-(I(1)<<20)||x>(I(1)<<20))throw std::range_error("v215 signed20 range");
        active|=x!=0;
    }
    return active;
}
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) inline bool inspect_avx2(const I* p,std::size_t n){
    const auto low=_mm256_set1_epi64x(-(I(1)<<20));
    const auto high=_mm256_set1_epi64x(I(1)<<20);
    auto bad=_mm256_setzero_si256(),nz=bad;
    std::size_t i=0;
    for(;i+4<=n;i+=4){
        const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i));
        bad=_mm256_or_si256(bad,_mm256_or_si256(_mm256_cmpgt_epi64(low,x),_mm256_cmpgt_epi64(x,high)));
        nz=_mm256_or_si256(nz,x);
    }
    if(!_mm256_testz_si256(bad,bad))throw std::range_error("v215 signed20 range");
    // No short-circuit: the scalar tail must always be range checked.
    const bool tail=inspect_scalar(p+i,n-i);
    return tail||!_mm256_testz_si256(nz,nz);
}
__attribute__((target("avx2"))) inline void singleton_avx2(
    Shape s,std::size_t row,const Values& a,const std::vector<std::int32_t>& b,Values& out){
    for(std::size_t i=0;i<s.m;++i){
        const I x=a[i*s.k+row];
        const auto ax=_mm256_set1_epi64x(x);
        auto* dst=out.data()+i*s.n;
        std::size_t j=0;
        for(;j+4<=s.n;j+=4){
            const auto by=_mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b.data()+j)));
            const auto z=_mm256_mul_epi32(ax,by);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),z);
        }
        for(;j<s.n;++j)dst[j]=x*I(b[j]);
    }
}
#endif
inline bool inspect_values(const I* p,std::size_t n,bool simd){
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if(simd)return inspect_avx2(p,n);
#else
    (void)simd;
#endif
    return inspect_scalar(p,n);
}
// Exact range/magnitude proof. No caller-owned data is modified.
// A signed16 proof must distinguish +32768 from -32768.
struct MagnitudeProof {
    I maximum=0;
    bool narrow=true;
};
inline MagnitudeProof magnitude_scalar(const I* p,std::size_t n){
    MagnitudeProof result;
    for(std::size_t i=0;i<n;++i){
        const I x=p[i];
        if(x<-(I(1)<<20)||x>(I(1)<<20))
            throw std::range_error("v215 signed20 range");
        result.maximum=std::max(result.maximum,x<0?-x:x);
        result.narrow&=x>=-32768&&x<=32767;
    }
    return result;
}
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) inline MagnitudeProof magnitude_avx2(const I* p,std::size_t n){
    const auto low=_mm256_set1_epi64x(-(I(1)<<20)),high=_mm256_set1_epi64x(I(1)<<20);
    const auto nlow=_mm256_set1_epi64x(-32768),nhigh=_mm256_set1_epi64x(32767);
    auto bad=_mm256_setzero_si256(),wide=bad,maximum=bad;
    std::size_t i=0;
    for(;i+4<=n;i+=4){
        const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i));
        bad=_mm256_or_si256(bad,_mm256_or_si256(_mm256_cmpgt_epi64(low,x),_mm256_cmpgt_epi64(x,high)));
        wide=_mm256_or_si256(wide,_mm256_or_si256(_mm256_cmpgt_epi64(nlow,x),_mm256_cmpgt_epi64(x,nhigh)));
        // After full signed20 validation, the low dword is the exact
        // signed value; its high dword is 0 or -1. The latter's abs=1
        // cannot increase the true maximum (a negative x has |x|>=1).
        // Invalid inputs are rejected before this reduction is used.
        maximum=_mm256_max_epu32(maximum,_mm256_abs_epi32(x));
    }
    if(!_mm256_testz_si256(bad,bad))throw std::range_error("v215 signed20 range");
    auto result=magnitude_scalar(p+i,n-i);
    alignas(32) std::uint32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),maximum);
    for(auto v:lanes)result.maximum=std::max(result.maximum,I(v));
    result.narrow&=_mm256_testz_si256(wide,wide)!=0;
    return result;
}
#endif
inline MagnitudeProof magnitude_values(const I* p,std::size_t n,bool simd){
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if(simd)return magnitude_avx2(p,n);
#else
    (void)simd;
#endif
    return magnitude_scalar(p,n);
}
class SpecialRight {
    Shape s_{};
    std::size_t row_=0;
    std::uint16_t column_=0;
    std::int32_t single_=0;
    std::vector<std::int32_t> b_;
    SpecialRight(Shape s,std::size_t row,std::uint16_t column,std::int32_t single,
                 std::vector<std::int32_t> b):
        s_(s),row_(row),column_(column),single_(single),b_(std::move(b)){}
public:
    static std::optional<SpecialRight> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v215 B shape");
        // Independently prove support
        // and signed20 range of EVERY row before any fast admission.
        std::size_t active=0,row=0;
        const bool simd=available(Isa::avx2);
        for(std::size_t k=0;k<s.k;++k){
            if(inspect_values(b.data()+k*s.n,s.n,simd)){
                if(++active>1)return std::nullopt; // legacy validates all B
                row=k;
            }
        }
        std::vector<std::int32_t> payload;
        std::uint16_t column=0;
        std::int32_t single=0;
        if(active){
            // The complete original B was already range checked.
            // Prove exactly one nonzero entry in the surviving row.
            const auto* src=b.data()+row*s.n;
            std::size_t count=0;
            for(std::size_t j=0;j<s.n;++j){
                if(src[j]==0)continue;
                if(++count==2)break;
                column=static_cast<std::uint16_t>(j);
                single=static_cast<std::int32_t>(src[j]);
            }
            if(count!=1){
                single=0;
                payload.resize(s.n);
                for(std::size_t j=0;j<s.n;++j)
                    payload[j]=static_cast<std::int32_t>(src[j]);
            }
        }
        return SpecialRight(s,row,column,single,std::move(payload));
    }
    Route route()const noexcept{return single_==0&&b_.empty()?Route::exact_zero:Route::exact_singleton;}
    std::size_t retained_bytes()const noexcept{
        return single_!=0?sizeof(single_)+sizeof(column_):b_.capacity()*sizeof(std::int32_t);
    }
    void multiply_into(const Values& a,Values& out,Stats& st,bool allow_simd)const{
        if(&a==&out)throw std::invalid_argument("v215 A/output alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v215 A shape");
        const bool simd=allow_simd&&available(Isa::avx2);
        // Fully check even the eliminated A positions, BEFORE mutation.
        inspect_values(a.data(),a.size(),simd);
        Stats next;
        next.route=route();next.original_a_reads=a.size();
        next.active_b_rows=route()==Route::exact_zero?0:1;
        next.single_entry=single_!=0;
        next.products=std::uint64_t(s_.m)*next.active_b_rows*(next.single_entry?1:s_.n);
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=out.capacity()>=s_.m*s_.n;
        next.validation_avx2=simd&&a.size()>=4;
        if(next.single_entry){
            // One product per output row. Clear all other coordinates,
            // including any stale values from a different B owner.
            out.assign(s_.m*s_.n,I{0});
            for(std::size_t i=0;i<s_.m;++i)
                out[i*s_.n+column_]=a[i*s_.k+row_]*I(single_);
        }else if(b_.empty()){
            out.assign(s_.m*s_.n,I{0});
        }else{
            out.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            if(simd&&s_.n>=4){
                singleton_avx2(s_,row_,a,b_,out);
                next.isa=49;next.panel_avx2=true;st=next;return;
            }
#endif
            for(std::size_t i=0;i<s_.m;++i){
                const I x=a[i*s_.k+row_];
                for(std::size_t j=0;j<s_.n;++j)out[i*s_.n+j]=x*I(b_[j]);
            }
        }
        st=next;
    }
};

class NarrowRight {
    Shape s_{};
    std::vector<std::uint16_t> active_;
    std::vector<std::int32_t> packed_;
    I max_b_=0;
    bool adaptive_=false;
    std::vector<double> fma_;
    struct Proof {
        std::array<std::uint16_t,512> rows{};
        std::size_t count=0;
        I magnitude=0;
        bool narrow=true;
    };
    static void shape_check(Shape s,const Values& b) {
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v215 B shape");
    }
    static Proof prove(Shape s,const Values& b) {
        shape_check(s,b);
        Proof proof;
        const bool simd=available(Isa::avx2)&&s.n>=16;
        for(std::size_t k=0;k<s.k;++k) {
            const auto row=magnitude_values(b.data()+k*s.n,s.n,simd);
            proof.narrow&=row.narrow;
            proof.magnitude=std::max(proof.magnitude,row.maximum);
            if(row.maximum)proof.rows[proof.count++]=std::uint16_t(k);
        }
        return proof;
    }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // The private caller has proved all original signed20 values.
    // Select the low signed32 dword of each signed64 lane, then
    // convert four exact integers to binary64. No rounding or saturation.
    __attribute__((target("avx2"))) static void pack_fma_avx2(
        Shape s,const Values& b,const std::vector<std::uint16_t>& active,
        std::vector<double>& packed){
        const auto order=_mm256_setr_epi32(0,2,4,6,0,0,0,0);
        for(std::size_t j=0;j<s.n;j+=16)
            for(std::size_t q=0;q<active.size();++q){
                const I* src=b.data()+std::size_t(active[q])*s.n+j;
                auto* dst=packed.data()+(j/16)*active.size()*16+q*16;
                for(unsigned l=0;l<16;l+=4){
                    const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+l));
                    const auto words=_mm256_permutevar8x32_epi32(x,order);
                    _mm256_storeu_pd(dst+l,_mm256_cvtepi32_pd(_mm256_castsi256_si128(words)));
                }
            }
    }
#endif
    NarrowRight(Shape s,const Values& b,const Proof& proof,bool adaptive=false):
        s_(s),active_(proof.rows.begin(),proof.rows.begin()+proof.count),max_b_(proof.magnitude),adaptive_(adaptive) {
        // Direct construction remains signed16-only. Only the private
        // adaptive proof may admit signed20 B through an exact FMA layout.
        const bool use_fma=adaptive_&&
            max_b_>4095&&
            (matrix202::fma512_available()||matrix202::fma256_available());
        if(s.n%16||proof.count<2||(!proof.narrow&&!use_fma))
            throw std::invalid_argument("v215 panel admission");
        if(use_fma) {
            fma_.resize(active_.size()*s.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            if(available(Isa::avx2)){
                pack_fma_avx2(s,b,active_,fma_);
                return;
            }
#endif
            for(std::size_t j=0;j<s.n;j+=16)
                for(std::size_t q=0;q<active_.size();++q)
                    for(unsigned l=0;l<16;++l)
                        fma_[(j/16)*active_.size()*16+q*16+l]=double(b[std::size_t(active_[q])*s.n+j+l]);
            return;
        }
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
    static std::optional<NarrowRight> admit(Shape s,const Values& b,unsigned sampled_active) {
        shape_check(s,b);
        if(s.m<64||s.k<32||s.n<64||s.n%16||preferred()==Isa::scalar||sampled_active<2)return std::nullopt;
        const auto proof=prove(s,b);
        const bool fma=matrix202::fma512_available()||matrix202::fma256_available();
        if(proof.count<8||(!proof.narrow&&!fma))return std::nullopt;
        // Fingerprint proven active rows; collisions can only reject
        // this route, never establish equality or remove computation.
        std::array<std::uint64_t,512> sig{};
        std::fill_n(sig.begin(),s.n,14695981039346656037ull);
        for(unsigned t=0;t<4;++t) {
            const auto k=std::size_t(proof.rows[t*(proof.count-1)/3]);
            for(std::size_t j=0;j<s.n;++j){
                sig[j]^=std::uint64_t(b[k*s.n+j]);
                sig[j]*=1099511628215ull;
            }
        }
        std::sort(sig.begin(),sig.begin()+s.n);
        if(std::adjacent_find(sig.begin(),sig.begin()+s.n)!=sig.begin()+s.n)return std::nullopt;
        return NarrowRight(s,b,proof,true);
    }
    Route route()const noexcept{return fma_.empty()?Route::integer_panel:Route::fma_panel;}
    std::size_t retained_bytes() const noexcept {
        return packed_.capacity()*sizeof(std::int32_t)+fma_.capacity()*sizeof(double)+active_.capacity()*sizeof(std::uint16_t);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,Isa request=Isa::automatic)const {
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||&a==&w.legacy.panel_output||
           &a==&w.legacy.legacy.panel_output||&a==&w.legacy.legacy.legacy.output||
           matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v215 workspace alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v215 A shape");
        const bool vector_proof=request!=Isa::scalar&&available(Isa::avx2);
        // A prepared binary64 panel never issues an integer pair
        // instruction. Validate all A but do not calculate a useless
        // integer magnitude/budget. Integer panels retain exact proof.
        MagnitudeProof proof;
        if(!fma_.empty())inspect_values(a.data(),a.size(),vector_proof);
        else proof=magnitude_values(a.data(),a.size(),vector_proof);
        const bool narrow_a=proof.narrow;
        const I max_a=proof.maximum;
        auto isa=request==Isa::automatic?preferred():request;
        if(!available(isa))throw std::invalid_argument("v215 unsupported ISA");
        const auto pairs=(active_.size()+1)/2;
        const auto budget=fma_.empty()&&narrow_a?pair_budget(max_a,max_b_,pairs):0;
        if(!budget)isa=Isa::scalar;
        Stats next;
        next.route=route();next.exact_panel=true;
        next.original_a_reads=a.size();next.active_b_rows=active_.size();
        next.products=std::uint64_t(s_.m)*active_.size()*s_.n;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        next.pair_budget_used=budget;
        next.validation_avx2=vector_proof&&a.size()>=4;
        w.panel_output.resize(s_.m*s_.n);
        // B-only preparation is immutable. A may change magnitude between
        // calls. For a narrow prepared B, only convert to temporary binary64
        // panels when the actual A bound makes integer execution expensive
        // or unsafe. Never reuse scratch contents across different B owners.
        const bool can_fma=request==Isa::automatic&&
            (matrix202::fma512_available()||matrix202::fma256_available());
        const bool dynamic_fma=adaptive_&&fma_.empty()&&can_fma&&
            (!narrow_a||budget<std::min(pairs,std::size_t(8)));
        if(!fma_.empty()||dynamic_fma){
            const Shape reduced{s_.m,active_.size(),s_.n};
            const std::vector<double>* rhs=&fma_;
            if(dynamic_fma){
                w.fma_scratch.resize(reduced.k*s_.n);
                for(std::size_t j=0;j<s_.n;j+=16)
                    for(std::size_t p=0;p<pairs;++p)
                        for(unsigned l=0;l<16;++l){
                            const auto v=packed_[(j/16)*pairs*16+p*16+l];
                            const auto off=(j/16)*reduced.k*16+2*p*16+l;
                            w.fma_scratch[off]=double(low(v));
                            if(2*p+1<reduced.k)w.fma_scratch[off+16]=double(high(v));
                        }
                rhs=&w.fma_scratch;
            }
            const Values* input=&a;
            if(reduced.k!=s_.k){
                w.compact_a.resize(s_.m*reduced.k);
                for(std::size_t i=0;i<s_.m;++i)
                    for(std::size_t q=0;q<reduced.k;++q)
                        w.compact_a[i*reduced.k+q]=a[i*s_.k+active_[q]];
                input=&w.compact_a;
            }
            // Every integer partial sum is bounded by 512*2^20*2^20
            // = 2^49, so the binary64 FMA is exact for all admitted A/B.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            if(can_fma&&matrix202::fma512_available()){
                matrix202::kernel512(reduced,*input,*rhs,w.panel_output);
                next.isa=44;next.panel_avx2=true;st=next;return;
            }
            if(can_fma&&matrix202::fma256_available()){
                matrix202::kernel256(reduced,*input,*rhs,w.panel_output);
                next.isa=45;next.panel_avx2=true;st=next;return;
            }
#endif
            for(std::size_t i=0;i<reduced.m;++i)
                for(std::size_t j=0;j<reduced.n;j+=16){
                    I acc[16]{};
                    const auto* b=rhs->data()+(j/16)*reduced.k*16;
                    for(std::size_t q=0;q<reduced.k;++q)
                        for(unsigned l=0;l<16;++l)
                            acc[l]+=(*input)[i*reduced.k+q]*I(b[q*16+l]);
                    std::copy_n(acc,16,w.panel_output.data()+i*reduced.n+j);
                }
            st=next;return;
        }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(isa!=Isa::scalar) {
            w.packed_a.resize(s_.m*pairs);
            for(std::size_t i=0;i<s_.m;++i)
                for(std::size_t p=0;p<pairs;++p)
                    w.packed_a[i*pairs+p]=word(a[i*s_.k+active_[2*p]],
                        2*p+1<active_.size()?a[i*s_.k+active_[2*p+1]]:0);
#define MANTI215_RUN(TILE) do { \
    std::size_t i=0; \
    for(;i+4<=s_.m;i+=4)TILE<4>(s_,w.packed_a,packed_,w.panel_output,pairs,budget,i); \
    for(;i+2<=s_.m;i+=2)TILE<2>(s_,w.packed_a,packed_,w.panel_output,pairs,budget,i); \
    for(;i<s_.m;++i)TILE<1>(s_,w.packed_a,packed_,w.panel_output,pairs,budget,i); \
} while(false)
            if(isa==Isa::avx512vnni)MANTI215_RUN(tilevnni);
            else if(isa==Isa::avx512bw)MANTI215_RUN(tile512);
            else MANTI215_RUN(tile256);
#undef MANTI215_RUN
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
// A tiny matrix can be reduced exactly with bounded stack storage.
// No heap allocation is needed for proof and no old classifier is
// called for an admitted case. Each original B value is range checked
// before narrowing. Periods are proved by equality, never by hashing.
class TinyRight {
    Shape s_{},reduced_{};
    std::array<std::uint8_t,32> active_{};
    std::vector<std::int32_t> b_;
    // Scratch is private to construction. No partially converted
    // data can escape a rejected signed20 row.
    static bool pack_row_scalar(const I* src,std::size_t n,std::int32_t* dst){
        bool active=false;
        for(std::size_t j=0;j<n;++j){
            const I x=src[j];
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v215 tiny B range");
            dst[j]=static_cast<std::int32_t>(x);
            active|=x!=0;
        }
        return active;
    }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2"))) static bool pack_row_avx2(
        const I* src,std::size_t n,std::int32_t* dst){
        const auto low=_mm256_set1_epi64x(-(I(1)<<20)),high=_mm256_set1_epi64x(I(1)<<20);
        const auto order=_mm256_setr_epi32(0,2,4,6,0,0,0,0);
        auto bad=_mm256_setzero_si256(),nz=bad;
        std::size_t j=0;
        for(;j+4<=n;j+=4){
            const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+j));
            bad=_mm256_or_si256(bad,_mm256_or_si256(_mm256_cmpgt_epi64(low,x),_mm256_cmpgt_epi64(x,high)));
            nz=_mm256_or_si256(nz,x);
            const auto words=_mm256_permutevar8x32_epi32(x,order);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+j),_mm256_castsi256_si128(words));
        }
        if(!_mm256_testz_si256(bad,bad))throw std::range_error("v215 tiny B range");
        const bool tail=pack_row_scalar(src+j,n-j,dst+j);
        return tail||!_mm256_testz_si256(nz,nz);
    }
#endif
public:
    TinyRight(Shape s,const Values& b):s_(s){
        if(!s.m||!s.k||!s.n||s.m>32||s.k>32||s.n>32||b.size()!=s.k*s.n)
            throw std::invalid_argument("v215 tiny shape");
        std::array<std::int32_t,1024> proof;
        std::size_t count=0;
        const bool simd=available(Isa::avx2)&&s.n>=8;
        for(std::size_t k=0;k<s.k;++k){
            bool nonzero;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            if(simd)nonzero=pack_row_avx2(b.data()+k*s.n,s.n,proof.data()+count*s.n);
            else
#endif
                nonzero=pack_row_scalar(b.data()+k*s.n,s.n,proof.data()+count*s.n);
            if(nonzero)active_[count++]=static_cast<std::uint8_t>(k);
        }
        // The outer selector handles zero/singleton with SpecialRight.
        // Also defend independent direct construction.
        if(count<2)throw std::invalid_argument("v215 tiny requires >=2 active rows");
        auto period=s.n;
        for(std::size_t p:{1u,2u,4u,8u,16u}){
            if(p>=s.n||s.n%p)continue;
            bool equal=true;
            for(std::size_t k=0;k<count&&equal;++k){
                // b[j]==b[j-p] for every j>=p proves the exact period
                // by induction; compare contiguous ranges, no modulo.
                const auto* row=proof.data()+k*s.n;
                equal=std::equal(row+p,row+s.n,row);
            }
            if(equal){period=p;break;}
        }
        reduced_={s.m,count,period};
        b_.resize(count*period);
        for(std::size_t k=0;k<count;++k)
            std::copy_n(proof.data()+k*s.n,period,b_.data()+k*period);
    }
    std::size_t retained_bytes()const noexcept{
        return b_.capacity()*sizeof(std::int32_t)+sizeof(active_);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool allow_simd)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||
           matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v215 tiny workspace alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v215 tiny A shape");
        const bool simd=allow_simd&&available(Isa::avx2);
        inspect_values(a.data(),a.size(),simd); // includes eliminated A
        Stats next;
        next.route=Route::tiny_exact;next.original_a_reads=a.size();
        next.active_b_rows=reduced_.k;next.unique_columns=reduced_.n;
        next.products=std::uint64_t(reduced_.m)*reduced_.k*reduced_.n;
        next.retained_right_payload_bytes=retained_bytes();
        next.validation_avx2=simd&&a.size()>=4;
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        // A true four-column period can write its exact accumulator
        // directly to every repetition. Read the original active A
        // indices instead of constructing compact A or tiny_output.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd&&reduced_.n==4&&next.products>=128){
            w.panel_output.resize(s_.m*s_.n);
            direct4(s_,reduced_.k,active_,a,b_,w.panel_output);
            next.isa=51;next.panel_avx2=true;st=next;return;
        }
#endif
        const Values* input=&a;
        if(reduced_.k!=s_.k){
            w.compact_a.resize(reduced_.m*reduced_.k);
            for(std::size_t i=0;i<s_.m;++i)
                for(std::size_t k=0;k<reduced_.k;++k)
                    w.compact_a[i*reduced_.k+k]=a[i*s_.k+active_[k]];
            input=&w.compact_a;
        }
        w.panel_output.resize(s_.m*s_.n);
        Values* dst=&w.panel_output;
        if(reduced_.n!=s_.n){
            w.tiny_output.resize(reduced_.m*reduced_.n);
            dst=&w.tiny_output;
        }
        bool used=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd&&reduced_.n>=8&&next.products>=512){
            matrix194::wide32_avx2(reduced_,*input,b_,*dst);
            next.isa=40;next.panel_avx2=true;used=true;
        }
#endif
        if(!used){
            for(std::size_t i=0;i<reduced_.m;++i){
                auto* d=dst->data()+i*reduced_.n;
                std::fill_n(d,reduced_.n,I{0});
                for(std::size_t k=0;k<reduced_.k;++k){
                    const I x=(*input)[i*reduced_.k+k];
                    for(std::size_t j=0;j<reduced_.n;++j)
                        d[j]+=x*I(b_[k*reduced_.n+j]);
                }
            }
        }
        if(reduced_.n!=s_.n)
            for(std::size_t i=0;i<s_.m;++i)
                for(std::size_t j=0;j<s_.n;j+=reduced_.n)
                    std::copy_n(dst->data()+i*reduced_.n,reduced_.n,w.panel_output.data()+i*s_.n+j);
        st=next;
    }
private:
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // Four independent signed64 output lanes. Every product is <=2^40
    // and the complete tiny dot product has at most 32 terms.
    template<unsigned R> __attribute__((target("avx2"))) static void direct4_tile(
        Shape original,std::size_t count,const std::array<std::uint8_t,32>& active,
        const Values& a,const std::vector<std::int32_t>& b,Values& out,std::size_t i){
        __m256i sum[R];
        for(unsigned r=0;r<R;++r)sum[r]=_mm256_setzero_si256();
        for(std::size_t k=0;k<count;++k){
            const auto y=_mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b.data()+4*k)));
            const auto original_k=std::size_t(active[k]);
            for(unsigned r=0;r<R;++r){
                const auto x=_mm256_set1_epi64x(a[(i+r)*original.k+original_k]);
                sum[r]=_mm256_add_epi64(sum[r],_mm256_mul_epi32(x,y));
            }
        }
        for(unsigned r=0;r<R;++r){
            auto* dst=out.data()+(i+r)*original.n;
            for(std::size_t j=0;j<original.n;j+=4)
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),sum[r]);
        }
    }
    __attribute__((target("avx2"))) static void direct4(
        Shape s,std::size_t count,const std::array<std::uint8_t,32>& active,
        const Values& a,const std::vector<std::int32_t>& b,Values& out){
        std::size_t i=0;
        for(;i+4<=s.m;i+=4)direct4_tile<4>(s,count,active,a,b,out,i);
        for(;i+2<=s.m;i+=2)direct4_tile<2>(s,count,active,a,b,out,i);
        for(;i<s.m;++i)direct4_tile<1>(s,count,active,a,b,out,i);
    }
#endif
};
// Medium/large exact periodic B, with bounded proof storage. A failed
// candidate delegates the entire original B to the existing checked
// engines. Successful admission proves EVERY original coordinate by
// range checking the representative and comparing all repetitions.
class PeriodicRight {
    Shape s_{};
    std::size_t period_=0;
    std::vector<std::uint16_t> active_;
    std::vector<std::int32_t> b_;
    Values dense_columns_;
    PeriodicRight(Shape s,std::size_t period,const Values& b,
                  const std::array<std::uint16_t,512>& rows,std::size_t count):
        s_(s),period_(period),active_(rows.begin(),rows.begin()+count){
        // Dense support permits contiguous A loads along k. A single
        // column-major signed64 payload replaces the old signed32 row
        // payload, not a duplicate cache. Keep sparse/small routes intact.
        if(count==s.k&&s.k>=128&&s.m>=64&&s.n>=64){
            dense_columns_.resize(count*period);
            for(std::size_t j=0;j<period;++j)
                for(std::size_t k=0;k<count;++k)
                    dense_columns_[j*count+k]=b[k*s.n+j];
            return;
        }
        b_.resize(count*period);
        for(std::size_t k=0;k<count;++k)
            for(std::size_t j=0;j<period;++j)
                b_[k*period+j]=static_cast<std::int32_t>(b[std::size_t(active_[k])*s.n+j]);
    }
public:
    static std::optional<PeriodicRight> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v215 periodic B shape");
        if(s.m<32||s.k<16||s.n<32||s.n%4||!available(Isa::avx2))return std::nullopt;
        const std::size_t p=s.n%8?4:8;
        // Cheap rejection on two rows. Cannot establish a period or
        // authorize narrowing without the complete proof below.
        for(std::size_t k:{std::size_t(0),s.k-1}){
            const auto* row=b.data()+k*s.n;
            if(!std::equal(row+p,row+s.n,row))return std::nullopt;
        }
        std::array<std::uint16_t,512> rows{};
        std::size_t count=0;
        bool four=true;
        for(std::size_t k=0;k<s.k;++k){
            const auto* row=b.data()+k*s.n;
            // Inspect signed20 prefix BEFORE any cast. Equality to the
            // preceding period proves all remaining signed20 values.
            const bool nonzero=inspect_values(row,p,true);
            if(!std::equal(row+p,row+s.n,row))return std::nullopt;
            if(p==8)four&=std::equal(row+4,row+8,row);
            if(nonzero)rows[count++]=static_cast<std::uint16_t>(k);
        }
        if(count<2)return std::nullopt;
        return PeriodicRight(s,four?4:p,b,rows,count);
    }
    std::size_t retained_bytes()const noexcept{
        return active_.capacity()*sizeof(std::uint16_t)+b_.capacity()*sizeof(std::int32_t)+dense_columns_.capacity()*sizeof(I);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool allow_simd,
                       Isa dense_request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v215 periodic workspace alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v215 periodic A shape");
        const bool simd=allow_simd&&available(Isa::avx2);
        // Explicit dense request is used by independent execution tests.
        // Never execute an unsupported ISA or quietly fall back.
        if(dense_request!=Isa::automatic&&
           (!simd||dense_columns_.empty()||
            (dense_request!=Isa::avx2&&dense_request!=Isa::avx512bw)||
            !available(dense_request)))
            throw std::invalid_argument("v215 unavailable dense ISA");
        inspect_values(a.data(),a.size(),simd);
        Stats next;
        next.route=Route::periodic_exact;
        next.active_b_rows=active_.size();next.unique_columns=period_;
        next.original_a_reads=a.size();
        next.products=std::uint64_t(s_.m)*active_.size()*period_;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        next.validation_avx2=simd&&a.size()>=4;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd&&!dense_columns_.empty()){
            if(dense_request!=Isa::avx2&&available(Isa::avx512bw)){
                if(period_==4)dense512<4>(a,w.panel_output);
                else dense512<8>(a,w.panel_output);
                next.isa=55;
            }else{
                if(period_==4)dense256<4>(a,w.panel_output);
                else dense256<8>(a,w.panel_output);
                next.isa=54;
            }
            next.panel_avx2=true;st=next;return;
        }
        if(simd){
            if(period_==4)run<4>(a,w.panel_output);
            else run<8>(a,w.panel_output);
            next.isa=period_==4?52:53;
            next.panel_avx2=true;st=next;return;
        }
#endif
        for(std::size_t i=0;i<s_.m;++i){
            I acc[8]{};
            for(std::size_t k=0;k<active_.size();++k){
                const I x=a[i*s_.k+active_[k]];
                for(std::size_t j=0;j<period_;++j)acc[j]+=x*(dense_columns_.empty()?I(b_[k*period_+j]):dense_columns_[j*s_.k+k]);
            }
            for(std::size_t j=0;j<s_.n;j+=period_)
                std::copy_n(acc,period_,w.panel_output.data()+i*s_.n+j);
        }
        st=next;
    }
private:
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // Dense column-major dot: 4 or 8 original inner coordinates per
    // vector, no active-index lookup or per-k B sign extension.
    // Signed20 inputs have exact signed32 low dwords. Signed64 partial
    // sums and horizontal sums are bounded by 512*2^40 = 2^49.
    template<unsigned P> __attribute__((target("avx2"))) void dense256(
        const Values& a,Values& out)const{
        for(std::size_t i=0;i<s_.m;++i){
            __m256i sums[P];
            for(auto& z:sums)z=_mm256_setzero_si256();
            const auto* src=a.data()+i*s_.k;
            std::size_t k=0;
            for(;k+4<=s_.k;k+=4){
                const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+k));
                for(unsigned j=0;j<P;++j){
                    const auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dense_columns_.data()+j*s_.k+k));
                    sums[j]=_mm256_add_epi64(sums[j],_mm256_mul_epi32(x,y));
                }
            }
            alignas(32) I acc[P];
            for(unsigned j=0;j<P;++j){
                alignas(32) I lanes[4];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),sums[j]);
                I z=lanes[0]+lanes[1]+lanes[2]+lanes[3];
                for(std::size_t q=k;q<s_.k;++q)z+=src[q]*dense_columns_[j*s_.k+q];
                acc[j]=z;
            }
            auto* dst=out.data()+i*s_.n;
            for(std::size_t j=0;j<s_.n;j+=P)
                for(unsigned q=0;q<P;q+=4)
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j+q),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc+q)));
        }
    }
    template<unsigned P> __attribute__((target("avx512f,avx512bw"))) void dense512(
        const Values& a,Values& out)const{
        for(std::size_t i=0;i<s_.m;++i){
            __m512i sums[P];
            for(auto& z:sums)z=_mm512_setzero_si512();
            const auto* src=a.data()+i*s_.k;
            std::size_t k=0;
            for(;k+8<=s_.k;k+=8){
                const auto x=_mm512_loadu_si512(src+k);
                for(unsigned j=0;j<P;++j){
                    const auto y=_mm512_loadu_si512(dense_columns_.data()+j*s_.k+k);
                    sums[j]=_mm512_add_epi64(sums[j],_mm512_mul_epi32(x,y));
                }
            }
            alignas(64) I acc[P];
            for(unsigned j=0;j<P;++j){
                I z=_mm512_reduce_add_epi64(sums[j]);
                for(std::size_t q=k;q<s_.k;++q)z+=src[q]*dense_columns_[j*s_.k+q];
                acc[j]=z;
            }
            auto* dst=out.data()+i*s_.n;
            if constexpr(P==8){
                const auto v=_mm512_loadu_si512(acc);
                for(std::size_t j=0;j<s_.n;j+=8)_mm512_storeu_si512(dst+j,v);
            }else{
                const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc));
                const auto doubled=_mm512_broadcast_i64x4(v);
                std::size_t j=0;
                for(;j+8<=s_.n;j+=8)_mm512_storeu_si512(dst+j,doubled);
                // Period four admits widths that are not multiples of eight.
                if(j<s_.n)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),v);
            }
        }
    }
    // Signed32 inputs are proven signed20. Every i64 partial sum is
    // bounded by 512*2^40=2^49, including cancellation and extrema.
    template<unsigned P,unsigned R> __attribute__((target("avx2"))) void tile(
        const Values& a,Values& out,std::size_t i)const{
        __m256i sum[R][P/4];
        for(unsigned r=0;r<R;++r)
            for(unsigned j=0;j<P/4;++j)sum[r][j]=_mm256_setzero_si256();
        for(std::size_t k=0;k<active_.size();++k){
            __m256i y[P/4];
            for(unsigned j=0;j<P/4;++j)
                y[j]=_mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_.data()+k*P+j*4)));
            const auto orig=std::size_t(active_[k]);
            for(unsigned r=0;r<R;++r){
                const auto x=_mm256_set1_epi64x(a[(i+r)*s_.k+orig]);
                for(unsigned j=0;j<P/4;++j)sum[r][j]=_mm256_add_epi64(sum[r][j],_mm256_mul_epi32(x,y[j]));
            }
        }
        for(unsigned r=0;r<R;++r){
            auto* dst=out.data()+(i+r)*s_.n;
            for(std::size_t j=0;j<s_.n;j+=P)
                for(unsigned q=0;q<P/4;++q)
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j+q*4),sum[r][q]);
        }
    }
    template<unsigned P> __attribute__((target("avx2"))) void run(const Values& a,Values& out)const{
        std::size_t i=0;
        for(;i+4<=s_.m;i+=4)tile<P,4>(a,out,i);
        for(;i+2<=s_.m;i+=2)tile<P,2>(a,out,i);
        for(;i<s_.m;++i)tile<P,1>(a,out,i);
    }
#endif
};
class PreparedRight {
    using Engines=std::variant<NarrowRight,matrix202::PreparedRight,SpecialRight,TinyRight,PeriodicRight>;
    Shape s_{};
    Engines engine_;
    static Engines make(Shape s,const Values& b) {
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v215 B shape");
        const auto sampled=sample_activity(s,b);
        if(sampled<2){
            auto special=SpecialRight::admit(s,b);
            if(special)return Engines(std::in_place_index<2>,std::move(*special));
        }
        if(s.m<=32&&s.k<=32&&s.n<=32)
            return Engines(std::in_place_index<3>,s,b);
        auto periodic=PeriodicRight::admit(s,b);
        if(periodic)return Engines(std::in_place_index<4>,std::move(*periodic));
        auto candidate=NarrowRight::admit(s,b,sampled);
        if(candidate)return Engines(std::in_place_index<0>,std::move(*candidate));
        return Engines(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):s_(s),engine_(make(s,b)) {}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return engine_.index()==0?std::get<0>(engine_).route():engine_.index()==2?std::get<2>(engine_).route():engine_.index()==3?Route::tiny_exact:engine_.index()==4?Route::periodic_exact:Route::previous202;}
    std::size_t right_payload_bytes()const noexcept {
        return engine_.index()==0?std::get<0>(engine_).retained_bytes():engine_.index()==2?std::get<2>(engine_).retained_bytes():engine_.index()==3?std::get<3>(engine_).retained_bytes():engine_.index()==4?std::get<4>(engine_).retained_bytes():std::get<1>(engine_).right_payload_bytes();
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept {
        return (w.panel_output.capacity()+w.compact_a.capacity()+w.tiny_output.capacity())*sizeof(I)+w.fma_scratch.capacity()*sizeof(double)+w.packed_a.capacity()*sizeof(std::int32_t)+
               matrix202::PreparedRight::workspace_capacity_bytes(w.legacy);
    }
    const Values& output(const Workspace& w)const noexcept {
        return engine_.index()!=1?w.panel_output:std::get<1>(engine_).output(w.legacy);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool allow_simd=true)const {
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||&a==&w.legacy.panel_output||
           &a==&w.legacy.legacy.panel_output||&a==&w.legacy.legacy.legacy.output||
           matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v215 A aliases workspace");
        Stats next;
        if(engine_.index()==0)
            std::get<0>(engine_).multiply_into(a,w,next,allow_simd?Isa::automatic:Isa::scalar);
        else if(engine_.index()==2)
            std::get<2>(engine_).multiply_into(a,w.panel_output,next,allow_simd);
        else if(engine_.index()==3)
            std::get<3>(engine_).multiply_into(a,w,next,allow_simd);
        else if(engine_.index()==4)
            std::get<4>(engine_).multiply_into(a,w,next,allow_simd);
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
        if(engine_.index()!=1)return std::move(w.panel_output);
        return std::get<1>(engine_).output(w.legacy);
    }
};
} // namespace manti::matrix215
