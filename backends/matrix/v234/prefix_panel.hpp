#pragma once
#include "../v233/matrix.hpp"
#include <cstring>
namespace manti::matrix234prefix {
using matrix231::I;using matrix231::Values;using matrix231::Shape;
using matrix231::Stats;using matrix231::Workspace;using matrix231::Route;
using matrix231::Isa;using matrix231::available;
class PrefixPanel {
    Shape s_{};
    std::size_t active_=0,pairs_=0;
    std::vector<std::int32_t> b_;
    bool row_packed_=false;
    PrefixPanel(Shape s,std::size_t active,const Values& b):s_(s),active_(active),pairs_((active+1)/2),b_(pairs_*s.n){
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        // admit has already proven the original signed range, shape,
        // contiguous active prefix and every omitted zero coordinate.
        if(s.n>=128&&s.n<=256&&s.n%64==0&&active>=64&&available(Isa::avx2)){
            pack_b_rows(b,b_,s.n,active);
            row_packed_=true;
            return;
        }
#endif
        for(std::size_t j=0;j<s_.n;j+=16)
            for(std::size_t p=0;p<pairs_;++p)
                for(unsigned l=0;l<16;++l){
                    const I lo=b[(2*p)*s_.n+j+l];
                    const I hi=2*p+1<active_?b[(2*p+1)*s_.n+j+l]:0;
                    b_[(j/16)*pairs_*16+p*16+l]=matrix215::word(lo,hi);
                }
    }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // Read each row pair contiguously, preserve the original panel-major
    // packed word indexing. All narrow operations follow the full proof.
    // An absent odd row is explicitly zero, never read out of bounds.
    __attribute__((target("avx2"),noinline)) static void pack_b_rows(
        const Values& b,std::vector<std::int32_t>& out,std::size_t n,std::size_t active){
        const std::size_t pairs=(active+1)/2;
        const auto mask=_mm_set1_epi32(65535);
        for(std::size_t p=0;p<pairs;++p){
            const I* lo=b.data()+2*p*n;
            const I* hi=2*p+1<active?lo+n:nullptr;
            for(std::size_t j=0;j<n;j+=16){
                auto* dst=out.data()+j*pairs+p*16;
                for(unsigned k=0;k<16;k+=4){
                    auto a=_mm_and_si128(low4(lo+j+k),mask);
                    auto c=hi?_mm_slli_epi32(low4(hi+j+k),16):_mm_setzero_si128();
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+k),_mm_or_si128(a,c));
                }
            }
        }
    }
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

    // Single read of all original coordinates on the narrow path.
    // x+32768 modulo 2^64 belongs to [0,65535] iff x is signed16.
    // The OR reduction has no high bits iff every biased lane is valid.
    // A private bounded stack buffer is never published before full proof.
    __attribute__((target("avx512f,avx512bw"),noinline)) bool validate_pack512(
        const Values& a,std::vector<std::int32_t>& dst) const {
        alignas(64) std::int32_t scratch[512*192];
        const auto bias=_mm512_set1_epi64(32768),mask=_mm512_set1_epi64(-65536);
        auto v0=_mm512_setzero_si512(),v1=v0;
        for(std::size_t i=0;i<s_.m;++i){
            const auto* p=a.data()+i*s_.k;
            auto* d=scratch+i*pairs_;
            std::size_t j=0;
            for(;j+16<=active_;j+=16){
                auto x=_mm512_loadu_si512(p+j),y=_mm512_loadu_si512(p+j+8);
                v0=_mm512_or_si512(v0,_mm512_add_epi64(x,bias));
                v1=_mm512_or_si512(v1,_mm512_add_epi64(y,bias));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d+j/2),_mm512_cvtepi64_epi16(x));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d+j/2+4),_mm512_cvtepi64_epi16(y));
            }
            for(;j<active_;j+=8){
                auto x=_mm512_loadu_si512(p+j);
                v0=_mm512_or_si512(v0,_mm512_add_epi64(x,bias));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d+j/2),_mm512_cvtepi64_epi16(x));
            }
            // Every eliminated suffix coordinate still participates in proof.
            for(;j+16<=s_.k;j+=16){
                auto x=_mm512_loadu_si512(p+j),y=_mm512_loadu_si512(p+j+8);
                v0=_mm512_or_si512(v0,_mm512_add_epi64(x,bias));
                v1=_mm512_or_si512(v1,_mm512_add_epi64(y,bias));
            }
            for(;j<s_.k;j+=8)
                v0=_mm512_or_si512(v0,_mm512_add_epi64(_mm512_loadu_si512(p+j),bias));
        }
        if(_mm512_test_epi64_mask(_mm512_or_si512(v0,v1),mask)!=0){
            // A wide-but-valid input must take the previous exact signed64 path.
            // No workspace, output, receipt or pointer has been changed yet.
            if(!matrix218::biased_bound<1048576,2097152>(a.data(),a.size()))
                throw std::range_error("v234 signed20 A range");
            return false;
        }
        dst.resize(s_.m*pairs_);
        std::memcpy(dst.data(),scratch,dst.size()*sizeof(std::int32_t));
        return true;
    }
    // Only used for the full signed32 budget proven by admit and A validation.
    // Even and odd pair subsets and their sum are bounded by
    // 512 * 32768 * 127 = 2130706432 < INT32_MAX.
    template<unsigned R> __attribute__((target("avx512f,avx512bw,avx512vnni"))) static void dual_tile(
        Shape s,const std::vector<std::int32_t>& a,const std::vector<std::int32_t>& b,
        Values& out,std::size_t pairs,std::size_t i){
        for(std::size_t j=0;j<s.n;j+=16){
            const auto* rhs=b.data()+j*pairs;
            __m512i even[R],odd[R];
            for(unsigned row=0;row<R;++row)even[row]=odd[row]=_mm512_setzero_si512();
            std::size_t p=0;
            for(;p+1<pairs;p+=2){
                auto y=_mm512_loadu_si512(rhs+p*16),z=_mm512_loadu_si512(rhs+(p+1)*16);
                for(unsigned row=0;row<R;++row){
                    even[row]=_mm512_dpwssd_epi32(even[row],_mm512_set1_epi32(a[(i+row)*pairs+p]),y);
                    odd[row]=_mm512_dpwssd_epi32(odd[row],_mm512_set1_epi32(a[(i+row)*pairs+p+1]),z);
                }
            }
            if(p<pairs){
                auto y=_mm512_loadu_si512(rhs+p*16);
                for(unsigned row=0;row<R;++row)even[row]=_mm512_dpwssd_epi32(even[row],_mm512_set1_epi32(a[(i+row)*pairs+p]),y);
            }
            for(unsigned row=0;row<R;++row){
                auto sum=_mm512_add_epi32(even[row],odd[row]);
                auto* dst=out.data()+(i+row)*s.n+j;
                _mm512_storeu_si512(dst,_mm512_cvtepi32_epi64(_mm512_castsi512_si256(sum)));
                _mm512_storeu_si512(dst+8,_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(sum,1)));
            }
        }
    }
#endif
public:
    static std::optional<PrefixPanel> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v234 B shape");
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
    bool row_packed()const noexcept{return row_packed_;}
    bool dual_eligible()const noexcept{return s_.m>=256&&s_.n>=256&&pairs_>=48;}
    bool fusion_eligible()const noexcept{
        return s_.m>=256&&s_.k>=256&&s_.k%8==0&&active_>=128&&active_<=384&&active_%8==0;
    }
    // Returns true only when the transactional packed path actually executed.
    bool multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v234 alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v234 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&request!=Isa::avx512bw&&request!=Isa::avx512vnni)||!available(request)))
            throw std::invalid_argument("v234 unavailable ISA");
        // Validate even eliminated A suffix coordinates. Full signed16
        // proof implies signed20. B<=127 makes every signed32 lane safe:
        // 512*32768*127=2130706432 < INT32_MAX.
        bool narrow=false,packed_by_fusion=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd&&request!=Isa::avx2&&fusion_eligible()&&available(Isa::avx512bw)){
            narrow=validate_pack512(a,w.packed_a);
            packed_by_fusion=narrow;
        }else
#endif
            narrow=matrix218::validate_narrow(a.data(),a.size(),simd);
        Stats next;next.route=Route::integer_panel;next.exact_panel=true;
        next.active_b_rows=active_;next.original_a_reads=a.size();
        next.products=std::uint64_t(s_.m)*active_*s_.n;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        next.validation_avx2=simd;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd&&narrow){
            if(!packed_by_fusion){w.packed_a.resize(s_.m*pairs_);pack(a,w.packed_a);}
            const auto isa=request==Isa::automatic?matrix215::preferred():request;
            // Full budget needs no chunking; reuse existing exact tiles.
            next.pair_budget_used=pairs_;
#define MANTI234_RUN(TILE) do { \
    std::size_t i=0; \
    for(;i+4<=s_.m;i+=4)matrix215::TILE<4>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i+2<=s_.m;i+=2)matrix215::TILE<2>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i<s_.m;++i)matrix215::TILE<1>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
} while(false)
            if(isa==Isa::avx512vnni&&dual_eligible()){
                std::size_t i=0;
                for(;i+4<=s_.m;i+=4)dual_tile<4>(s_,w.packed_a,b_,w.panel_output,pairs_,i);
                for(;i+2<=s_.m;i+=2)dual_tile<2>(s_,w.packed_a,b_,w.panel_output,pairs_,i);
                for(;i<s_.m;++i)dual_tile<1>(s_,w.packed_a,b_,w.panel_output,pairs_,i);
                next.isa=75;
            }else if(isa==Isa::avx512vnni){MANTI234_RUN(tilevnni);next.isa=74;}
            else if(isa==Isa::avx512bw){MANTI234_RUN(tile512);next.isa=73;}
            else{MANTI234_RUN(tile256);next.isa=72;}
#undef MANTI234_RUN
            next.panel_avx2=true;
            next.workspace_capacity_bytes=matrix215::PreparedRight::workspace_capacity_bytes(w);
            st=next;return packed_by_fusion;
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
        next.workspace_capacity_bytes=matrix215::PreparedRight::workspace_capacity_bytes(w);st=next;return false;
    }
};


} // namespace manti::matrix234prefix
