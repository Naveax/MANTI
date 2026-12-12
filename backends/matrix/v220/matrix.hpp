#pragma once
#include "../v219/matrix.hpp"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace manti::matrix220 {
using matrix219::I;using matrix219::Values;using matrix219::Shape;
using matrix219::Stats;using matrix219::Workspace;using matrix219::Route;
using matrix219::Isa;using matrix219::available;
class PrefixPeriodic {
    Shape s_{};
    std::size_t active_=0,p_=4;
    std::vector<std::int16_t> b_;
    PrefixPeriodic(Shape s,std::size_t active,const Values& b):s_(s),active_(active),b_(active*4){
        for(std::size_t j=0;j<4;++j)
            for(std::size_t k=0;k<active_;++k)b_[j*active_+k]=static_cast<std::int16_t>(b[k*s.n+j]);
    }
public:
    static std::optional<PrefixPeriodic> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v220 B shape");
        if(s.m<64||s.k<64||s.n<64||s.n%4||!available(Isa::avx2))return std::nullopt;
        // Reject dense and obvious nonperiodic cases before full proof.
        // Endpoint samples never authorize any narrowing or omission.
        const auto* last=b.data()+(s.k-1)*s.n;
        for(unsigned j=0;j<4;++j)if(last[j]!=0)return std::nullopt;
        if(!std::equal(b.data()+4,b.data()+s.n,b.data()))return std::nullopt;
        std::size_t active=0;
        bool suffix=false;
        for(std::size_t k=0;k<s.k;++k){
            const auto* row=b.data()+k*s.n;
            bool nonzero=false;
            for(unsigned j=0;j<4;++j){
                if(row[j]<-127||row[j]>127)return std::nullopt;
                nonzero|=row[j]!=0;
            }
            // Exact proof over ALL original coordinates, including
            // eliminated suffix rows. Zero rows must form one suffix.
            if(!std::equal(row+4,row+s.n,row))return std::nullopt;
            if(nonzero){
                if(suffix)return std::nullopt;
                ++active;
            }else suffix=true;
        }
        if(active<16||active>=s.k)return std::nullopt;
        return PrefixPeriodic(s,active,b);
    }
    std::size_t retained_bytes()const noexcept{return b_.capacity()*sizeof(std::int16_t);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v220 A aliases workspace");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v220 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&request!=Isa::avx512bw)||!available(request)))
            throw std::invalid_argument("v220 unavailable ISA");
        // This proof checks all original signed20 coordinates before any
        // output mutation. +32768 is wide; -32768 is representable.
        const bool narrow=matrix218::validate_narrow(a.data(),a.size(),simd);
        Stats next;
        next.route=Route::periodic_exact;next.active_b_rows=active_;next.unique_columns=p_;
        next.original_a_reads=a.size();next.products=std::uint64_t(s_.m)*active_*p_;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        next.validation_avx2=simd;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(request!=Isa::avx2&&available(Isa::avx512bw)){
                dot512<4>(a,w.panel_output,narrow);
                next.isa=narrow?63:65;
            }else{
                dot256<4>(a,w.panel_output,narrow);
                next.isa=narrow?62:64;
            }
            next.panel_avx2=true;st=next;return;
        }
#endif
        for(std::size_t i=0;i<s_.m;++i){
            I acc[8]{};
            for(std::size_t j=0;j<p_;++j)
                for(std::size_t k=0;k<active_;++k)acc[j]+=a[i*s_.k+k]*I(b_[j*active_+k]);
            for(std::size_t j=0;j<s_.n;j+=p_)std::copy_n(acc,p_,w.panel_output.data()+i*s_.n+j);
        }
        st=next;
    }
private:
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // For each A row, pack once and reuse it across four/eight B columns.
    // |B|<=127, |A|<=32768: every partial sum and reduction is bounded
    // by 512*32768*127=2130706432 < INT32_MAX; even two-product MADD
    // cannot overflow. No saturation is used for the arithmetic.
    template<unsigned P> __attribute__((target("avx2"))) void dot256(const Values& a,Values& out,bool narrow)const{
        for(std::size_t i=0;i<s_.m;++i){
            const auto* src=a.data()+i*s_.k;
            alignas(32) I acc[P]{};
            std::size_t k=0;
            if(narrow){
                alignas(32) std::int16_t packed[512];
                for(std::size_t q=0;q<active_;++q)packed[q]=static_cast<std::int16_t>(src[q]);
                __m256i sums[P];for(auto& z:sums)z=_mm256_setzero_si256();
                for(;k+16<=active_;k+=16){
                    const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed+k));
                    for(unsigned j=0;j<P;++j){
                        const auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_.data()+j*active_+k));
                        sums[j]=_mm256_add_epi32(sums[j],_mm256_madd_epi16(x,y));
                    }
                }
                for(unsigned j=0;j<P;++j){
                    alignas(32) std::int32_t lanes[8];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),sums[j]);
                    for(auto x:lanes)acc[j]+=I(x);
                }
            }else{
                __m256i sums[P];for(auto& z:sums)z=_mm256_setzero_si256();
                for(;k+4<=active_;k+=4){
                    const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+k));
                    for(unsigned j=0;j<P;++j){
                        const auto y=_mm256_cvtepi16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b_.data()+j*active_+k)));
                        sums[j]=_mm256_add_epi64(sums[j],_mm256_mul_epi32(x,y));
                    }
                }
                for(unsigned j=0;j<P;++j){
                    alignas(32) I lanes[4];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),sums[j]);
                    for(auto x:lanes)acc[j]+=x;
                }
            }
            for(unsigned j=0;j<P;++j)
                for(std::size_t q=k;q<active_;++q)acc[j]+=src[q]*I(b_[j*active_+q]);
            auto* dst=out.data()+i*s_.n;
            for(std::size_t j=0;j<s_.n;j+=P)
                for(unsigned q=0;q<P;q+=4)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j+q),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc+q)));
        }
    }
    template<unsigned P> __attribute__((target("avx512f,avx512bw"))) void dot512(const Values& a,Values& out,bool narrow)const{
        for(std::size_t i=0;i<s_.m;++i){
            const auto* src=a.data()+i*s_.k;
            alignas(64) I acc[P]{};
            std::size_t k=0;
            if(narrow){
                alignas(64) std::int16_t packed[512];
                for(std::size_t q=0;q<active_;++q)packed[q]=static_cast<std::int16_t>(src[q]);
                __m512i sums[P];for(auto& z:sums)z=_mm512_setzero_si512();
                for(;k+32<=active_;k+=32){
                    const auto x=_mm512_loadu_si512(packed+k);
                    for(unsigned j=0;j<P;++j){
                        const auto y=_mm512_loadu_si512(b_.data()+j*active_+k);
                        sums[j]=_mm512_add_epi32(sums[j],_mm512_madd_epi16(x,y));
                    }
                }
                for(unsigned j=0;j<P;++j)acc[j]=I(_mm512_reduce_add_epi32(sums[j]));
            }else{
                __m512i sums[P];for(auto& z:sums)z=_mm512_setzero_si512();
                for(;k+8<=active_;k+=8){
                    const auto x=_mm512_loadu_si512(src+k);
                    for(unsigned j=0;j<P;++j){
                        const auto y=_mm512_cvtepi16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_.data()+j*active_+k)));
                        sums[j]=_mm512_add_epi64(sums[j],_mm512_mul_epi32(x,y));
                    }
                }
                for(unsigned j=0;j<P;++j)acc[j]=_mm512_reduce_add_epi64(sums[j]);
            }
            for(unsigned j=0;j<P;++j)
                for(std::size_t q=k;q<active_;++q)acc[j]+=src[q]*I(b_[j*active_+q]);
            auto* dst=out.data()+i*s_.n;
            if constexpr(P==8){
                const auto v=_mm512_loadu_si512(acc);
                for(std::size_t j=0;j<s_.n;j+=8)_mm512_storeu_si512(dst+j,v);
            }else{
                const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc));
                const auto doubled=_mm512_broadcast_i64x4(v);
                std::size_t j=0;
                for(;j+8<=s_.n;j+=8)_mm512_storeu_si512(dst+j,doubled);
                if(j<s_.n)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),v);
            }
        }
    }
#endif
};
// Delegate to V219's actual implementation
// for all workloads outside the newly proven sparse prefix periodic domain.
class PreparedRight {
    using Engine=std::variant<PrefixPeriodic,matrix219::PreparedRight>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        auto narrow=PrefixPeriodic::admit(s,b);
        if(narrow)return Engine(std::in_place_index<0>,std::move(*narrow));
        return Engine(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):engine_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return engine_.index()==0?Route::periodic_exact:std::get<1>(engine_).route();}
    std::size_t right_payload_bytes()const noexcept{return engine_.index()==0?std::get<0>(engine_).retained_bytes():std::get<1>(engine_).right_payload_bytes();}
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{return matrix219::PreparedRight::workspace_capacity_bytes(w);}
    const Values& output(const Workspace& w)const noexcept{return engine_.index()==0?w.panel_output:std::get<1>(engine_).output(w);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true)const{
        if(engine_.index()==0){std::get<0>(engine_).multiply_into(a,w,st,simd);st.workspace_capacity_bytes=workspace_capacity_bytes(w);}
        else std::get<1>(engine_).multiply_into(a,w,st,simd);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==1)return std::get<1>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};
} // namespace manti::matrix220
