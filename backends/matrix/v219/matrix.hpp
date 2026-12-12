#pragma once
#include "../v218/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace manti::matrix219 {
using matrix218::I;using matrix218::Values;using matrix218::Shape;
using matrix218::Stats;using matrix218::Workspace;using matrix218::Route;
using matrix218::Isa;using matrix218::available;
// Wide, fully active period-four B: one signed32 column-major payload.
// Reuse each B vector across two AVX2 or four AVX512 A rows. No duplicate
// prepared payload, and no change to allocation or the output contract.
class WidePeriodic {
    Shape s_{};
    std::vector<std::int32_t> b_;
    WidePeriodic(Shape s,const Values& b):s_(s),b_(4*s.k){
        for(std::size_t j=0;j<4;++j)
            for(std::size_t k=0;k<s.k;++k)b_[j*s.k+k]=static_cast<std::int32_t>(b[k*s.n+j]);
    }
public:
    static std::optional<WidePeriodic> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v219 B shape");
        if(s.m<64||s.k<128||s.n<64||s.n%4||!available(Isa::avx2))return std::nullopt;
        // This sample only selects the experiment; it cannot authorize
        // a cast or omit any coordinate. All nonselected B use V218.
        bool wide=false;
        for(std::size_t k:{std::size_t(0),s.k-1}){
            const auto* row=b.data()+k*s.n;
            for(unsigned j=0;j<4;++j)wide|=row[j]<-127||row[j]>127;
        }
        if(!wide)return std::nullopt;
        for(std::size_t k:{std::size_t(0),s.k-1}){
            const auto* row=b.data()+k*s.n;
            if(!std::equal(row+4,row+s.n,row))return std::nullopt;
        }
        for(std::size_t k=0;k<s.k;++k){
            const auto* row=b.data()+k*s.n;
            // Prefix validation plus equality proves every original B
            // value. Sparse and nonperiodic cases retain V218 fallback.
            if(!matrix215::inspect_values(row,4,true)||!std::equal(row+4,row+s.n,row))
                return std::nullopt;
        }
        return WidePeriodic(s,b);
    }
    std::size_t retained_bytes()const noexcept{return b_.capacity()*sizeof(std::int32_t);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v219 A aliases workspace");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v219 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&request!=Isa::avx512bw)||!available(request)))
            throw std::invalid_argument("v219 unavailable ISA");
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(!matrix218::biased_bound<1048576,2097152>(a.data(),a.size()))
                throw std::range_error("v219 signed20 A range");
        }else
#endif
        matrix215::inspect_values(a.data(),a.size(),false);
        Stats next;next.route=Route::periodic_exact;next.active_b_rows=s_.k;next.unique_columns=4;
        next.original_a_reads=a.size();next.products=std::uint64_t(s_.m)*s_.k*4;
        next.retained_right_payload_bytes=retained_bytes();next.validation_avx2=simd;
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(request!=Isa::avx2&&available(Isa::avx512bw)){
                std::size_t i=0;
                for(;i+4<=s_.m;i+=4)tile512<4>(a,w.panel_output,i);
                for(;i+2<=s_.m;i+=2)tile512<2>(a,w.panel_output,i);
                for(;i<s_.m;++i)tile512<1>(a,w.panel_output,i);
                next.isa=61;
            }else{
                std::size_t i=0;
                for(;i+2<=s_.m;i+=2)tile256<2>(a,w.panel_output,i);
                for(;i<s_.m;++i)tile256<1>(a,w.panel_output,i);
                next.isa=60;
            }
            next.panel_avx2=true;
            next.workspace_capacity_bytes=matrix218::PreparedRight::workspace_capacity_bytes(w);
            st=next;return;
        }
#endif
        for(std::size_t i=0;i<s_.m;++i){
            I acc[4]{};
            for(unsigned j=0;j<4;++j)
                for(std::size_t k=0;k<s_.k;++k)acc[j]+=a[i*s_.k+k]*I(b_[j*s_.k+k]);
            for(std::size_t j=0;j<s_.n;j+=4)std::copy_n(acc,4,w.panel_output.data()+i*s_.n+j);
        }
        next.workspace_capacity_bytes=matrix218::PreparedRight::workspace_capacity_bytes(w);st=next;
    }
private:
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // Every partial sum (including tails and horizontal reductions) is
    // bounded in absolute value by 512*2^40 = 2^49. Signed32 operands
    // are exact after the original signed20 proofs.
    template<unsigned R> __attribute__((target("avx2"))) void tile256(const Values& a,Values& out,std::size_t i)const{
        __m256i sums[R][4];
        for(auto& row:sums)for(auto& z:row)z=_mm256_setzero_si256();
        std::size_t k=0;
        for(;k+4<=s_.k;k+=4){
            __m256i x[R];
            for(unsigned r=0;r<R;++r)x[r]=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.data()+(i+r)*s_.k+k));
            for(unsigned j=0;j<4;++j){
                const auto y=_mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_.data()+j*s_.k+k)));
                for(unsigned r=0;r<R;++r)sums[r][j]=_mm256_add_epi64(sums[r][j],_mm256_mul_epi32(x[r],y));
            }
        }
        for(unsigned r=0;r<R;++r){
            alignas(32) I acc[4]{};
            for(unsigned j=0;j<4;++j){
                alignas(32) I lanes[4];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),sums[r][j]);
                for(I v:lanes)acc[j]+=v;
                for(std::size_t q=k;q<s_.k;++q)acc[j]+=a[(i+r)*s_.k+q]*I(b_[j*s_.k+q]);
            }
            auto* dst=out.data()+(i+r)*s_.n;
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc));
            for(std::size_t j=0;j<s_.n;j+=4)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),v);
        }
    }
    template<unsigned R> __attribute__((target("avx512f,avx512bw"))) void tile512(const Values& a,Values& out,std::size_t i)const{
        __m512i sums[R][4];
        for(auto& row:sums)for(auto& z:row)z=_mm512_setzero_si512();
        std::size_t k=0;
        for(;k+8<=s_.k;k+=8){
            __m512i x[R];
            for(unsigned r=0;r<R;++r)x[r]=_mm512_loadu_si512(a.data()+(i+r)*s_.k+k);
            for(unsigned j=0;j<4;++j){
                const auto y=_mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_.data()+j*s_.k+k)));
                for(unsigned r=0;r<R;++r)sums[r][j]=_mm512_add_epi64(sums[r][j],_mm512_mul_epi32(x[r],y));
            }
        }
        for(unsigned r=0;r<R;++r){
            alignas(32) I acc[4]{};
            for(unsigned j=0;j<4;++j){
                acc[j]=_mm512_reduce_add_epi64(sums[r][j]);
                for(std::size_t q=k;q<s_.k;++q)acc[j]+=a[(i+r)*s_.k+q]*I(b_[j*s_.k+q]);
            }
            auto* dst=out.data()+(i+r)*s_.n;
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc));
            const auto doubled=_mm512_broadcast_i64x4(v);
            std::size_t j=0;
            for(;j+8<=s_.n;j+=8)_mm512_storeu_si512(dst+j,doubled);
            if(j<s_.n)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),v);
        }
    }
#endif
};
class PreparedRight {
    using Engine=std::variant<WidePeriodic,matrix218::PreparedRight>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        auto wide=WidePeriodic::admit(s,b);
        if(wide)return Engine(std::in_place_index<0>,std::move(*wide));
        return Engine(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):engine_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return engine_.index()==0?Route::periodic_exact:std::get<1>(engine_).route();}
    std::size_t right_payload_bytes()const noexcept{return engine_.index()==0?std::get<0>(engine_).retained_bytes():std::get<1>(engine_).right_payload_bytes();}
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{return matrix218::PreparedRight::workspace_capacity_bytes(w);}
    const Values& output(const Workspace& w)const noexcept{return engine_.index()==0?w.panel_output:std::get<1>(engine_).output(w);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true)const{
        if(engine_.index()==0)std::get<0>(engine_).multiply_into(a,w,st,simd);
        else std::get<1>(engine_).multiply_into(a,w,st,simd);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==1)return std::get<1>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};
} // namespace manti::matrix219
