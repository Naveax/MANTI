#pragma once
#include "../v192/matrix.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace manti::matrix193 {
using matrix192::I;
using matrix192::Values;
using matrix192::Shape;

struct Workspace {
    Values output;
};
struct Stats {
    std::size_t input_reads=0, active_b_rows=0;
    std::size_t retained_right_bytes=0, stack_pair_words=0;
    std::size_t output_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool cache_used=false, output_reused=false;
    bool all_zero=false, singleton=false, no_a_heap_packing=true;
};

// AVX2 execution is compiled only for x86 GNU/Clang. The code path may be
// selected only after runtime CPU feature detection.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
template<unsigned R,bool Single>
__attribute__((target("avx2")))
inline void pair_tile(Shape s,const Values& a,const Values& b,
                      const matrix172::Narrow& bp,Values& out,
                      std::size_t i,std::size_t budget){
    static_assert(R>=1 && R<=4,"tile rows");
    const auto pairs=s.k/2,stride=2*s.n;
    // 4 rows * 256 pairs, at most 4 KiB on stack. Only the R*pairs\n    // words actually read are initialized; avoid clearing unused lanes.
    std::array<std::int32_t,4*256> packed;
    for(unsigned row=0;row<R;++row)
        for(std::size_t p=0;p<pairs;++p)
            packed[row*pairs+p]=
                std::int32_t(a[(i+row)*s.k+2*p+1])*65536+
                std::uint16_t(a[(i+row)*s.k+2*p]);
    std::size_t j=0;
    for(;j+8<=s.n;j+=8){
        __m256i lo[R],hi[R];
        for(unsigned row=0;row<R;++row){
            lo[row]=_mm256_setzero_si256();
            hi[row]=_mm256_setzero_si256();
        }
        for(std::size_t p=0;p<pairs;){
            const std::size_t end=Single?pairs:std::min(p+budget,pairs);
            __m256i accum[R];
            for(unsigned row=0;row<R;++row)
                accum[row]=_mm256_setzero_si256();
            for(;p<end;++p){
                const auto y=_mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                        bp.data()+p*stride+2*j));
                for(unsigned row=0;row<R;++row){
                    const auto x=_mm256_set1_epi32(
                        packed[row*pairs+p]);
                    accum[row]=_mm256_add_epi32(
                        accum[row],_mm256_madd_epi16(x,y));
                }
            }
            for(unsigned row=0;row<R;++row){
                const auto low=_mm256_cvtepi32_epi64(
                    _mm256_castsi256_si128(accum[row]));
                const auto high=_mm256_cvtepi32_epi64(
                    _mm256_extracti128_si256(accum[row],1));
                if constexpr(Single){
                    lo[row]=low;
                    hi[row]=high;
                }else{
                    lo[row]=_mm256_add_epi64(lo[row],low);
                    hi[row]=_mm256_add_epi64(hi[row],high);
                }
            }
        }
        for(unsigned row=0;row<R;++row){
            auto* dst=out.data()+(i+row)*s.n+j;
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst),lo[row]);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst+4),hi[row]);
            if(s.k%2)for(std::size_t t=0;t<8;++t)
                dst[t]+=a[(i+row)*s.k+s.k-1]*
                        b[(s.k-1)*s.n+j+t];
        }
    }
    for(;j<s.n;++j)
        for(unsigned row=0;row<R;++row){
            I sum=0;
            for(std::size_t k=0;k<s.k;++k)
                sum+=a[(i+row)*s.k+k]*b[k*s.n+j];
            out[(i+row)*s.n+j]=sum;
        }
}
template<bool Single>
__attribute__((target("avx2")))
inline void paired_stack_kernel(Shape s,const Values& a,const Values& b,
                                const matrix172::Narrow& bp,
                                Values& out,std::size_t budget){
    std::size_t i=0;
    if(s.n>=128){
        for(;i+4<=s.m;i+=4)
            pair_tile<4,Single>(s,a,b,bp,out,i,budget);
    }
    for(;i+2<=s.m;i+=2)
        pair_tile<2,Single>(s,a,b,bp,out,i,budget);
    for(;i<s.m;++i)
        pair_tile<1,Single>(s,a,b,bp,out,i,budget);
}
#endif

class PreparedRight {
    Shape shape_{};
    Values right_;
    matrix172::Narrow paired_right_;
    I max_b_=0;
    std::size_t active_rows_=0, singleton_k_=0;
    bool eligible_=false;

    I check_a(const Values& a) const {
        if(a.size()!=shape_.m*shape_.k)
            throw std::invalid_argument("v193 A shape");
        I max_a=0;
        for(const I x:a){
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v193 A range");
            max_a=std::max(max_a,x<0?-x:x);
        }
        return max_a;
    }
public:
    explicit PreparedRight(Shape s,const Values& b):shape_(s){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v193 B shape");
        // The prepared right operand is a true immutable snapshot.
        right_=b;
        for(std::size_t k=0;k<s.k;++k){
            bool active=false;
            for(std::size_t j=0;j<s.n;++j){
                const I x=right_[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v193 B range");
                max_b_=std::max(max_b_,x<0?-x:x);
                active|=x!=0;
            }
            if(active){++active_rows_;singleton_k_=k;}
        }
        eligible_=active_rows_>1 && s.k>=2 && s.n>=8 &&
            std::uint64_t(s.m)*s.k*s.n>32768 && max_b_<=32767;
        if(eligible_){
            const auto pairs=s.k/2,stride=2*s.n;
            paired_right_.resize(pairs*stride);
            for(std::size_t p=0;p<pairs;++p)
                for(std::size_t j=0;j<s.n;++j){
                    paired_right_[p*stride+2*j]=
                        std::int16_t(right_[2*p*s.n+j]);
                    paired_right_[p*stride+2*j+1]=
                        std::int16_t(right_[(2*p+1)*s.n+j]);
                }
        }
    }
    Shape shape()const noexcept{return shape_;}
    std::size_t active_b_rows()const noexcept{return active_rows_;}
    bool has_paired_cache()const noexcept{return eligible_;}
    std::size_t retained_right_bytes()const noexcept{
        return right_.capacity()*sizeof(I)+
               paired_right_.capacity()*sizeof(std::int16_t);
    }

    // One scan of A validates all coordinates BEFORE touching caller
    // workspace. No heap-sized packed-A scratch buffer is ever used.
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const {
        if(&a==&w.output)
            throw std::invalid_argument("v193 A aliases output");
        const I max_a=check_a(a);
        Stats next;
        next.input_reads=a.size();
        next.active_b_rows=active_rows_;
        next.retained_right_bytes=retained_right_bytes();
        next.products=std::uint64_t(shape_.m)*shape_.k*shape_.n;
        next.output_reused=w.output.capacity()>=shape_.m*shape_.n;
        w.output.resize(shape_.m*shape_.n);
        if(!active_rows_){
            std::fill(w.output.begin(),w.output.end(),I{0});
            next.products=0;
            next.all_zero=true;
        }else if(active_rows_==1){
            for(std::size_t i=0;i<shape_.m;++i){
                const I x=a[i*shape_.k+singleton_k_];
                for(std::size_t j=0;j<shape_.n;++j)
                    w.output[i*shape_.n+j]=
                        x*right_[singleton_k_*shape_.n+j];
            }
            next.products=std::uint64_t(shape_.m)*shape_.n;
            next.singleton=true;
        }else{
            bool simd=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            if(allow_avx2&&eligible_&&max_a<=32767&&
               matrix172::avx2_available()){
                const auto pairs=shape_.k/2;
                const I bound=2*max_a*max_b_;
                const auto budget=bound?
                    std::min(pairs,std::size_t(INT32_MAX/bound)):pairs;
                if(!budget)throw std::logic_error("v193 pair bound");
                if(budget==pairs)
                    paired_stack_kernel<true>(
                        shape_,a,right_,paired_right_,w.output,budget);
                else
                    paired_stack_kernel<false>(
                        shape_,a,right_,paired_right_,w.output,budget);
                next.stack_pair_words=(shape_.n>=128?4u:2u)*pairs;
                next.cache_used=true;
                next.isa=shape_.n>=128?13u:14u;
                simd=true;
            }
#endif
            if(!simd){
                std::fill(w.output.begin(),w.output.end(),I{0});
                // A and the immutable private B cannot share storage with
                // output. Restrict local pointers to enable loop vectorizing
                // without the conservative vector-object alias checks.
#if defined(__GNUC__) || defined(__clang__)
                const I* __restrict__ lhs=a.data();
                const I* __restrict__ rhs=right_.data();
                I* __restrict__ dst=w.output.data();
#else
                const I* lhs=a.data();
                const I* rhs=right_.data();
                I* dst=w.output.data();
#endif
                for(std::size_t i=0;i<shape_.m;++i)
                    for(std::size_t k=0;k<shape_.k;++k){
                        const I x=lhs[i*shape_.k+k];
                        for(std::size_t j=0;j<shape_.n;++j)
                            dst[i*shape_.n+j]+=
                                x*rhs[k*shape_.n+j];
                    }
            }
        }
        next.output_capacity_bytes=w.output.capacity()*sizeof(I);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,
                    bool allow_avx2=true)const{
        Workspace w;
        multiply_into(a,w,st,allow_avx2);
        return std::move(w.output);
    }
};
} // namespace manti::matrix193
