#pragma once
#include "../v190/matrix.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace manti::matrix191 {
using matrix190::I;
using matrix190::Values;
using matrix190::Shape;

struct Workspace {
    matrix172::PairWords packed_a;
    Values output;
};
struct Stats {
    std::size_t input_reads=0, active_b_rows=0, right_pair_words=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool cache_used=false, output_reused=false, a_pack_reused=false;
    bool zero_shortcut=false, singleton_shortcut=false;
};

// One immutable B snapshot and one cached paired AVX2 layout.
// No global mutable cache. The exact V172 paired kernel is reused
// unchanged; scalar/tail arithmetic still refers to the owned original B.
class PreparedRight {
    Shape shape_{};
    Values right_;
    matrix172::Narrow right_pairs_;
    I max_b_=0;
    std::size_t active_b_rows_=0;
    std::size_t singleton_k_=0;
    bool cached_=false;

    I validate_a(const Values& a) const {
        if(a.size()!=shape_.m*shape_.k)
            throw std::invalid_argument("v191 A shape");
        I max_a=0;
        for(I x:a){
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v191 A value");
            max_a=std::max(max_a,x<0?-x:x);
        }
        return max_a;
    }
    Stats initial_stats(const Values& a) const noexcept {
        Stats s;
        s.input_reads=a.size();
        s.active_b_rows=active_b_rows_;
        s.right_pair_words=right_pairs_.size();
        s.products=std::uint64_t(shape_.m)*shape_.k*shape_.n;
        return s;
    }
public:
    explicit PreparedRight(Shape s,const Values& b):shape_(s) {
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v191 B shape");
        right_=b;
        for(std::size_t k=0;k<s.k;++k){
            bool active=false;
            for(std::size_t j=0;j<s.n;++j){
                const I x=right_[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v191 B value");
                max_b_=std::max(max_b_,x<0?-x:x);
                active|=x!=0;
            }
            if(active){++active_b_rows_;singleton_k_=k;}
        }
        // No speculative narrowing. Every B value has been validated.
        cached_=active_b_rows_>1&&s.k>=2&&s.n>=8&&
                 std::uint64_t(s.m)*s.k*s.n>32768&&max_b_<=32767;
        if(cached_){
            const std::size_t pairs=s.k/2,stride=2*s.n;
            right_pairs_.resize(pairs*stride);
            for(std::size_t p=0;p<pairs;++p)
                for(std::size_t j=0;j<s.n;++j){
                    right_pairs_[p*stride+2*j]=
                        std::int16_t(right_[2*p*s.n+j]);
                    right_pairs_[p*stride+2*j+1]=
                        std::int16_t(right_[(2*p+1)*s.n+j]);
                }
        }
    }

    Shape shape()const noexcept{return shape_;}
    std::size_t active_b_rows()const noexcept{return active_b_rows_;}
    std::size_t packed_right_elements()const noexcept{return right_pairs_.size();}
    bool has_cached_pairs()const noexcept{return cached_;}

    // A must not alias either caller-owned workspace vector. Invalid inputs
    // leave both workspace and Stats unchanged. Allocation failure provides
    // no strong workspace guarantee, but Stats commits only on success.
    void multiply_into(const Values& a,Workspace& work,Stats& st,
                       bool allow_avx2=true)const {
        if(&a==&work.output)
            throw std::invalid_argument("v191 output aliases A");
        const I max_a=validate_a(a);
        Stats next=initial_stats(a);
        next.output_reused=work.output.capacity()>=shape_.m*shape_.n;
        if(!active_b_rows_){
            work.output.resize(shape_.m*shape_.n);
            std::fill(work.output.begin(),work.output.end(),I{0});
            next.products=0;
            next.zero_shortcut=true;
            st=next;
            return;
        }
        if(active_b_rows_==1){
            work.output.resize(shape_.m*shape_.n);
            for(std::size_t i=0;i<shape_.m;++i){
                const I x=a[i*shape_.k+singleton_k_];
                for(std::size_t j=0;j<shape_.n;++j)
                    work.output[i*shape_.n+j]=
                        x*right_[singleton_k_*shape_.n+j];
            }
            next.products=std::uint64_t(shape_.m)*shape_.n;
            next.singleton_shortcut=true;
            st=next;
            return;
        }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(cached_&&allow_avx2&&max_a<=32767&&
           matrix172::avx2_available()){
            const auto pairs=shape_.k/2;
            const I bound=2*max_a*max_b_;
            const std::size_t budget=bound?
                std::min(pairs,std::size_t(INT32_MAX/bound)):pairs;
            if(!budget)
                throw std::logic_error("v191 pair bound");
            next.a_pack_reused=work.packed_a.capacity()>=shape_.m*pairs;
            work.packed_a.resize(shape_.m*pairs);
            // Direct packing from the validated caller A; no A copy.
            for(std::size_t i=0;i<shape_.m;++i)
                for(std::size_t p=0;p<pairs;++p)
                    work.packed_a[i*pairs+p]=
                        std::int32_t(a[i*shape_.k+2*p+1])*65536+
                        std::uint16_t(a[i*shape_.k+2*p]);
            work.output.resize(shape_.m*shape_.n);
            if(budget==pairs&&shape_.m>=4&&shape_.n>=128){
                std::size_t i=0;
                for(;i+4<=shape_.m;i+=4)
                    matrix172::paired_rows<4,true>(shape_,a,right_,
                      work.packed_a,right_pairs_,work.output,i,pairs);
                for(;i+2<=shape_.m;i+=2)
                    matrix172::paired_rows<2,true>(shape_,a,right_,
                      work.packed_a,right_pairs_,work.output,i,pairs);
                for(;i<shape_.m;++i)
                    matrix172::paired_rows<1,true>(shape_,a,right_,
                      work.packed_a,right_pairs_,work.output,i,pairs);
                next.isa=12;
            }else{
                if(budget==pairs)
                    matrix172::paired_kernel<true,true>(shape_,a,right_,
                      work.packed_a,right_pairs_,work.output,budget);
                else
                    matrix172::paired_kernel<true,false>(shape_,a,right_,
                      work.packed_a,right_pairs_,work.output,budget);
                next.isa=11;
            }
            next.cache_used=true;
            st=next;
            return;
        }
#endif
        // The trusted dense kernel retains exact bounds and scalar/ISA
        // fallback, including arbitrary signed20 magnitudes.
        unsigned isa=0;
        auto output=matrix176::dense(shape_,a,right_,{max_a,max_b_},
                                      allow_avx2,isa);
        work.output=std::move(output);
        next.isa=isa;
        next.output_reused=false;
        st=next;
    }

    Values multiply(const Values& a,Stats& st,bool allow_avx2=true)const {
        Workspace work;
        multiply_into(a,work,st,allow_avx2);
        return std::move(work.output);
    }
};
} // namespace manti::matrix191
