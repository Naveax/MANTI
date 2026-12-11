#pragma once
#include "../v189/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace manti::matrix190 {
using matrix189::I;
using matrix189::Values;
using matrix189::Shape;

struct Workspace {
    Values compact;
    Values output;
};
struct Stats {
    std::size_t active_k=0, unique_columns=0, stored_elements=0;
    std::size_t a_reads=0, reconstructed_elements=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool support_elided=false, columns_elided=false, reused_output=false;
    bool scalar_workspace=false;
};

// B is owned and validated once. Only rows of B proven identically zero are
// eliminated. Distinct columns are merged only after full exact comparison.
class PreparedRight {
    Shape shape_{};
    std::array<std::uint16_t,512> inner_{};
    std::size_t active_=0;
    matrix178::Axis axis_;
    Values packed_b_;
    I max_b_=0;
    bool support_elided_=false, columns_elided_=false;

    I validate_a(const Values& a)const {
        if(a.size()!=shape_.m*shape_.k)
            throw std::invalid_argument("v190 A shape");
        I max_a=0;
        for(I x:a) {
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v190 A value");
            max_a=std::max(max_a,x<0?-x:x);
        }
        return max_a;
    }
    Stats initial_stats(const Values& a)const noexcept {
        Stats st;
        st.active_k=active_;
        st.unique_columns=axis_.size;
        st.stored_elements=packed_b_.size();
        st.a_reads=a.size();
        st.products=std::uint64_t(shape_.m)*active_*axis_.size;
        st.support_elided=support_elided_;
        st.columns_elided=columns_elided_;
        return st;
    }
public:
    explicit PreparedRight(Shape s,const Values& b,bool force_collision=false):shape_(s) {
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v190 B shape");
        std::array<std::uint16_t,512> nonzero{};
        std::size_t count=0;
        for(std::size_t k=0;k<s.k;++k){
            bool nonzero_row=false;
            for(std::size_t j=0;j<s.n;++j){
                I x=b[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v190 B value");
                max_b_=std::max(max_b_,x<0?-x:x);
                nonzero_row|=(x!=0);
            }
            if(nonzero_row)nonzero[count++]=std::uint16_t(k);
        }
        // The adaptive gate is a performance decision, never a proof.
        support_elided_=count<s.k&&std::uint64_t(count)*8<=std::uint64_t(s.k)*7;
        active_=support_elided_?count:s.k;
        if(support_elided_)
            std::copy_n(nonzero.begin(),active_,inner_.begin());
        else for(std::size_t k=0;k<active_;++k)inner_[k]=std::uint16_t(k);
        if(!active_) {
            // B is identically zero. No zero-width hashing or multiplication.
            axis_.size=1;
            axis_.reps[0]=0;
            columns_elided_=s.n>1;
            return;
        }
        axis_=matrix178::refined_axis(s.n,active_,
            [&](std::size_t j,std::size_t t){
                return b[std::size_t(inner_[t])*s.n+j];
            },force_collision);
        columns_elided_=axis_.size<s.n &&
                 std::uint64_t(axis_.size)*8<=std::uint64_t(s.n)*7;
        if(!columns_elided_)
            static_cast<matrix176::Axis&>(axis_)=matrix176::identity(s.n);
        packed_b_.resize(active_*axis_.size);
        for(std::size_t t=0;t<active_;++t)
            for(std::size_t j=0;j<axis_.size;++j)
                packed_b_[t*axis_.size+j]=b[std::size_t(inner_[t])*s.n+axis_.reps[j]];
    }

    Shape shape()const noexcept{return shape_;}
    std::size_t active_rows()const noexcept{return active_;}
    std::size_t unique_columns()const noexcept{return axis_.size;}
    std::size_t stored_elements()const noexcept{return packed_b_.size();}
    bool support_elided()const noexcept{return support_elided_;}
    bool columns_elided()const noexcept{return columns_elided_;}

    Values multiply(const Values& a,Stats& stats,bool allow_avx2=true)const {
        const I max_a=validate_a(a);
        Stats next=initial_stats(a);
        if(!active_){
            Values out(shape_.m*shape_.n);
            next.reconstructed_elements=out.size();
            stats=next;
            return out;
        }
        Values compact_a;
        const Values* left=&a;
        if(support_elided_){
            compact_a.resize(shape_.m*active_);
            for(std::size_t i=0;i<shape_.m;++i)
                for(std::size_t t=0;t<active_;++t)
                    compact_a[i*active_+t]=a[i*shape_.k+inner_[t]];
            left=&compact_a;
        }
        Shape packed_shape{shape_.m,active_,axis_.size};
        auto result=matrix176::dense(packed_shape,*left,packed_b_,
                                     {max_a,max_b_},allow_avx2,next.isa);
        if(!columns_elided_){stats=next;return result;}
        Values expanded(shape_.m*shape_.n);
        for(std::size_t i=0;i<shape_.m;++i)
            for(std::size_t j=0;j<shape_.n;++j)
                expanded[i*shape_.n+j]=result[i*axis_.size+axis_.ids[j]];
        next.reconstructed_elements=expanded.size();
        stats=next;
        return expanded;
    }

    // Caller-owned scalar workspace. Invalid input/alias leaves workspace
    // and stats unchanged. Allocation failure leaves stats unchanged.
    void multiply_scalar_into(const Values& a,Workspace& work,Stats& stats)const {
        if(&a==&work.compact||&a==&work.output)
            throw std::invalid_argument("v190 A aliases workspace");
        (void)validate_a(a);
        Stats next=initial_stats(a);
        next.scalar_workspace=true;
        const std::size_t cols=axis_.size;
        const std::size_t compact_count=shape_.m*cols;
        const bool reuse=work.output.capacity()>=shape_.m*shape_.n &&
                    (!columns_elided_||work.compact.capacity()>=compact_count);
        auto& dst=columns_elided_?work.compact:work.output;
        dst.resize(compact_count);
        std::fill(dst.begin(),dst.end(),I{0});
        for(std::size_t i=0;i<shape_.m;++i)
            for(std::size_t t=0;t<active_;++t){
                const I x=a[i*shape_.k+inner_[t]];
                if(!x)continue;
                for(std::size_t j=0;j<cols;++j)
                    dst[i*cols+j]+=x*packed_b_[t*cols+j];
            }
        if(columns_elided_){
            work.output.resize(shape_.m*shape_.n);
            for(std::size_t i=0;i<shape_.m;++i)
                for(std::size_t j=0;j<shape_.n;++j)
                    work.output[i*shape_.n+j]=dst[i*cols+axis_.ids[j]];
            next.reconstructed_elements=work.output.size();
        }
        next.reused_output=reuse;
        stats=next;
    }

    // Fixed structure-only dispatch, not retrospective timing selection.
    // Full/dense paths retain the proven SIMD-capable kernel, with a fresh
    // independent allocation. Sparse paths use reusable scalar workspace.
    void multiply_auto_into(const Values& a,Workspace& work,Stats& stats,
                            bool allow_avx2=true)const {
        if(&a==&work.compact||&a==&work.output)
            throw std::invalid_argument("v190 A aliases workspace");
        // A quarter-active but full-width B can make the scalar path much
        // slower than the proven SIMD kernel. Restrict scalar admission to
        // rank-zero/one support, or jointly reduced inner/column axes.
        const bool sparse=active_<=1 ||
             (std::uint64_t(active_)*2<=shape_.k &&
              std::uint64_t(axis_.size)*2<=shape_.n);
        if(sparse){
            multiply_scalar_into(a,work,stats);
            return;
        }
        Stats next;
        auto output=multiply(a,next,allow_avx2);
        work.output=std::move(output);
        next.reused_output=false;
        next.scalar_workspace=false;
        stats=next;
    }
};
} // namespace manti::matrix190
