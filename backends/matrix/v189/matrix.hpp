#pragma once
#include "../v187/matrix.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace manti::matrix189 {
using matrix187::I;
using matrix187::Values;
using matrix187::Shape;

// One Workspace per simultaneous caller. Output ownership belongs to caller.
struct Workspace {
    Values compact;
    Values output;
};
struct Stats {
    std::size_t unique_columns=0, stored_elements=0, a_reads=0;
    std::size_t reconstructed_elements=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool reduced=false, reused_output=false;
};

// B is copied, validated and factored exactly once. No external pointer,
// probabilistic equality decision, or mutable global cache is retained.
class PreparedRight {
    Shape shape_{};
    Values right_;
    matrix178::Axis axis_;
    I max_b_=0;
    bool reduced_=false;

    I validate_left(const Values& a)const {
        if(a.size()!=shape_.m*shape_.k)
            throw std::invalid_argument("prepared-right A shape");
        I max_a=0;
        for(I x:a) {
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("prepared-right A value");
            max_a=std::max(max_a,x<0?-x:x);
        }
        return max_a;
    }
    Stats initial_stats(const Values& a)const noexcept {
        Stats next;
        next.unique_columns=axis_.size;
        next.stored_elements=right_.size();
        next.a_reads=a.size();
        next.products=std::uint64_t(shape_.m)*shape_.k*axis_.size;
        next.reduced=reduced_;
        return next;
    }
public:
    explicit PreparedRight(Shape s,const Values& b,bool force_collision=false):shape_(s) {
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("prepared-right B shape");
        for(I x:b) {
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("prepared-right B value");
            max_b_=std::max(max_b_,x<0?-x:x);
        }
        // Hashing only finds candidates; refined_axis checks complete columns.
        axis_=matrix178::refined_axis(s.n,s.k,
            [&](std::size_t j,std::size_t k){return b[k*s.n+j];},
            force_collision);
        reduced_=axis_.size<s.n&&std::uint64_t(axis_.size)*8<=std::uint64_t(s.n)*7;
        if(reduced_) {
            right_.resize(s.k*axis_.size);
            for(std::size_t k=0;k<s.k;++k)
                for(std::size_t j=0;j<axis_.size;++j)
                    right_[k*axis_.size+j]=b[k*s.n+axis_.reps[j]];
        } else {
            right_=b;
            static_cast<matrix176::Axis&>(axis_)=matrix176::identity(s.n);
        }
    }
    Shape shape()const noexcept{return shape_;}
    bool reduced()const noexcept{return reduced_;}
    std::size_t unique_columns()const noexcept{return axis_.size;}
    std::size_t stored_elements()const noexcept{return right_.size();}

    // Existing exact SIMD/scalar kernel; allocating, independent output.
    Values multiply(const Values& a,Stats& st,bool allow_avx2=true)const {
        const I max_a=validate_left(a);
        Stats next=initial_stats(a);
        const Shape sub{shape_.m,shape_.k,axis_.size};
        auto compact=matrix176::dense(sub,a,right_,{max_a,max_b_},
                                      allow_avx2,next.isa);
        if(!reduced_){st=next;return compact;}
        Values result(shape_.m*shape_.n);
        for(std::size_t i=0;i<shape_.m;++i)
            for(std::size_t j=0;j<shape_.n;++j)
                result[i*shape_.n+j]=compact[i*axis_.size+axis_.ids[j]];
        next.reconstructed_elements=result.size();
        st=next;
        return result;
    }

    // Allocation-free on warm workspace capacity (excluding construction).
    // Exact scalar row-major kernel with 2^49 maximal partial magnitude.
    // Input errors leave Stats and Workspace unchanged; allocation failure
    // leaves Stats unchanged but Workspace has no strong exception guarantee.
    void multiply_into(const Values& a,Workspace& workspace,Stats& st)const {
        if(&a==&workspace.output||&a==&workspace.compact)
            throw std::invalid_argument("prepared-right workspace aliases A");
        (void)validate_left(a);
        Stats next=initial_stats(a);
        const std::size_t cols=axis_.size;
        const std::size_t compact_count=shape_.m*cols;
        const bool reuse=(workspace.output.capacity()>=shape_.m*shape_.n&&
                          (!reduced_||workspace.compact.capacity()>=compact_count));
        auto& dst=reduced_?workspace.compact:workspace.output;
        dst.resize(compact_count);
        std::fill(dst.begin(),dst.end(),I{0});
        for(std::size_t i=0;i<shape_.m;++i)
            for(std::size_t k=0;k<shape_.k;++k){
                const I x=a[i*shape_.k+k];
                if(!x)continue;
                for(std::size_t j=0;j<cols;++j)
                    dst[i*cols+j]+=x*right_[k*cols+j];
            }
        if(reduced_){
            workspace.output.resize(shape_.m*shape_.n);
            for(std::size_t i=0;i<shape_.m;++i)
                for(std::size_t j=0;j<shape_.n;++j)
                    workspace.output[i*shape_.n+j]=dst[i*cols+axis_.ids[j]];
            next.reconstructed_elements=workspace.output.size();
        }
        next.reused_output=reuse;
        st=next;
    }
};
} // namespace manti::matrix189
