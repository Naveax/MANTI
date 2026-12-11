#pragma once
#include "../v186/matrix.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace manti::matrix187 {
using matrix186::I;
using matrix186::Values;
using matrix186::Shape;

// Prepared A is owned and immutable. Callers may mutate or destroy the
// original input after construction; no stale external pointer is retained.
struct Stats {
    std::size_t unique_rows=0;
    std::size_t stored_elements=0;
    std::size_t reconstructed_elements=0;
    std::size_t b_reads=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool reduced=false;
};

class PreparedLeft {
    Shape shape_{};
    Values left_;
    matrix178::Axis axis_;
    I max_a_=0;
    bool reduced_=false;
public:
    explicit PreparedLeft(Shape shape,const Values& a,bool force_collision=false):shape_(shape) {
        if(!shape.m||!shape.k||!shape.n||shape.m>512||shape.k>512||shape.n>512||
           a.size()!=shape.m*shape.k)throw std::invalid_argument("prepared A shape");
        // Validate *all* original entries before factorization or storage.
        for(auto x:a){
            if(x<-(I(1)<<20)||x>(I(1)<<20))throw std::range_error("prepared A value");
            max_a_=std::max(max_a_,x<0?-x:x);
        }
        axis_=matrix178::refined_axis(shape.m,shape.k,
              [&](std::size_t i,std::size_t k){return a[i*shape.k+k];},force_collision);
        reduced_=axis_.size<shape.m && std::uint64_t(axis_.size)*8<=std::uint64_t(shape.m)*7;
        if(reduced_){
            left_.resize(axis_.size*shape.k);
            for(std::size_t i=0;i<axis_.size;++i)
                std::copy_n(a.data()+std::size_t(axis_.reps[i])*shape.k,shape.k,
                            left_.data()+i*shape.k);
        }else{
            left_=a;
            static_cast<matrix176::Axis&>(axis_)=matrix176::identity(shape.m);
        }
    }
    Shape shape()const noexcept{return shape_;}
    std::size_t unique_rows()const noexcept{return axis_.size;}
    std::size_t stored_elements()const noexcept{return left_.size();}
    bool reduced()const noexcept{return reduced_;}
    // A constant member function supports concurrent readers. The only
    // mutable output is caller-owned; failure leaves the stats untouched.
    Values multiply(const Values& b,Stats& st,bool allow_avx2=true)const {
        if(b.size()!=shape_.k*shape_.n)throw std::invalid_argument("prepared B shape");
        I max_b=0;
        for(auto x:b){
            if(x<-(I(1)<<20)||x>(I(1)<<20))throw std::range_error("prepared B value");
            max_b=std::max(max_b,x<0?-x:x);
        }
        Stats next;
        next.unique_rows=axis_.size;
        next.stored_elements=left_.size();
        next.b_reads=b.size();
        next.reduced=reduced_;
        next.products=std::uint64_t(axis_.size)*shape_.k*shape_.n;
        Shape inner{axis_.size,shape_.k,shape_.n};
        auto result=matrix176::dense(inner,left_,b,{max_a_,max_b},allow_avx2,next.isa);
        if(!reduced_){st=next;return result;}
        Values expanded(shape_.m*shape_.n);
        for(std::size_t i=0;i<shape_.m;++i)
            std::copy_n(result.data()+std::size_t(axis_.ids[i])*shape_.n,shape_.n,
                        expanded.data()+i*shape_.n);
        next.reconstructed_elements=expanded.size();
        st=next;
        return expanded;
    }
};
} // namespace manti::matrix187
