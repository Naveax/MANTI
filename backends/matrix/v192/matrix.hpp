#pragma once
#include "../v191/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>

namespace manti::matrix192 {
using matrix191::I;
using matrix191::Values;
using matrix191::Shape;
enum class Route : unsigned { exact_reduction=0, cached_right=1 };

struct Classification {
    std::size_t nonzero_b_rows=0;
    std::size_t signature_classes=0; // Hint only; collisions allowed.
    bool cache_eligible=false;
    Route selected=Route::cached_right;
};
struct Workspace {
    matrix190::Workspace reduction;
    matrix191::Workspace cached;
};
struct Stats {
    Route route=Route::cached_right;
    std::size_t active_b_rows=0, signature_classes=0, input_reads=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool cache_used=false, output_reused=false, exact_reduction=false;
    std::size_t right_payload_bytes=0, workspace_capacity_bytes=0;
};

// V192 never materializes both B engines. The hash is solely a routing
// estimate: V190 independently checks complete column equality. An
// accidental hash collision can only choose a slower exact engine.
class PreparedRight {
    using Engines=std::variant<matrix190::PreparedRight,
                               matrix191::PreparedRight>;
    Shape shape_{};
    Classification cls_{};
    Engines engine_;

    static Classification classify(Shape s,const Values& b) {
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v192 B shape");
        Classification c;
        std::array<std::uint64_t,512> signatures{};
        std::fill_n(signatures.begin(),s.n,14695981039346656037ull);
        I max_abs=0;
        for(std::size_t k=0;k<s.k;++k) {
            bool nonzero=false;
            for(std::size_t j=0;j<s.n;++j) {
                const I x=b[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v192 B value");
                const I abs_x=x<0?-x:x;
                max_abs=std::max(max_abs,abs_x);
                nonzero|=(x!=0);
                // Unsigned wrap is intentional. No equality claim relies
                // on this signature, even in the collision case.
                signatures[j]^=std::uint64_t(x);
                signatures[j]*=1099511628211ull;
            }
            c.nonzero_b_rows+=std::size_t(nonzero);
        }
        std::sort(signatures.begin(),signatures.begin()+s.n);
        c.signature_classes=std::size_t(std::unique(
            signatures.begin(),signatures.begin()+s.n)-
            signatures.begin());
        c.cache_eligible=c.nonzero_b_rows>1 && s.k>=2 && s.n>=8 &&
            std::uint64_t(s.m)*s.k*s.n>32768 && max_abs<=32767;
        const bool strong_support=
            std::uint64_t(c.nonzero_b_rows)*4<=s.k;
        const bool strong_columns=
            std::uint64_t(c.signature_classes)*4<=s.n;
        const bool jointly_reduced=
            std::uint64_t(c.nonzero_b_rows)*2<=s.k &&
            std::uint64_t(c.signature_classes)*2<=s.n;
        // All-zero and singleton supports are handled efficiently by
        // V191 without hashing or reconstruction at multiply time.
        c.selected=c.nonzero_b_rows>1 &&
            (strong_support||strong_columns||jointly_reduced)
            ?Route::exact_reduction:Route::cached_right;
        return c;
    }
    static Engines construct(Shape s,const Values& b,
                             const Classification& c) {
        if(c.selected==Route::exact_reduction)
            return Engines(std::in_place_index<0>,s,b);
        return Engines(std::in_place_index<1>,s,b);
    }
public:
    explicit PreparedRight(Shape s,const Values& b):
        shape_(s),cls_(classify(s,b)),engine_(construct(s,b,cls_)) {}
    Shape shape()const noexcept{return shape_;}
    Classification classification()const noexcept{return cls_;}
    Route route()const noexcept{return cls_.selected;}

    // Dynamic B payload lower bound: excludes vector object/allocator
    // overhead. The full sizeof(PreparedRight) covers inline metadata.
    std::size_t right_payload_bytes()const noexcept {
        if(cls_.selected==Route::exact_reduction)
            return std::get<0>(engine_).stored_elements()*sizeof(I);
        return shape_.k*shape_.n*sizeof(I)+
               std::get<1>(engine_).packed_right_elements()*
               sizeof(std::int16_t);
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{
        return (w.reduction.compact.capacity()+
                w.reduction.output.capacity()+
                w.cached.output.capacity())*sizeof(I)+
                w.cached.packed_a.capacity()*sizeof(std::int32_t);
    }
    const Values& output(const Workspace& w)const noexcept {
        return cls_.selected==Route::exact_reduction?
               w.reduction.output:w.cached.output;
    }

    // Caller-owned workspace. No writes to a or to shared engine state.
    // Invalid input and aliases leave workspace/stats intact. Underlying
    // engines validate ALL A values, including eliminated coordinates.
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const {
        if(&a==&w.reduction.output||&a==&w.reduction.compact||
           &a==&w.cached.output)
            throw std::invalid_argument("v192 input aliases workspace");
        Stats next;
        next.route=cls_.selected;
        next.active_b_rows=cls_.nonzero_b_rows;
        next.signature_classes=cls_.signature_classes;
        next.right_payload_bytes=right_payload_bytes();
        if(cls_.selected==Route::exact_reduction) {
            matrix190::Stats inner;
            std::get<0>(engine_).multiply_auto_into(
                a,w.reduction,inner,allow_avx2);
            next.products=inner.products;
            next.input_reads=inner.a_reads;
            next.isa=inner.isa;
            next.output_reused=inner.reused_output;
            next.exact_reduction=true;
        }else{
            matrix191::Stats inner;
            std::get<1>(engine_).multiply_into(
                a,w.cached,inner,allow_avx2);
            next.products=inner.products;
            next.input_reads=inner.input_reads;
            next.isa=inner.isa;
            next.cache_used=inner.cache_used;
            next.output_reused=inner.output_reused;
        }
        next.workspace_capacity_bytes=workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,bool allow_avx2=true)const{
        Workspace work;
        multiply_into(a,work,st,allow_avx2);
        return output(work);
    }
};
} // namespace manti::matrix192
