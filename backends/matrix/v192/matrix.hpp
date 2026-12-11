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
    std::size_t sampled_nonzero_rows=0;
    std::size_t sampled_signature_classes=0; // Hint only; collisions allowed.
    Route selected=Route::cached_right;
};
struct Workspace {
    matrix190::Workspace reduction;
    matrix191::Workspace cached;
};
struct Stats {
    Route route=Route::cached_right;
    std::size_t sampled_nonzero_rows=0, sampled_signature_classes=0, input_reads=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool cache_used=false, output_reused=false, exact_reduction=false;
    std::size_t right_payload_bytes=0, workspace_capacity_bytes=0;
};

// V192 never materializes both B engines. B structure is sampled only
// for deterministic route admission. The selected engine then validates
// ALL B. Hash collisions or unsampled nonzero values can affect speed,
// but V190 alone may eliminate exact full-equality columns.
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
        // Selection samples are NOT a correctness certificate. The selected
        // V190 or V191 constructor validates every B cell and only V190's
        // complete equality proof may merge columns.
        Classification c;
        std::array<std::size_t,4> columns{}, rows{};
        auto sample=[](std::size_t len,std::array<std::size_t,4>& into){
            const std::array<std::size_t,4> candidate{
                0,len/3,(2*len)/3,len-1
            };
            std::size_t count=0;
            for(auto x:candidate)
                if(std::find(into.begin(),into.begin()+count,x)==
                   into.begin()+count)
                    into[count++]=x;
            return count;
        };
        const auto num_columns=sample(s.n,columns);
        const auto num_rows=sample(s.k,rows);
        for(std::size_t k=0;k<s.k;++k) {
            bool observed_nonzero=false;
            for(std::size_t j=0;j<num_columns;++j)
                observed_nonzero|=(b[k*s.n+columns[j]]!=0);
            c.sampled_nonzero_rows+=std::size_t(observed_nonzero);
        }
        std::array<std::uint64_t,512> signatures{};
        std::fill_n(signatures.begin(),s.n,14695981039346656037ull);
        for(std::size_t t=0;t<num_rows;++t)
            for(std::size_t j=0;j<s.n;++j){
                const I x=b[rows[t]*s.n+j];
                // Defined unsigned wrap; collisions can only misroute,
                // never merge, eliminate or alter exact arithmetic.
                signatures[j]^=std::uint64_t(x);
                signatures[j]*=1099511628211ull;
            }
        std::sort(signatures.begin(),signatures.begin()+s.n);
        c.sampled_signature_classes=std::size_t(std::unique(
            signatures.begin(),signatures.begin()+s.n)-
            signatures.begin());
        const bool strong_support=
            std::uint64_t(c.sampled_nonzero_rows)*4<=s.k;
        const bool strong_columns=
            std::uint64_t(c.sampled_signature_classes)*4<=s.n;
        const bool jointly_reduced=
            std::uint64_t(c.sampled_nonzero_rows)*2<=s.k &&
            std::uint64_t(c.sampled_signature_classes)*2<=s.n;
        // Do not try to certify a zero/singleton B with samples. V191
        // independently verifies and handles those exact cases.
        c.selected=c.sampled_nonzero_rows>1 &&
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
        next.sampled_nonzero_rows=cls_.sampled_nonzero_rows;
        next.sampled_signature_classes=cls_.sampled_signature_classes;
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
