#pragma once
#include "../v199/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace manti::matrix200 {
using matrix199::I;
using matrix199::Values;
using matrix199::Shape;

enum class Route : unsigned {
    exact_zero=0, exact_singleton=1, tiny_dense32=2, previous199=3
};
struct Stats {
    Route route=Route::previous199;
    std::size_t original_a_reads=0;
    std::size_t active_b_rows=0;
    std::size_t right_payload_bytes=0;
    std::size_t workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool direct=false, simd=false, reused_output=false;
};
struct Workspace {
    Values output;
    matrix199::Workspace legacy;
};
struct Candidate {
    Route route=Route::previous199;
    std::size_t active=0, singleton_k=0;
    std::vector<std::int32_t> b;
};

// This classifier either PROVES zero/singleton in one full signed20
// input scan or returns nullopt and delegates the entire original B to
// V199. For tiny matrices it privately packs B in the SAME range-checked
// scan: no separate signature pass, no duplicate cached B allocation.
// Samples may ONLY reject candidates, never prove zero or B equality.
inline std::optional<Candidate> candidate(Shape s,const Values& b){
    if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
       b.size()!=s.k*s.n)
        throw std::invalid_argument("v200 B shape");
    const bool tiny=s.m<=32&&s.k<=32&&s.n>=8&&s.n<=32;
    if(!tiny){
        const std::array<std::size_t,4> sample{
            0,s.k/3,(2*s.k)/3,s.k-1
        };
        std::size_t seen=0;
        for(std::size_t ix=0;ix<sample.size();++ix){
            if(ix&&sample[ix]==sample[ix-1])continue;
            bool active=false;
            const std::size_t k=sample[ix];
            for(std::size_t j=0;j<s.n;++j)
                active|=b[k*s.n+j]!=0;
            seen+=std::size_t(active);
            if(seen>1)return std::nullopt;
        }
    }
    Candidate c;
    if(tiny)c.b.resize(s.k*s.n);
    for(std::size_t k=0;k<s.k;++k){
        bool nonzero=false;
        for(std::size_t j=0;j<s.n;++j){
            const I x=b[k*s.n+j];
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v200 B signed20");
            nonzero|=x!=0;
            if(tiny)c.b[k*s.n+j]=static_cast<std::int32_t>(x);
        }
        if(nonzero){
            c.singleton_k=k;
            ++c.active;
            // Non-tiny B with >1 active original row is entirely
            // delegated to old V199, which validates all B itself.
            if(!tiny&&c.active>1)return std::nullopt;
        }
    }
    if(c.active==0){
        c.route=Route::exact_zero;
        std::vector<std::int32_t>().swap(c.b); // zero retained B bytes
    }else if(c.active==1){
        c.route=Route::exact_singleton;
        if(tiny){
            // Compact the ONE exact nonzero row, discard all others.
            const auto offset=c.singleton_k*s.n;
            std::vector<std::int32_t> compact(
                c.b.begin()+offset,c.b.begin()+offset+s.n);
            c.b=std::move(compact);
        }else{
            c.b.reserve(s.n);
            const auto k=c.singleton_k;
            for(std::size_t j=0;j<s.n;++j)
                c.b.push_back(static_cast<std::int32_t>(
                    b[k*s.n+j]));
        }
    }else if(tiny&&c.active==s.k){
        c.route=Route::tiny_dense32;
    }else{
        return std::nullopt;
    }
    return c;
}

class OnePassRight {
    Shape s_{};
    Candidate c_;
public:
    OnePassRight(Shape s,Candidate&& c):s_(s),c_(std::move(c)){
        if(c_.route==Route::previous199)
            throw std::logic_error("v200 impossible fast route");
    }
    Route route()const noexcept{return c_.route;}
    std::size_t active_b_rows()const noexcept{return c_.active;}
    std::size_t payload_bytes()const noexcept{
        return c_.b.capacity()*sizeof(std::int32_t);
    }
    void multiply_into(const Values& a,Values& out,Stats& st,
                       bool allow_avx2=true)const{
        if(&a==&out)throw std::invalid_argument("v200 A/output alias");
        if(a.size()!=s_.m*s_.k)
            throw std::invalid_argument("v200 A shape");
        for(I x:a)
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v200 A signed20");
        Stats next;
        next.route=c_.route;
        next.direct=true;
        next.original_a_reads=a.size();
        next.active_b_rows=c_.active;
        next.right_payload_bytes=payload_bytes();
        next.reused_output=out.capacity()>=s_.m*s_.n;
        next.products=c_.route==Route::exact_zero?0:
            std::uint64_t(s_.m)*
                (c_.route==Route::exact_singleton?1:s_.k)*s_.n;
        out.resize(s_.m*s_.n);
        if(c_.route==Route::exact_zero){
            std::fill(out.begin(),out.end(),I{0});
        }else if(c_.route==Route::exact_singleton){
            for(std::size_t i=0;i<s_.m;++i){
                const I x=a[i*s_.k+c_.singleton_k];
                I* dst=out.data()+i*s_.n;
                for(std::size_t j=0;j<s_.n;++j)
                    dst[j]=x*I(c_.b[j]);
            }
        }else if(c_.route==Route::tiny_dense32){
            bool used=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            if(allow_avx2&&s_.n>=8&&
               std::uint64_t(s_.m)*s_.k*s_.n>=1024&&
               matrix172::avx2_available()){
                matrix194::wide32_avx2(s_,a,c_.b,out);
                next.simd=true;
                next.isa=40;
                used=true;
            }
#endif
            if(!used)
                for(std::size_t i=0;i<s_.m;++i){
                    I* dst=out.data()+i*s_.n;
                    std::fill_n(dst,s_.n,I{0});
                    for(std::size_t k=0;k<s_.k;++k){
                        const I x=a[i*s_.k+k];
                        const auto* b=c_.b.data()+k*s_.n;
                        for(std::size_t j=0;j<s_.n;++j)
                            dst[j]+=x*I(b[j]);
                    }
                }
        }else throw std::logic_error("v200 fast route unknown");
        st=next;
    }
};

inline bool alias_196(const Values& a,
                      const matrix196::Workspace& w)noexcept{
    const auto& q=w.legacy;
    const auto& old=q.legacy;
    return &a==&w.output||&a==&q.compact||&a==&q.output||
           &a==&old.reduced.compact||&a==&old.reduced.output||
           &a==&old.narrow.output||&a==&old.wide_output;
}
inline bool alias_199(const Values& a,
                      const matrix199::Workspace& w)noexcept{
    const auto& q=w.legacy;
    const auto& legacy197=q.legacy;
    return &a==&w.panel_output||
           &a==&q.tiny_output||&a==&q.narrow.output||
           &a==&q.wide_output||&a==&q.reduced.compact||
           &a==&q.reduced.output||&a==&legacy197.output||
           alias_196(a,legacy197.legacy)||alias_196(a,q.periodic);
}

class PreparedRight {
    using Engines=std::variant<OnePassRight,matrix199::PreparedRight>;
    Shape s_{};
    Route route_=Route::previous199;
    Engines engine_;
    // Candidate carries the already range-checked B payload by move,
    // so no second validation pass or B allocation is required.
    static Engines make(Shape s,const Values& b,
                        std::optional<Candidate>& found){
        if(found)return Engines(
            std::in_place_index<0>,s,std::move(*found));
        return Engines(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):
        s_(s),
        route_(Route::previous199),
        engine_([&]()->Engines{
            auto found=candidate(s,b);
            if(found)route_=found->route;
            return make(s,b,found);
        }()){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return route_;}
    std::size_t right_payload_bytes()const noexcept{
        if(route_!=Route::previous199)
            return std::get<0>(engine_).payload_bytes();
        return std::get<1>(engine_).right_payload_bytes();
    }
    static std::size_t workspace_capacity_bytes(
        const Workspace& w)noexcept{
        return w.output.capacity()*sizeof(I)+
               matrix199::PreparedRight::workspace_capacity_bytes(
                   w.legacy);
    }
    const Values& output(const Workspace& w)const noexcept{
        if(route_!=Route::previous199)return w.output;
        return std::get<1>(engine_).output(w.legacy);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const{
        if(&a==&w.output||alias_199(a,w.legacy))
            throw std::invalid_argument("v200 input/workspace alias");
        Stats next;
        next.route=route_;
        next.right_payload_bytes=right_payload_bytes();
        if(route_!=Route::previous199){
            std::get<0>(engine_).multiply_into(
                a,w.output,next,allow_avx2);
        }else{
            matrix199::Stats previous;
            std::get<1>(engine_).multiply_into(
                a,w.legacy,previous,allow_avx2);
            next.original_a_reads=previous.original_a_reads;
            next.products=previous.products;
            next.isa=previous.isa;
            next.simd=previous.panel_avx2;
            next.reused_output=previous.reused_output;
        }
        next.workspace_capacity_bytes=workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,
                    bool allow_avx2=true)const{
        Workspace w;
        multiply_into(a,w,st,allow_avx2);
        if(route_!=Route::previous199)return std::move(w.output);
        return std::get<1>(engine_).output(w.legacy);
    }
};
} // namespace manti::matrix200
