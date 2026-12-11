#pragma once
#include "../v197/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace manti::matrix198 {
using matrix197::I;
using matrix197::Values;
using matrix197::Shape;

enum class Route : unsigned {
    tiny32_direct=0, narrow191_direct=1, wide194_direct=2,
    reduced190_direct=3, previous197=4, periodic4_direct=5
};
struct Classification {
    Route selected=Route::previous197;
    std::size_t active_b_rows=0;
    std::size_t sampled_column_classes=0;
    I max_b=0;
};
struct Workspace {
    Values tiny_output;
    matrix191::Workspace narrow;
    Values wide_output;
    matrix190::Workspace reduced;
    matrix197::Workspace legacy;
    matrix196::Workspace periodic;
};
struct Stats {
    Route route=Route::previous197;
    std::size_t original_a_reads=0;
    std::size_t active_b_rows=0;
    std::size_t retained_right_payload_bytes=0;
    std::size_t workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool reused_output=false, exact_direct=false;
};

class TinyDenseRight {
    Shape s_{};
    std::vector<std::int32_t> packed_b_;
public:
    TinyDenseRight(Shape s,const Values& b):s_(s){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v198 tiny B shape");
        packed_b_.reserve(b.size());
        for(I x:b){
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v198 tiny B range");
            packed_b_.push_back(static_cast<std::int32_t>(x));
        }
    }
    std::size_t payload_bytes()const noexcept{
        return packed_b_.capacity()*sizeof(std::int32_t);
    }
    void multiply_into(const Values& a,Values& out,Stats& st,
                       bool allow_avx2=true)const{
        if(&a==&out)throw std::invalid_argument("v198 tiny alias");
        if(a.size()!=s_.m*s_.k)
            throw std::invalid_argument("v198 tiny A shape");
        for(I x:a)
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v198 tiny A range");
        Stats next;
        next.route=Route::tiny32_direct;
        next.exact_direct=true;
        next.original_a_reads=a.size();
        next.active_b_rows=s_.k;
        next.retained_right_payload_bytes=payload_bytes();
        next.products=std::uint64_t(s_.m)*s_.k*s_.n;
        next.reused_output=out.capacity()>=s_.m*s_.n;
        out.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(allow_avx2&&s_.n>=8&&
           std::uint64_t(s_.m)*s_.k*s_.n>=1024&&
           matrix172::avx2_available()){
            // Tiny tensors avoid all nested dispatch/packing, but the
            // existing proven V194 signed64 AVX2 tile is much faster
            // than a general scalar triple loop at 16x16.
            matrix194::wide32_avx2(s_,a,packed_b_,out);
            next.isa=38;
            st=next;
            return;
        }
#endif
        for(std::size_t i=0;i<s_.m;++i){
            I* dst=out.data()+i*s_.n;
            std::fill_n(dst,s_.n,I{0});
            for(std::size_t k=0;k<s_.k;++k){
                const I x=a[i*s_.k+k];
                const std::int32_t* rhs=packed_b_.data()+k*s_.n;
                for(std::size_t j=0;j<s_.n;++j)
                    dst[j]+=x*I(rhs[j]);
            }
        }
        st=next;
    }
};

class PreparedRight {
    using Engines=std::variant<TinyDenseRight,matrix191::PreparedRight,
        matrix194::Wide32Prepared,matrix190::PreparedRight,
        matrix197::PreparedRight,matrix196::Periodic4Right>;
    Shape s_{};
    Classification cls_{};
    Engines engine_;

    static Classification classify(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v198 B shape");
        Classification c;
        std::array<std::uint64_t,512> signatures{};
        std::fill_n(signatures.begin(),s.n,14695981039346656037ull);
        const std::array<std::size_t,4> sampled_rows{
            0,s.k/3,2*s.k/3,s.k-1
        };
        for(std::size_t k=0;k<s.k;++k){
            bool nonzero=false;
            for(std::size_t j=0;j<s.n;++j){
                const I x=b[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v198 B magnitude");
                c.max_b=std::max(c.max_b,x<0?-x:x);
                nonzero|=x!=0;
                // Only a PERFORMANCE hint. Equality is never proved by
                // a hash; collisions always remain mathematically safe.
                for(const auto t:sampled_rows)
                    if(k==t){
                        signatures[j]^=std::uint64_t(x);
                        signatures[j]*=1099511628211ull;
                    }
            }
            c.active_b_rows+=std::size_t(nonzero);
        }
        std::sort(signatures.begin(),signatures.begin()+s.n);
        c.sampled_column_classes=std::size_t(
            std::unique(signatures.begin(),signatures.begin()+s.n)-
            signatures.begin());
        const bool distinct_sample=c.sampled_column_classes==s.n;
        const std::uint64_t volume=
            std::uint64_t(s.m)*s.k*s.n;
        if(c.active_b_rows==s.k&&distinct_sample){
            if(s.m<=32&&s.k<=32&&s.n>=8&&s.n<=32)
                c.selected=Route::tiny32_direct;
            else if(s.n>=8&&volume>=32768){
                c.selected=c.max_b<=32767?
                    Route::narrow191_direct:Route::wide194_direct;
            }
        }else if(c.active_b_rows>=2&&
                 c.active_b_rows<s.k&&
                 std::uint64_t(c.active_b_rows)*2<=s.k&&
                 s.n>=8&&s.m*s.n>=256&&distinct_sample){
            const bool v197_sparse=
                std::uint64_t(c.active_b_rows)*4<=s.k&&
                s.k>=8&&s.n>=32&&s.m>=32&&
                std::uint64_t(s.m)*s.n>=2048&&
                std::uint64_t(s.m)*s.n<=4096;
            // Preserve the known small-support V197 SIMD and the
            // fully proved period-four V196 route. No retrospective
            // timings are consulted by this fixed dispatcher.
            if(!v197_sparse&&
               !matrix196::Periodic4Right::exact_candidate(s,b))
                c.selected=Route::reduced190_direct;
        }
        if(c.selected==Route::previous197&&s.n>=8&&
           c.active_b_rows>=2&&c.sampled_column_classes<=4&&
           matrix196::Periodic4Right::exact_candidate(s,b))
            c.selected=Route::periodic4_direct;
        return c;
    }
    static Engines construct(Shape s,const Values& b,Route route){
        switch(route){
        case Route::tiny32_direct:
            return Engines(std::in_place_index<0>,s,b);
        case Route::narrow191_direct:
            return Engines(std::in_place_index<1>,s,b);
        case Route::wide194_direct:
            return Engines(std::in_place_index<2>,s,b);
        case Route::reduced190_direct:
            return Engines(std::in_place_index<3>,s,b);
        case Route::previous197:
            return Engines(std::in_place_index<4>,s,b);
        case Route::periodic4_direct:
            return Engines(std::in_place_index<5>,s,b);
        }
        throw std::logic_error("unknown v198 route");
    }
public:
    PreparedRight(Shape s,const Values& b):
        s_(s),cls_(classify(s,b)),
        engine_(construct(s,b,cls_.selected)){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return cls_.selected;}
    Classification classification()const noexcept{return cls_;}
    std::size_t right_payload_bytes()const noexcept{
        switch(route()){
        case Route::tiny32_direct:
            return std::get<0>(engine_).payload_bytes();
        case Route::narrow191_direct:
            return s_.k*s_.n*sizeof(I)+
                std::get<1>(engine_).packed_right_elements()*
                    sizeof(std::int16_t);
        case Route::wide194_direct:
            return std::get<2>(engine_).retained_bytes();
        case Route::reduced190_direct:
            return std::get<3>(engine_).stored_elements()*sizeof(I);
        case Route::previous197:
            return std::get<4>(engine_).right_payload_bytes();
        case Route::periodic4_direct:
            return std::get<5>(engine_).right_payload_bytes();
        }
        return 0;
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{
        return (w.tiny_output.capacity()+w.narrow.output.capacity()+
                w.wide_output.capacity()+w.reduced.compact.capacity()+
                w.reduced.output.capacity())*sizeof(I)+
               w.narrow.packed_a.capacity()*sizeof(std::int32_t)+
               matrix197::PreparedRight::workspace_capacity_bytes(w.legacy)+
               matrix196::PreparedRight::workspace_capacity_bytes(w.periodic);
    }
    const Values& output(const Workspace& w)const noexcept{
        switch(route()){
        case Route::tiny32_direct:return w.tiny_output;
        case Route::narrow191_direct:return w.narrow.output;
        case Route::wide194_direct:return w.wide_output;
        case Route::reduced190_direct:return w.reduced.output;
        case Route::previous197:return std::get<4>(engine_).output(w.legacy);
        case Route::periodic4_direct:return w.periodic.output;
        }
        return w.tiny_output;
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const{
        if(&a==&w.tiny_output||&a==&w.narrow.output||
           &a==&w.wide_output||&a==&w.reduced.compact||
           &a==&w.reduced.output||
           &a==&w.periodic.output||
           &a==&w.periodic.legacy.compact||
           &a==&w.periodic.legacy.output||
           &a==&w.periodic.legacy.packed_a||
           &a==&w.periodic.legacy.legacy.reduced.compact||
           &a==&w.periodic.legacy.legacy.reduced.output||
           &a==&w.periodic.legacy.legacy.narrow.output||
           &a==&w.periodic.legacy.legacy.wide_output||
           &a==&w.legacy.output||
           &a==&w.legacy.legacy.output||
           &a==&w.legacy.legacy.legacy.compact||
           &a==&w.legacy.legacy.legacy.output||
           &a==&w.legacy.legacy.legacy.packed_a||
           &a==&w.legacy.legacy.legacy.legacy.reduced.compact||
           &a==&w.legacy.legacy.legacy.legacy.reduced.output||
           &a==&w.legacy.legacy.legacy.legacy.narrow.output||
           &a==&w.legacy.legacy.legacy.legacy.wide_output)
            throw std::invalid_argument("v198 A aliases workspace");
        Stats next;
        next.route=route();
        next.active_b_rows=cls_.active_b_rows;
        next.exact_direct=route()!=Route::previous197;
        next.retained_right_payload_bytes=right_payload_bytes();
        switch(route()){
        case Route::tiny32_direct:
            std::get<0>(engine_).multiply_into(
                a,w.tiny_output,next,allow_avx2);
            break;
        case Route::narrow191_direct:{
            matrix191::Stats inner;
            std::get<1>(engine_).multiply_into(
                a,w.narrow,inner,allow_avx2);
            next.original_a_reads=inner.input_reads;
            next.products=inner.products;
            next.isa=inner.isa;
            next.reused_output=inner.output_reused;
            break;
        }
        case Route::wide194_direct:{
            matrix194::Stats inner;
            std::get<2>(engine_).multiply_into(
                a,w.wide_output,inner,allow_avx2);
            next.original_a_reads=inner.original_a_reads;
            next.products=inner.products;
            next.isa=inner.isa;
            next.reused_output=inner.output_reused;
            break;
        }
        case Route::reduced190_direct:{
            matrix190::Stats inner;
            std::get<3>(engine_).multiply_auto_into(
                a,w.reduced,inner,allow_avx2);
            next.original_a_reads=inner.a_reads;
            next.products=inner.products;
            next.isa=inner.isa;
            next.reused_output=inner.reused_output;
            break;
        }
        case Route::previous197:{
            matrix197::Stats inner;
            std::get<4>(engine_).multiply_into(
                a,w.legacy,inner,allow_avx2);
            next.original_a_reads=inner.original_a_reads;
            next.products=inner.products;
            next.isa=inner.isa;
            next.reused_output=inner.reused_output;
            break;
        }
        case Route::periodic4_direct:{
            matrix196::Stats inner;
            std::get<5>(engine_).multiply_into(
                a,w.periodic,inner,allow_avx2);
            next.original_a_reads=inner.original_a_reads;
            next.products=inner.products;
            next.isa=inner.isa;
            next.reused_output=inner.output_reused;
            break;
        }
        }
        next.workspace_capacity_bytes=workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,bool allow_avx2=true)const{
        Workspace w;
        multiply_into(a,w,st,allow_avx2);
        switch(route()){
        case Route::tiny32_direct:return std::move(w.tiny_output);
        case Route::narrow191_direct:return std::move(w.narrow.output);
        case Route::wide194_direct:return std::move(w.wide_output);
        case Route::reduced190_direct:return std::move(w.reduced.output);
        case Route::previous197:return std::get<4>(engine_).output(w.legacy);
        case Route::periodic4_direct:return std::move(w.periodic.output);
        }
        throw std::logic_error("v198 output route");
    }
};
} // namespace manti::matrix198
