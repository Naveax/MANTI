#pragma once
#include "../v202/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace manti::matrix203 {
using matrix202::I;
using matrix202::Values;
using matrix202::Shape;
using matrix202::fma512_available;
using matrix202::fma256_available;
// Expose the proven V202 direct kernels for independent rounding tests.
using matrix202::FmaPanelRight;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
using matrix202::kernel512;
using matrix202::kernel256;
#endif
enum class Route : unsigned { exact_fma_panel=0, previous202=1 };
struct Workspace {
    Values panel_output;
    Values compact_a;
    matrix202::Workspace legacy;
};
struct Stats {
    Route route=Route::previous202;
    std::size_t original_a_reads=0,active_b_rows=0;
    std::size_t retained_right_payload_bytes=0;
    std::size_t workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool panel_avx2=false,reused_output=false,exact_panel=false;
};
struct Support {
    std::array<std::uint16_t,512> rows{};
    std::size_t count=0;
};

// A bounded sample may REJECT an FMA candidate, but can never prove
// that a row is zero or that columns are equal. Every admitted B is
// subsequently checked in full. Fall-through validates via V202.
inline std::optional<Support> classify(Shape s,const Values& b){
    if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
       b.size()!=s.k*s.n)
        throw std::invalid_argument("v203 B dimensions");
    if(s.m<64||s.k<32||s.n<64||s.n%16||
       !(fma512_available()||fma256_available()))
        return std::nullopt;
    unsigned sampled_active=0;
    for(unsigned t=0;t<8;++t){
        const auto k=t*(s.k-1)/7;
        bool active=false;
        for(std::size_t j=0;j<s.n;++j)
            active|=b[k*s.n+j]!=0;
        sampled_active+=unsigned(active);
    }
    if(sampled_active<2)return std::nullopt;
    Support support;
    for(std::size_t k=0;k<s.k;++k){
        bool nonzero=false;
        for(std::size_t j=0;j<s.n;++j){
            const I x=b[k*s.n+j];
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v203 B signed20");
            nonzero|=x!=0;
        }
        if(nonzero)support.rows[support.count++]=
            static_cast<std::uint16_t>(k);
    }
    if(support.count<8)return std::nullopt;
    // Preserve the previous exact column-reduction engines when
    // repetition is likely. A sampled collision ONLY rejects this
    // route; no mathematical equality is inferred from the hash.
    std::array<std::uint64_t,512> sig{};
    std::fill_n(sig.begin(),s.n,14695981039346656037ull);
    for(unsigned t=0;t<4;++t){
        const auto k=support.rows[t*(support.count-1)/3];
        for(std::size_t j=0;j<s.n;++j){
            sig[j]^=std::uint64_t(b[k*s.n+j]);
            sig[j]*=1099511628211ull;
        }
    }
    std::sort(sig.begin(),sig.begin()+s.n);
    if(std::unique(sig.begin(),sig.begin()+s.n)!=sig.begin()+s.n)
        return std::nullopt;
    return support;
}

class SupportFmaRight {
    Shape original_{}, reduced_{};
    std::vector<std::uint16_t> active_;
    std::vector<double> packed_;
    static Support checked_support(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           s.n%16||b.size()!=s.k*s.n)
            throw std::invalid_argument("v203 direct B shape");
        Support proof;
        for(std::size_t k=0;k<s.k;++k){
            bool nonzero=false;
            for(std::size_t j=0;j<s.n;++j){
                const I x=b[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v203 direct B signed20");
                nonzero|=x!=0;
            }
            if(nonzero)proof.rows[proof.count++]=
                static_cast<std::uint16_t>(k);
        }
        return proof;
    }

    // Private constructor: the proof may ONLY originate in a complete
    // validated scan of this exact B during PreparedRight construction.
    // Public callers cannot forge a support proof or skip validation.
    friend class PreparedRight;
    SupportFmaRight(Shape s,const Values& b,const Support& proof):
        original_(s),reduced_{s.m,proof.count,s.n},
        active_(proof.rows.begin(),proof.rows.begin()+proof.count){
        packed_.resize(reduced_.k*s.n);
        for(std::size_t j=0;j<s.n;j+=16)
            for(std::size_t q=0;q<reduced_.k;++q)
                for(std::size_t lane=0;lane<16;++lane)
                    packed_[(j/16)*reduced_.k*16+q*16+lane]=
                        double(b[std::size_t(active_[q])*s.n+j+lane]);
    }
public:
    SupportFmaRight(Shape s,const Values& b):
        SupportFmaRight(s,b,checked_support(s,b)){}
    std::size_t retained_bytes()const noexcept{
        return packed_.capacity()*sizeof(double)+
               active_.capacity()*sizeof(std::uint16_t);
    }
    std::size_t active_b_rows()const noexcept{return active_.size();}
    void multiply_into(const Values& a,Values& compact,Values& out,
                       Stats& st,bool allow_simd=true)const{
        if(&a==&out||&a==&compact||&out==&compact)
            throw std::invalid_argument("v203 support A alias");
        if(a.size()!=original_.m*original_.k)
            throw std::invalid_argument("v203 support A shape");
        // Validate ALL original A, including discarded zero B rows,
        // before changing output, compact scratch or caller statistics.
        for(const I x:a)
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v203 support A signed20");
        Stats next;
        next.route=Route::exact_fma_panel;
        next.exact_panel=true;
        next.original_a_reads=a.size();
        next.active_b_rows=active_.size();
        next.products=std::uint64_t(reduced_.m)*reduced_.k*reduced_.n;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=out.capacity()>=original_.m*original_.n;
        out.resize(original_.m*original_.n);
        if(active_.empty()){
            std::fill(out.begin(),out.end(),I{0});
            st=next;
            return;
        }
        const Values* input=&a;
        if(reduced_.k!=original_.k){
            compact.resize(reduced_.m*reduced_.k);
            for(std::size_t i=0;i<original_.m;++i)
                for(std::size_t q=0;q<active_.size();++q)
                    compact[i*reduced_.k+q]=
                        a[i*original_.k+active_[q]];
            input=&compact;
        }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        // The proven V202 binary64 bound continues to hold after exact
        // removal of zero terms: each integer partial sum <= 2^49.
        if(allow_simd&&fma512_available()){
            kernel512(reduced_,*input,packed_,out);
            next.panel_avx2=true;
            next.isa=44;
            st=next;return;
        }
        if(allow_simd&&fma256_available()){
            kernel256(reduced_,*input,packed_,out);
            next.panel_avx2=true;
            next.isa=45;
            st=next;return;
        }
#endif
        for(std::size_t i=0;i<reduced_.m;++i)
            for(std::size_t j=0;j<reduced_.n;j+=16){
                I acc[16]{};
                const double* rhs=packed_.data()+(j/16)*reduced_.k*16;
                for(std::size_t q=0;q<reduced_.k;++q){
                    const I x=(*input)[i*reduced_.k+q];
                    for(unsigned lane=0;lane<16;++lane)
                        acc[lane]+=x*I(rhs[q*16+lane]);
                }
                std::copy_n(acc,16,out.data()+i*reduced_.n+j);
            }
        st=next;
    }
};

class PreparedRight {
    using Engines=std::variant<SupportFmaRight,matrix202::PreparedRight>;
    Shape s_{};
    Route route_=Route::previous202;
    Engines engine_;
    static Engines make(Shape s,const Values& b,Route& r){
        const auto proof=classify(s,b);
        if(proof){
            r=Route::exact_fma_panel;
            return Engines(std::in_place_index<0>,
                SupportFmaRight(s,b,*proof));
        }
        r=Route::previous202;
        return Engines(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):s_(s),
        route_(Route::previous202),
        engine_(make(s,b,route_)){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return route_;}
    std::size_t right_payload_bytes()const noexcept{
        return route_==Route::exact_fma_panel?
            std::get<0>(engine_).retained_bytes():
            std::get<1>(engine_).right_payload_bytes();
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{
        return (w.panel_output.capacity()+w.compact_a.capacity())*sizeof(I)+
            matrix202::PreparedRight::workspace_capacity_bytes(w.legacy);
    }
    const Values& output(const Workspace& w)const noexcept{
        return route_==Route::exact_fma_panel?w.panel_output:
            std::get<1>(engine_).output(w.legacy);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_simd=true)const{
        if(&a==&w.panel_output||&a==&w.compact_a||
           (route_==Route::exact_fma_panel&&
            (&a==&w.legacy.panel_output||
             &a==&w.legacy.legacy.panel_output||
             &a==&w.legacy.legacy.legacy.output||
             matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))))
            throw std::invalid_argument("v203 A/workspace alias");
        Stats next;
        if(route_==Route::exact_fma_panel){
            std::get<0>(engine_).multiply_into(
                a,w.compact_a,w.panel_output,next,allow_simd);
        }else{
            matrix202::Stats p;
            std::get<1>(engine_).multiply_into(a,w.legacy,p,allow_simd);
            next.route=route_;
            next.original_a_reads=p.original_a_reads;
            next.products=p.products;
            next.isa=p.isa;
            next.panel_avx2=p.panel_avx2;
            next.reused_output=p.reused_output;
            next.retained_right_payload_bytes=p.retained_right_payload_bytes;
        }
        next.workspace_capacity_bytes=workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,bool allow_simd=true)const{
        Workspace w;
        multiply_into(a,w,st,allow_simd);
        if(route_==Route::exact_fma_panel)return std::move(w.panel_output);
        return std::get<1>(engine_).output(w.legacy);
    }
};
} // namespace manti::matrix203
