#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix194;

static void require(bool condition,const char* reason){
    if(!condition)throw std::runtime_error(reason);
}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values out(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            mpz_class value=0;
            for(std::size_t k=0;k<s.k;++k)
                value+=mpz_class(long(a[i*s.k+k]))*
                       mpz_class(long(b[k*s.n+j]));
            out[i*s.n+j]=std::stoll(value.get_str());
        }
    return out;
}
int main(){
    std::mt19937_64 rng(194101);
    std::size_t cases=0,wide=0,reduction=0,narrow=0;
    std::size_t direct_wide=0,zero=0,single=0;
    for(std::size_t m:{1u,7u,33u,64u})
    for(std::size_t k:{1u,8u,17u,64u})
    for(std::size_t n:{1u,8u,33u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned profile=0;profile<8;++profile){
        Shape s{m,k,n};
        Values a(m*k),b(k*n);
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        for(I& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==1)
            std::fill(b.begin(),b.end(),0);
        if(profile==2){
            std::fill(b.begin(),b.end(),0);
            b[(k-1)*n]=mag;
        }
        if(profile==3){
            const auto active=std::min(k,std::max(std::size_t(2),k/4));
            for(std::size_t t=active;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==4||profile==5){
            const auto unique=std::min(n,std::size_t(4));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+(j%unique)];
        }
        if(profile==5){
            for(std::size_t t=k/2;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==7){
            for(std::size_t t=2;t<k;t+=3)
                std::fill_n(b.begin()+t*n,n,0);
        }
        const auto expected=oracle(s,a,b);
        PreparedRight prepared(s,b);
        Stats owner,scalar,st;
        const auto allocated=prepared.multiply(a,owner,true);
        const auto non_simd=prepared.multiply(a,scalar,false);
        Workspace w;
        prepared.multiply_into(a,w,st,true);
        require(allocated==expected&&non_simd==expected&&
                prepared.output(w)==expected,
                "V194 GMP exact parity, SIMD/non-SIMD/owning");
        require(st.original_a_reads==a.size()&&
                st.retained_right_payload_bytes==
                  prepared.right_payload_bytes()&&
                st.output_workspace_capacity_bytes==
                  PreparedRight::workspace_capacity_bytes(w)&&
                st.products<=std::uint64_t(m)*k*n&&
                st.route==prepared.route()&&
                st.exact_reduction==
                    (prepared.route()==Route::exact_reduction),
                "V194 accounting and route metadata");
        if(prepared.route()==Route::exact_reduction)++reduction;
        if(prepared.route()==Route::narrow_cached)++narrow;
        if(prepared.route()==Route::wide32_cached)++wide;
        if(st.wide_avx2)++direct_wide;
        if(profile==1){
            require(st.products==0,"all zero product elimination");
            ++zero;
        }
        if(profile==2){
            require(st.products==m*n,"singleton B product count");
            ++single;
        }
        if(profile==3&&k>=8)
            require(prepared.route()==Route::exact_reduction,
                    "proven candidate sparse support dispatch");
        if(profile==4&&k>=8&&n>=33)
            require(prepared.route()==Route::exact_reduction,
                    "proven exact duplicate B support dispatch");
        // New A must be fully validated every time even when B was reduced.
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto next=oracle(s,a,b);
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==next,
                "prepared B reused with changed A");
        ++cases;
    }
    require(cases==1536&&zero==192&&single==192&&
            reduction&&narrow&&wide&&direct_wide,
            "matrix 194 test coverage");

    Shape s{6,17,33};
    Values a(s.m*s.k,3),b(s.k*s.n,4);
    for(std::size_t k=4;k<s.k;++k)
        std::fill_n(b.begin()+k*s.n,s.n,0);
    PreparedRight snap(s,b);
    require(snap.route()==Route::exact_reduction,"snapshot reduction");
    const auto expected=oracle(s,a,b);
    b.assign(b.size(),-4);
    Workspace w;Stats st;
    snap.multiply_into(a,w,st);
    require(snap.output(w)==expected,"immutable B snapshot");

    // Invalid A on an eliminated inner coordinate must be rejected
    // without changing any caller workspace or Stats.
    const auto before_reduced=w.reduced.output;
    const auto before_compact=w.reduced.compact;
    const auto before_wide=w.wide_output;
    const auto before_narrow=w.narrow.output;
    Stats sentinel;sentinel.products=771;sentinel.original_a_reads=339;
    try{snap.multiply_into({1},w,sentinel);
        throw std::runtime_error("accepted incorrect A shape");}
    catch(const std::invalid_argument&){}
    Values invalid_a=a;invalid_a[16]=INT64_MIN;
    try{snap.multiply_into(invalid_a,w,sentinel);
        throw std::runtime_error("accepted invalid eliminated A");}
    catch(const std::range_error&){}
    require(sentinel.products==771&&sentinel.original_a_reads==339&&
            w.reduced.output==before_reduced&&
            w.reduced.compact==before_compact&&
            w.narrow.output==before_narrow&&
            w.wide_output==before_wide,
            "invalid A transaction");
    try{snap.multiply_into(w.reduced.output,w,sentinel);
        throw std::runtime_error("accepted output alias");}
    catch(const std::invalid_argument&){}
    try{snap.multiply_into(w.reduced.compact,w,sentinel);
        throw std::runtime_error("accepted compact alias");}
    catch(const std::invalid_argument&){}
    require(sentinel.products==771&&w.reduced.output==before_reduced,
            "alias transaction");
    try{PreparedRight bad(s,{1});
        throw std::runtime_error("accepted bad B shape");}
    catch(const std::invalid_argument&){}
    try{PreparedRight bad(s,Values(s.k*s.n,INT64_MIN));
        throw std::runtime_error("accepted invalid B magnitude");}
    catch(const std::range_error&){}
    try{PreparedRight bad({2,513,4},Values(513*4,0));
        throw std::runtime_error("accepted large dimension");}
    catch(const std::invalid_argument&){}

    // Small wide B cannot amortize a dedicated SIMD cache; it must be
    // handled by the original exact narrow-prepared fallback instead.
    Shape tiny{16,16,16};
    Values tiny_a(tiny.m*tiny.k,I(1)<<20);
    Values tiny_b(tiny.k*tiny.n);
    for(std::size_t k=0;k<tiny.k;++k)
        for(std::size_t j=0;j<tiny.n;++j)
            tiny_b[k*tiny.n+j]=(I(1)<<20)-I(k*11+j*17);
    PreparedRight small(tiny,tiny_b);
    require(small.route()==Route::narrow_cached,
            "tiny wide B must avoid unused SIMD cache");
    Workspace tw;Stats ts;
    small.multiply_into(tiny_a,tw,ts);
    require(small.output(tw)==oracle(tiny,tiny_a,tiny_b),
            "tiny mixed-wide fallback exact");

    // Explicitly hit the 32-bit AVX2 wide kernel at signed20 extremes,
    // odd inner dimension and non-multiple-of-eight column tail.
    Shape wide_s{16,511,129};
    Values left(wide_s.m*wide_s.k,I(1)<<20);
    Values right(wide_s.k*wide_s.n,I(1)<<20);
    // Every sampled column has distinct exact content; otherwise the
    // structural selector would correctly choose V190 reduction rather
    // than exercising the new wide signed32 AVX2 implementation.
    for(std::size_t k=0;k<wide_s.k;++k)
        for(std::size_t j=0;j<wide_s.n;++j)
            right[k*wide_s.n+j]=(k+j)%3==0?
                -(I(1)<<20):
                (I(1)<<20)-I((k*131+j*17)%4093);
    PreparedRight wide_engine(wide_s,right);
    require(wide_engine.route()==Route::wide32_cached,
            "signed20 wide admission");
    Workspace ww;Stats ws;
    wide_engine.multiply_into(left,ww,ws,true);
    require(wide_engine.output(ww)==oracle(wide_s,left,right),
            "signed20 AVX2 exact 511 odd/tail");
    if(manti::matrix172::avx2_available())
        require(ws.wide_avx2&&ws.isa==32,
                "AVX2 32-bit signed64 kernel actually executed");
    const auto wide_first=wide_engine.output(ww);
    wide_engine.multiply_into(left,ww,ws,false);
    require(wide_engine.output(ww)==wide_first&&!ws.wide_avx2,
            "no-AVX2 scalar wide fallback exact");

    Shape bound{2,512,9};
    Values bound_a(bound.m*bound.k,I(1)<<20);
    Values bound_b(bound.k*bound.n,I(1)<<20);
    bound_b[0]=-(I(1)<<20);
    PreparedRight boundary(bound,bound_b);
    Workspace bw;Stats bs;
    boundary.multiply_into(bound_a,bw,bs);
    require(boundary.output(bw)==oracle(bound,bound_a,bound_b),
            "512 signed64 boundary");

    std::cout<<"GMP_cases="<<cases<<" reduction="<<reduction
             <<" narrow="<<narrow<<" wide="<<wide
             <<" wide_AVX2_cases="<<direct_wide
             <<" zero="<<zero<<" singleton="<<single
             <<" snapshot=PASS invalid=PASS 511tail=PASS 512boundary=PASS ALL_PARITY_PASS\n";
}
