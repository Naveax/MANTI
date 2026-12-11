#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix197;

static void require(bool ok,const char* why){
    if(!ok)throw std::runtime_error(why);
}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values out(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            mpz_class sum=0;
            for(std::size_t k=0;k<s.k;++k)
                sum+=mpz_class(long(a[i*s.k+k]))*
                     mpz_class(long(b[k*s.n+j]));
            out[i*s.n+j]=std::stoll(sum.get_str());
        }
    return out;
}
int main(){
    std::mt19937_64 rng(197101);
    std::size_t cases=0,zeros=0,singletons=0,sparse=0,legacy=0,simd=0;
    for(std::size_t m:{1u,8u,33u,64u})
    for(std::size_t k:{1u,8u,17u,64u})
    for(std::size_t n:{1u,8u,33u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned profile=0;profile<8;++profile){
        Shape s{m,k,n};
        Values a(m*k),b(k*n);
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        for(I& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==1)std::fill(b.begin(),b.end(),0);
        if(profile==2){
            std::fill(b.begin(),b.end(),0);
            b[(k-1)*n]=mag;
        }
        if(profile==3){
            const std::size_t active=std::min(
                k,std::max(std::size_t(2),k/4));
            for(std::size_t t=active;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==4||profile==5){
            const auto unique=std::min(n,std::size_t(4));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+(j%unique)];
        }
        if(profile==5)
            for(std::size_t t=k/2;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        if(profile==6)
            for(std::size_t t=7;t<k;t+=8)
                std::fill_n(b.begin()+t*n,n,0);
        if(profile==7){
            const auto unique=std::min(n,std::size_t(8));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+(j%unique)];
        }
        const auto expected=oracle(s,a,b);
        PreparedRight prepared(s,b);
        Stats st,own,forced;
        Workspace w;
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==expected,
                "V197 GMP exact workspace");
        const auto owned=prepared.multiply(a,own,true);
        prepared.multiply_into(a,w,forced,false);
        require(owned==expected&&prepared.output(w)==expected,
                "V197 GMP exact owning/scalar");
        require(st.original_a_reads==a.size()&&
                st.products<=std::uint64_t(m)*k*n&&
                st.retained_right_payload_bytes==
                    prepared.right_payload_bytes()&&
                st.workspace_capacity_bytes==
                    PreparedRight::workspace_capacity_bytes(w)&&
                st.route==prepared.route(),
                "V197 metadata");
        if(st.route==Route::zero_b){
            ++zeros;
            require(st.products==0&&st.exact_support,
                    "zero B exact shortcut");
        }else if(st.route==Route::singleton_b){
            ++singletons;
            require(st.products==m*n&&st.exact_support,
                    "singleton B exact shortcut");
        }else if(st.route==Route::sparse_stream){
            ++sparse;
            require(st.exact_support&&st.active_b_rows*2<=k,
                    "sparse B support proof");
            if(st.sparse_avx2)++simd;
        }else{
            ++legacy;
            require(!st.exact_support,"legacy branch metadata");
        }
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto next=oracle(s,a,b);
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==next,
                "V197 fresh A after reused B");
        ++cases;
    }
    // Other independent random fixtures may also have zero/singleton B,
    // especially k=n=1. The required profiles establish a MINIMUM.
    require(cases==1536&&zeros>=192&&singletons>=192&&
            sparse>0&&legacy>0&&simd>0,
            "V197 GMP coverage");

    Shape s{65,511,63};
    Values a(s.m*s.k),b(s.k*s.n,0);
    for(std::size_t i=0;i<a.size();++i)
        a[i]=(i%3==0)?-(I(1)<<20):(I(1)<<20);
    for(std::size_t k=0;k<128;++k)
        for(std::size_t j=0;j<s.n;++j)
            b[k*s.n+j]=(k+j)%7==0?
                -(I(1)<<20):
                (I(1)<<20)-I((k*17+j*13)%1021);
    PreparedRight engine(s,b);
    require(engine.route()==Route::sparse_stream,
            "wide signed20 L1-budget sparse B selected");
    const auto expected=oracle(s,a,b);
    b.assign(b.size(),-17);
    Workspace w;Stats st;
    engine.multiply_into(a,w,st,true);
    require(engine.output(w)==expected&&st.active_b_rows==128,
            "odd k/n sparse signed20 exact and B snapshot");
    if(manti::matrix172::avx2_available())
        require(st.sparse_avx2&&st.isa==37,
                "4/2/1 rows, odd tail sparse AVX2 executed");
    const auto prior=w.output;
    engine.multiply_into(a,w,st,false);
    require(!st.sparse_avx2&&engine.output(w)==expected&&
            w.output==prior,
            "force scalar exact signed64 sparse fallback");
    Stats sentinel;sentinel.products=733;
    sentinel.original_a_reads=339;
    const auto before=w.output;
    try{engine.multiply_into({1},w,sentinel);
        throw std::runtime_error("A shape accepted");}
    catch(const std::invalid_argument&){}
    Values invalid_a=a;
    invalid_a[s.k-1]=INT64_MIN; // B eliminated inner coordinate
    try{engine.multiply_into(invalid_a,w,sentinel);
        throw std::runtime_error("invalid eliminated A accepted");}
    catch(const std::range_error&){}
    try{engine.multiply_into(w.output,w,sentinel);
        throw std::runtime_error("output alias accepted");}
    catch(const std::invalid_argument&){}
    try{engine.multiply_into(w.legacy.output,w,sentinel);
        throw std::runtime_error("legacy alias accepted");}
    catch(const std::invalid_argument&){}
    require(w.output==before&&sentinel.products==733&&
            sentinel.original_a_reads==339,
            "invalid/alias transactional");

    // Fast shortcut on B=0 still validates every original A coordinate.
    Shape zero_s{4,17,33};
    Values za(zero_s.m*zero_s.k,0),zb(zero_s.k*zero_s.n,0);
    PreparedRight zero_engine(zero_s,zb);
    require(zero_engine.route()==Route::zero_b&&
            zero_engine.right_payload_bytes()==0,
            "zero-B route no retained B allocation");
    Workspace zw;Stats zs;
    zero_engine.multiply_into(za,zw,zs);
    require(zero_engine.output(zw)==oracle(zero_s,za,zb),
            "zero exact");
    za[4]=INT64_MIN;
    try{zero_engine.multiply_into(za,zw,zs);
        throw std::runtime_error("zero B skipped A validation");}
    catch(const std::range_error&){}

    // Active B at the LAST inner coordinate, all 20-bit values.
    Values sb(zero_s.k*zero_s.n,0),sa(zero_s.m*zero_s.k,-(I(1)<<20));
    for(std::size_t j=0;j<zero_s.n;++j)
        sb[(zero_s.k-1)*zero_s.n+j]=
            (j%2)?-(I(1)<<20):(I(1)<<20);
    PreparedRight single_engine(zero_s,sb);
    require(single_engine.route()==Route::singleton_b,
            "last-row singleton");
    Workspace sw;Stats ss;
    single_engine.multiply_into(sa,sw,ss);
    require(single_engine.output(sw)==oracle(zero_s,sa,sb),
            "last-row signed64 singleton");

    // A four-period exact B with half its inner rows zero must stay
    // on V196's already-proven direct-output SIMD, not generic sparse.
    Shape periodic_s{33,32,64};
    Values periodic_b(periodic_s.k*periodic_s.n,0),
           periodic_a(periodic_s.m*periodic_s.k,3);
    for(std::size_t k=0;k<8;++k)
        for(std::size_t j=0;j<periodic_s.n;++j)
            periodic_b[k*periodic_s.n+j]=I(13*k+7*(j%4)+1);
    PreparedRight periodic(periodic_s,periodic_b);
    require(periodic.route()==Route::previous196,
            "preserve exact periodic four-column V196 path");
    Workspace pw;Stats ps;
    periodic.multiply_into(periodic_a,pw,ps);
    require(periodic.output(pw)==
                oracle(periodic_s,periodic_a,periodic_b),
            "periodic fallback exact");

    try{PreparedRight bad(zero_s,{1});
        throw std::runtime_error("invalid B shape accepted");}
    catch(const std::invalid_argument&){}
    zb[2*zero_s.n+7]=INT64_MIN;
    try{PreparedRight bad(zero_s,zb);
        throw std::runtime_error("invalid B magnitude accepted");}
    catch(const std::range_error&){}
    try{PreparedRight bad({513,2,2},Values(4,0));
        throw std::runtime_error("oversize B accepted");}
    catch(const std::invalid_argument&){}

    Shape boundary{2,512,9};
    Values max_a(boundary.m*boundary.k,I(1)<<20),
           max_b(boundary.k*boundary.n,I(1)<<20);
    max_b[0]=-(I(1)<<20);
    PreparedRight max_case(boundary,max_b);
    Workspace mw;Stats ms;
    max_case.multiply_into(max_a,mw,ms);
    require(max_case.output(mw)==oracle(boundary,max_a,max_b),
            "512 signed64 bound parity");

    std::cout<<"GMP_cases="<<cases<<" zero="<<zeros
             <<" singleton="<<singletons
             <<" sparse="<<sparse<<" legacy="<<legacy
             <<" sparse_AVX2="<<simd
             <<" k511n63=PASS periodic_preserved=PASS"
             <<" invalid=PASS k512=PASS ALL_PARITY_PASS\n";
}
