#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix191;

static void require(bool ok,const char* what){
    if(!ok)throw std::runtime_error(what);
}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            mpz_class sum=0;
            for(std::size_t k=0;k<s.k;++k)
                sum+=mpz_class(long(a[i*s.k+k]))*
                     mpz_class(long(b[k*s.n+j]));
            c[i*s.n+j]=std::stoll(sum.get_str());
        }
    return c;
}
int main(){
    std::mt19937_64 rng(191101);
    std::size_t cases=0,zero=0,single=0,cached=0,wide=0,reused=0,odd=0;
    for(std::size_t m:{1u,8u,33u,64u})
    for(std::size_t k:{1u,8u,17u,64u})
    for(std::size_t n:{1u,8u,33u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned profile=0;profile<8;++profile){
        Shape s{m,k,n};
        Values a(m*k),b(k*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==1)std::fill(b.begin(),b.end(),0);
        if(profile==2){
            std::fill(b.begin(),b.end(),0);
            b[(k-1)*n]=mag;
        }
        if(profile==3)
            for(std::size_t t=1;t<k;t+=2)
                std::fill_n(b.begin()+t*n,n,0);
        if(profile==4){
            for(std::size_t t=2;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
            if(k>1)b[n]=mag;
        }
        if(profile==5){
            const std::size_t unique=std::min(n,std::size_t(4));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+(j%unique)];
        }
        if(profile==7){
            for(std::size_t t=2;t<k;t+=3)
                std::fill_n(b.begin()+t*n,n,0);
        }
        const Values expected=oracle(s,a,b);
        PreparedRight prepared(s,b);
        Stats owning,forced_scalar,bench;
        const auto got=prepared.multiply(a,owning,true);
        const auto scalar=prepared.multiply(a,forced_scalar,false);
        Workspace ws;
        prepared.multiply_into(a,ws,bench,true);
        require(got==expected&&scalar==expected&&ws.output==expected,
                "V191 GMP exact parity");
        require(bench.input_reads==a.size()&&
                bench.active_b_rows==prepared.active_b_rows()&&
                bench.right_pair_words==prepared.packed_right_elements()&&
                bench.products<=std::uint64_t(m)*k*n,
                "V191 statistics bounds");
        if(prepared.active_b_rows()==0){
            require(bench.zero_shortcut&&bench.products==0,"zero-B admission");
            ++zero;
        }else if(prepared.active_b_rows()==1){
            require(bench.singleton_shortcut&&bench.products==m*n,
                    "one-B-row admission");
            ++single;
        }
        if(prepared.has_cached_pairs()&&mag<=32767&&
           manti::matrix172::avx2_available()){
            if(!(bench.cache_used&&bench.isa>=11)){
                std::cerr<<"cache gate m="<<m<<" k="<<k<<" n="<<n
                         <<" mag="<<mag<<" profile="<<profile
                         <<" Bpacked="<<prepared.packed_right_elements()
                         <<" active="<<prepared.active_b_rows()
                         <<" cache_used="<<bench.cache_used
                         <<" isa="<<bench.isa;
                I actual_max=0;
                for(I x:a)actual_max=std::max(actual_max,x<0?-x:x);
                std::cerr<<" actual_max_a="<<actual_max
                         <<" cpu_avx2="<<manti::matrix172::avx2_available()
                         <<"\\n";
                throw std::runtime_error("available paired cache not selected");
            }
            ++cached;
        }
        if(mag==(I(1)<<20))++wide;
        if(k%2)++odd;
        prepared.multiply_into(a,ws,bench,true);
        require(ws.output==expected,"warm output parity");
        if(bench.cache_used||bench.zero_shortcut||bench.singleton_shortcut){
            require(bench.output_reused,"warm output capacity reuse");
            ++reused;
        }
        ++cases;
    }
    require(cases==1536&&zero&&single&&cached&&wide&&odd&&reused,
            "GMP coverage");

    Shape s{4,9,17};
    Values a(s.m*s.k,3),b(s.k*s.n,2);
    PreparedRight snapshot(s,b);
    const auto original=oracle(s,a,b);
    b.assign(b.size(),-3);
    Stats stats;
    require(snapshot.multiply(a,stats)==original,"immutable B snapshot");

    Workspace workspace;
    workspace.output.assign(11,919);
    workspace.packed_a.assign(9,12345);
    const auto out_before=workspace.output;
    const auto ap_before=workspace.packed_a;
    Stats before;before.products=117;before.input_reads=349;
    try{snapshot.multiply_into({1},workspace,before);
        throw std::runtime_error("invalid A shape accepted");}
    catch(const std::invalid_argument&){}
    Values invalid=a;invalid[0]=INT64_MIN;
    try{snapshot.multiply_into(invalid,workspace,before);
        throw std::runtime_error("invalid A value accepted");}
    catch(const std::range_error&){}
    require(workspace.output==out_before&&workspace.packed_a==ap_before&&
            before.products==117&&before.input_reads==349,
            "invalid input strong transaction");
    Shape alias_shape{2,2,2};
    PreparedRight alias(alias_shape,{1,2,3,4});
    Workspace aw;
    aw.output={1,2,3,4};
    try{alias.multiply_into(aw.output,aw,before);
        throw std::runtime_error("input alias accepted");}
    catch(const std::invalid_argument&){}
    require(aw.output==Values({1,2,3,4})&&before.products==117,
            "alias transaction");
    try{PreparedRight invalid_b(s,Values(s.k*s.n,INT64_MIN));
        throw std::runtime_error("invalid B accepted");}
    catch(const std::range_error&){}
    try{PreparedRight invalid_b(s,{1});
        throw std::runtime_error("invalid B shape accepted");}
    catch(const std::invalid_argument&){}
    try{PreparedRight invalid_b({2,513,2},Values(1026,0));
        throw std::runtime_error("large B dimension accepted");}
    catch(const std::invalid_argument&){}

    Shape extreme_shape{2,512,8};
    Values extreme_a(extreme_shape.m*extreme_shape.k,I(1)<<20);
    Values extreme_b(extreme_shape.k*extreme_shape.n,I(1)<<20);
    extreme_b[1]=-(I(1)<<20);
    const auto exact=oracle(extreme_shape,extreme_a,extreme_b);
    PreparedRight extreme(extreme_shape,extreme_b);
    Workspace ew;Stats es;
    extreme.multiply_into(extreme_a,ew,es,true);
    require(ew.output==exact&&!es.cache_used,"signed64 fallback boundary");
    std::cout<<"GMP_cases="<<cases<<" cached="<<cached<<" zero="<<zero
             <<" singleton="<<single<<" wide="<<wide<<" odd="<<odd
             <<" warm_reused="<<reused
             <<" snapshot=PASS invalid=PASS boundary=PASS ALL_PARITY_PASS\n";
}
