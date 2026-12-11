#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix189;

static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;
        for(std::size_t k=0;k<s.k;++k)
            v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }
    return c;
}
int main(){
    std::mt19937_64 rng(189017);
    std::size_t cases=0,compressed=0,uncompressed=0,reused=0;
    for(std::size_t m:{1u,8u,33u,64u})
    for(std::size_t k:{1u,8u,17u,64u})
    for(std::size_t n:{1u,8u,33u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned profile=0;profile<6;++profile){
        Shape shape{m,k,n};
        Values a(m*k),b(k*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==1||profile==2||profile==3){
            const std::size_t count=profile==1?1:profile==2?std::min(n,std::size_t(2)):std::max(std::size_t(1),n-1);
            for(std::size_t j=count;j<n;++j)
                for(std::size_t q=0;q<k;++q)b[q*n+j]=b[q*n+(j%count)];
        }
        if(profile==4)for(std::size_t q=1;q<k;q+=2)
            for(std::size_t j=0;j<n;++j)b[q*n+j]=0;
        const auto expected=oracle(shape,a,b);
        PreparedRight prepared(shape,b,profile==5);
        Stats st,scalar,fast;
        auto got=prepared.multiply(a,st,true);
        auto got_scalar=prepared.multiply(a,scalar,false);
        Workspace workspace;
        prepared.multiply_into(a,workspace,fast);
        require(got==expected&&got_scalar==expected&&workspace.output==expected,
                "GMP exact parity prepared/right/workspace");
        require(prepared.stored_elements()<=k*n&&
                prepared.unique_columns()<=n&&
                st.products<=std::uint64_t(m)*k*n&&
                fast.products==st.products,"exact bound/compact metadata");
        require(fast.reduced==st.reduced&&
                fast.reconstructed_elements==st.reconstructed_elements,
                "mode parity");
        prepared.multiply_into(a,workspace,fast);
        require(fast.reused_output&&workspace.output==expected,"warm workspace reuse");
        ++reused;
        if(prepared.reduced())++compressed;else ++uncompressed;
        ++cases;
    }
    require(cases==1152&&compressed&&uncompressed&&reused==1152,"coverage");
    Shape s{4,5,8};
    Values a(s.m*s.k,3),b(s.k*s.n,1);
    PreparedRight prepared(s,b);
    const auto expected=oracle(s,a,b);
    b.assign(b.size(),-1); // PreparedRight must own a snapshot.
    Stats st;st.products=57;st.a_reads=123;
    require(prepared.multiply(a,st)==expected,"immutable right snapshot");
    st.products=57;st.a_reads=123;
    Workspace workspace;workspace.output.assign(3,991);
    auto before=workspace.output;
    try{prepared.multiply_into(Values(1,0),workspace,st);throw std::runtime_error("wrong A shape accepted");}
    catch(const std::invalid_argument&){}
    require(st.products==57&&st.a_reads==123&&workspace.output==before,
            "shape transactional state");
    Values bad=a;bad[0]=INT64_MIN;
    try{prepared.multiply_into(bad,workspace,st);throw std::runtime_error("bad A accepted");}
    catch(const std::range_error&){}
    require(st.products==57&&workspace.output==before,"range transactional state");
    try{PreparedRight invalid(s,Values(s.k*s.n,INT64_MIN));throw std::runtime_error("bad B accepted");}
    catch(const std::range_error&){}
    try{PreparedRight invalid(s,Values(1,0));throw std::runtime_error("bad B shape accepted");}
    catch(const std::invalid_argument&){}
    Shape square{2,2,2};PreparedRight alias(square,{1,0,0,1});
    Workspace aliased;aliased.output={1,2,3,4};
    try{alias.multiply_into(aliased.output,aliased,st);throw std::runtime_error("alias accepted");}
    catch(const std::invalid_argument&){}
    require(aliased.output==Values({1,2,3,4})&&st.products==57,"alias transaction");
    std::cout<<"GMP_cases="<<cases<<" compressed="<<compressed
             <<" uncompressed="<<uncompressed<<" workspace_reused="<<reused
             <<" ALL_PARITY_PASS\n";
}
