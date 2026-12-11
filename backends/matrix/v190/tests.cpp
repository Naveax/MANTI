#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix190;

static void require(bool yes,const char* message){
    if(!yes)throw std::runtime_error(message);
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
    std::mt19937_64 rng(190101);
    std::size_t cases=0,zero=0,support=0,column=0,scalar=0,auto_simd=0,reuse=0;
    for(std::size_t m:{1u,7u,33u,64u})
    for(std::size_t k:{1u,8u,17u,64u})
    for(std::size_t n:{1u,8u,33u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned p=0;p<8;++p){
        Shape shape{m,k,n};
        Values a(m*k),b(k*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(p==1)std::fill(b.begin(),b.end(),0);
        if(p==2){
            for(std::size_t t=1;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
            b[0]=mag;
        }
        if(p==3||p==4)for(std::size_t t=1;t<k;t+=2)
            std::fill_n(b.begin()+t*n,n,0);
        if(p==4||p==5){
            const std::size_t count=std::min(n,std::size_t(4));
            for(std::size_t j=count;j<n;++j)
                for(std::size_t t=0;t<k;++t)b[t*n+j]=b[t*n+(j%count)];
        }
        if(p==7){
            for(std::size_t t=0;t+1<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
            b[(k-1)*n]=mag;
        }
        const auto expected=oracle(shape,a,b);
        PreparedRight prepared(shape,b,p==6);
        Stats owning,scalar_stats,automatic;
        const auto out=prepared.multiply(a,owning,true);
        const auto no_simd=prepared.multiply(a,scalar_stats,false);
        Workspace work_scalar,work_auto;
        prepared.multiply_scalar_into(a,work_scalar,scalar_stats);
        prepared.multiply_auto_into(a,work_auto,automatic,true);
        if(p==1||p==2||p==7)
            require(automatic.scalar_workspace,"zero/one-row structural dispatch");
        if(p==5&&k>=8)
            require(!automatic.scalar_workspace,"dense support must retain owning kernel");
        require(out==expected&&no_simd==expected&&
                work_scalar.output==expected&&work_auto.output==expected,
                "GMP prepared-right exact parity");
        require(prepared.active_rows()<=k&&prepared.unique_columns()<=n&&
                prepared.stored_elements()<=k*n&&
                owning.products==std::uint64_t(m)*prepared.active_rows()*
                                 prepared.unique_columns()&&
                scalar_stats.products==owning.products&&
                automatic.products==owning.products,"product/storage bounds");
        require(owning.active_k==prepared.active_rows()&&
                owning.stored_elements==prepared.stored_elements()&&
                owning.support_elided==prepared.support_elided()&&
                owning.columns_elided==prepared.columns_elided(),
                "metadata consistency");
        if(p==1){
            require(prepared.active_rows()==0&&owning.products==0,
                    "exact zero B path");
            ++zero;
        }
        if(prepared.support_elided())++support;
        if(prepared.columns_elided())++column;
        if(automatic.scalar_workspace)++scalar;
        else ++auto_simd;
        prepared.multiply_scalar_into(a,work_scalar,scalar_stats);
        require(scalar_stats.reused_output&&work_scalar.output==expected,
                "reused scalar workspace");
        ++reuse;++cases;
    }
    require(cases==1536&&zero==192&&support&&column&&scalar&&auto_simd&&
            reuse==cases,"coverage counters");

    // The snapshot remains valid after caller mutates or releases original B.
    Shape s{4,6,9};
    Values a(s.m*s.k,3),b(s.k*s.n,1);
    for(std::size_t j=0;j<s.n;++j)b[1*s.n+j]=0;
    PreparedRight prepared(s,b);
    const auto snapshot=oracle(s,a,b);
    b.assign(b.size(),-1);
    Stats result_stats;
    require(prepared.multiply(a,result_stats)==snapshot,"immutable B snapshot");

    // Reject bad A even when B is identically zero or the bad A coordinate
    // would have belonged to a mathematically eliminated inner axis.
    PreparedRight no_work({2,3,4},Values(12,0));
    Workspace workspace;
    workspace.output={701,702,703};
    workspace.compact={401,402};
    auto saved_output=workspace.output,saved_compact=workspace.compact;
    Stats st;st.products=123;st.a_reads=77;
    try{no_work.multiply_auto_into({1,2},workspace,st);
        throw std::runtime_error("accepted wrong A shape");}
    catch(const std::invalid_argument&){}
    require(workspace.output==saved_output&&workspace.compact==saved_compact&&
            st.products==123&&st.a_reads==77,"shape transaction");
    try{no_work.multiply_auto_into({INT64_MIN,0,0,0,0,0},workspace,st);
        throw std::runtime_error("accepted out-of-range A");}
    catch(const std::range_error&){}
    require(workspace.output==saved_output&&workspace.compact==saved_compact&&
            st.products==123&&st.a_reads==77,"range transaction");
    try{no_work.multiply_scalar_into(workspace.output,workspace,st);
        throw std::runtime_error("accepted aliasing output");}
    catch(const std::invalid_argument&){}
    try{no_work.multiply_auto_into(workspace.compact,workspace,st);
        throw std::runtime_error("accepted aliasing compact");}
    catch(const std::invalid_argument&){}
    require(workspace.output==saved_output&&workspace.compact==saved_compact&&
            st.products==123,"alias transaction");
    try{PreparedRight invalid({2,3,4},{INT64_MIN,0,0,0,0,0,0,0,0,0,0,0});
        throw std::runtime_error("accepted bad B");}
    catch(const std::range_error&){}
    try{PreparedRight invalid({2,3,4},{1});
        throw std::runtime_error("accepted bad B shape");}
    catch(const std::invalid_argument&){}
    try{PreparedRight invalid({2,513,4},Values(513*4,0));
        throw std::runtime_error("accepted bad B dimension");}
    catch(const std::invalid_argument&){}

    Shape boundary{2,512,3};
    Values left(boundary.m*boundary.k,I(1)<<20);
    Values right(boundary.k*boundary.n);
    right[0]=I(1)<<20;
    right[(boundary.k-1)*boundary.n+2]=-(I(1)<<20);
    PreparedRight extreme(boundary,right,true);
    auto exact=oracle(boundary,left,right);
    Workspace extreme_work;
    Stats e;
    require(extreme.multiply(left,e,false)==exact&&
            (extreme.multiply_scalar_into(left,extreme_work,e),
             extreme_work.output==exact),"512 / signed64 boundaries");
    std::cout<<"GMP_cases="<<cases<<" zero="<<zero<<" support="<<support
             <<" column="<<column<<" auto_scalar="<<scalar
             <<" auto_dense="<<auto_simd<<" reused="<<reuse
             <<" boundary=PASS transactional=PASS ALL_PARITY_PASS\n";
}
