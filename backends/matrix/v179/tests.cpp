#include "matrix.hpp"
#include "../v174/market.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
using namespace manti::matrix179;
void ck(bool v,const char* s){if(!v)throw std::runtime_error(s);}
Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;for(std::size_t k=0;k<s.k;++k)v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }return c;
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(17901);std::size_t cases=0,grouped=0,wide=0,cancel=0;
    for(std::size_t m:{1u,9u,33u})for(std::size_t n:{1u,9u,33u})
    for(std::size_t k:{2u,8u,17u,64u})for(I mag:{I(63),I(32767),I(1)<<20})for(unsigned p=0;p<5;++p){
        Shape s{m,k,n};Values a(m*k),b(k*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(p!=0){
            auto count=p==1||p==2?std::size_t(1):std::max<std::size_t>(1,k/(p==3?2:4));
            for(std::size_t i=0;i<m;++i)for(std::size_t j=count;j<k;++j)a[i*k+j]=a[i*k+j%count];
            if(p==1)std::fill(b.begin(),b.end(),mag);
            if(p==2){
                std::fill(b.begin(),b.end(),0);
                for(std::size_t j=0;j<n;++j){b[j]=mag;b[n+j]=-mag;}
            }
        }
        auto want=oracle(s,a,b);Stats x,y,z,w;
        ck(multiply(s,a,b,x,true,true)==want,"adaptive");
        ck(multiply(s,a,b,y,true,false)==want,"forced");
        ck(multiply(s,a,b,z,false,false)==want,"scalar");
        ck(multiply(s,a,b,w,true,false,true)==want,"forced collision");
        if(p!=0)ck(y.group_mode==2,"forced grouped");
        if(y.group_mode==2){
            ck(y.groups<k&&y.active_groups<=y.groups&&y.products==m*y.active_groups*n,"product accounting");
            if(p==1)ck(y.aggregate_max==I(k)*mag,"wide aggregate");
            if(p==2)ck(y.active_groups==0&&y.products==0,"cancelled aggregate");
            ++grouped;wide+=y.aggregate_max>(I(1)<<20);cancel+=y.active_groups==0;
        }
        ck(manti::matrix174::eigen_full(s,a,b)==want,"Eigen");
        ck(manti::matrix174::flint_full(s,a,b)==want,"FLINT");
        ck(manti::matrix174::blas_full(s,a,b)==want,"OpenBLAS");
        ++cases;
    }
    // Maximal contracted inner dimension, exact endpoint 2^49.
    Shape edge{8,512,8};Values a(edge.m*edge.k,I(1)<<20),b(edge.k*edge.n,I(1)<<20);Stats t;
    auto c=multiply(edge,a,b,t,true,false);
    ck(c==oracle(edge,a,b)&&t.groups==1&&t.aggregate_max==(I(1)<<29),"endpoint");
    for(auto x:c)ck(x==(I(1)<<49),"signed64 endpoint");
    std::fill(b.begin(),b.end(),-(I(1)<<20));ck(multiply(edge,a,b,t,true,false)==oracle(edge,a,b),"negative endpoint");
    Stats sentinel;sentinel.products=77;sentinel.groups=99;
    try{multiply({2,2,2},{1,1,1,1},{0,0,0,(I(1)<<20)+1},sentinel,true,false);throw std::logic_error("invalid accepted");}catch(const std::range_error&){}
    ck(sentinel.products==77&&sentinel.groups==99,"transaction");
    ck(cases==540&&grouped&&wide&&cancel,"coverage");
    std::cout<<"GMP_cases="<<cases<<" grouped="<<grouped<<" wide_aggregate="<<wide<<" cancelled="<<cancel<<" endpoint=PASS ALL_PARITY_PASS\n";
}
