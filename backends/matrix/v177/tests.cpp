#include "matrix.hpp"
#include "../v174/market.hpp"
#include <gmpxx.h>
#include <random>
#include <iostream>
using namespace manti::matrix177;
void ck(bool v,const char* s){if(!v)throw std::runtime_error(s);}
Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;for(std::size_t k=0;k<s.k;++k)v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }return c;
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(17701);std::size_t cases=0,zero=0,single=0,reduced=0,bypass=0;
    for(std::size_t m:{1u,7u,33u})for(std::size_t n:{1u,8u,33u})
    for(std::size_t k:{1u,3u,17u,65u})for(I mag:{I(63),I(32767),I(1)<<20})for(unsigned p=0;p<6;++p){
        Shape s{m,k,n};Values a(m*k),b(k*n);
        for(auto& v:a)v=(rng()&1)?mag:-mag;for(auto& v:b)v=(rng()&1)?mag:-mag;
        auto chosen=k/2;
        for(std::size_t q=0;q<k;++q){
            bool left=p==0||p==1||p==2||p==3||((p==4)?q%2==0:q%3!=0);
            bool right=p==0||(p==2&&q==chosen)||(p==3&&q%2==0)||(p==4&&q%2!=0)||(p==5&&q%5!=0);
            if(!left)for(std::size_t i=0;i<m;++i)a[i*k+q]=0;
            if(!right)for(std::size_t j=0;j<n;++j)b[q*n+j]=0;
        }
        auto want=oracle(s,a,b);Stats x,y,z;
        ck(multiply(s,a,b,x,true,true)==want,"adaptive");
        ck(multiply(s,a,b,y,true,false)==want,"forced");
        ck(multiply(s,a,b,z,false,false)==want,"scalar");
        auto support_count=std::size_t(0);
        for(std::size_t q=0;q<k;++q){bool l=false,r=false;for(std::size_t i=0;i<m;++i)l|=a[i*k+q]!=0;for(std::size_t j=0;j<n;++j)r|=b[q*n+j]!=0;support_count+=l&&r;}
        ck(y.active==support_count&&y.products==std::uint64_t(y.rows)*y.active*y.cols,"support accounting");
        ck(y.support_reads<=m*k+k*n,"read budget");
        if(y.support_mode==2)ck(y.active==0&&y.products==0,"zero");
        if(y.support_mode==3)ck(y.active==1&&y.products==m*n,"singleton");
        ck(manti::matrix174::eigen_full(s,a,b)==want,"Eigen");
        ck(manti::matrix174::flint_full(s,a,b)==want,"FLINT");
        ck(manti::matrix174::blas_full(s,a,b)==want,"OpenBLAS");
        zero+=y.support_mode==2;single+=y.support_mode==3;reduced+=y.support_mode==4;bypass+=x.support_mode==0;++cases;
    }
    Stats sentinel;sentinel.active=99;sentinel.products=77;
    // Even when B is all zero, invalid A must not be hidden by elimination.
    try{multiply({2,2,2},{0,0,0,(I(1)<<20)+1},{0,0,0,0},sentinel,true,false);throw std::logic_error("invalid accepted");}catch(const std::range_error&){}
    ck(sentinel.active==99&&sentinel.products==77,"transaction");
    ck(cases==648&&zero&&single&&reduced&&bypass,"coverage");
    std::cout<<"GMP_cases="<<cases<<" zero_support="<<zero<<" singleton_support="<<single<<" reduced_support="<<reduced<<" small_bypass="<<bypass<<" ALL_PARITY_PASS\n";
}
