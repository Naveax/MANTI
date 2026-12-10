#include "blas.hpp"
#include <gmpxx.h>
#include <random>
#include <iostream>
using namespace manti::matrix173;
void ck(bool ok){if(!ok)throw std::runtime_error("V173 parity");}
Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;
        for(std::size_t k=0;k<s.k;++k)v+=mpz_class(static_cast<long>(a[i*s.k+k]))*mpz_class(static_cast<long>(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }
    return c;
}
int main(){
    std::mt19937_64 rng(17301);unsigned cases=0,actual4=0;
    for(std::size_t m:{1u,3u,4u,5u,8u})for(std::size_t n:{1u,7u,8u,9u,17u})
    for(std::size_t k:{1u,2u,3u,16u,17u,33u,512u})
    for(I mag:{I(0),I(63),I(2047),I(8191),I(32767),I(32768),I(1)<<20})
    for(unsigned sign=0;sign<2;++sign){
        Shape s{m,k,n};Values a(m*k),b(k*n);
        for(auto& x:a)x=sign?((rng()&1)?mag:-mag):mag;
        for(auto& x:b)x=sign?((rng()&1)?mag:-mag):-mag;
        auto want=oracle(s,a,b);unsigned x=0,y=0,z=0;
        ck(multiply<2>(s,a,b,true,x)==want);
        ck(multiply<4>(s,a,b,true,y)==want);
        ck(multiply<4>(s,a,b,false,z)==want);
        ck(blas_full(s,a,b)==want);ck(z!=12);
        const bool four=manti::matrix172::avx2_available()&&m>=4&&n>=8&&k>=2&&mag<=32767&&I(k/2)*2*mag*mag<=INT32_MAX;
        ck((y==12)==four);actual4+=y==12;++cases;
    }
    unsigned isa=0;for(int mode=0;mode<2;++mode){
        try{if(mode) multiply<4>({1,1,1},{(I(1)<<20)+1},{1},true,isa);else multiply<4>({0,1,1},{},{1},true,isa);throw std::logic_error("invalid accepted");}
        catch(const std::invalid_argument&){ck(mode==0);}catch(const std::range_error&){ck(mode==1);}
    }
    ck(cases==2450);std::cout<<"GMP_cases="<<cases<<" actual_four_row="<<actual4<<"\n";
}
