#include "matrix.hpp"
#include "../v174/market.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
using namespace manti::matrix180;
void ck(bool v,const char* s){if(!v)throw std::runtime_error(s);}
Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;for(std::size_t k=0;k<s.k;++k)v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }return c;
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(18001);std::size_t cases=0,grouped=0,wide=0,cancel=0;
    for(std::size_t m:{1u,9u,33u})for(std::size_t n:{1u,9u,33u})
    for(std::size_t k:{2u,8u,17u,64u})for(I mag:{I(63),I(32767),I(1)<<20})for(unsigned mode=0;mode<6;++mode){
        Shape s{m,k,n};Values a(m*k),b(k*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(mode){
            const auto g=mode<=3?std::size_t(1):std::max<std::size_t>(1,k/4);
            for(std::size_t i=0;i<m;++i)for(std::size_t j=0;j<k;++j){
                const I primitive=i==0?1:I((i+j%g)%3)-1;
                I scale=mode==1?(j%2?-1:1):mode==3?mag:I(1+j%7);
                if(mode==2||mode==4||mode==5)if(j%2)scale=-scale;
                if(mode==5&&j%5==0)scale=0;
                a[i*k+j]=primitive*scale;
            }
            if(mode==2){std::fill(b.begin(),b.end(),0);for(std::size_t j=0;j<n;++j){b[j]=2;b[n+j]=1;}}
            if(mode==3)std::fill(b.begin(),b.end(),mag);
        }
        auto want=oracle(s,a,b);Stats x,y,z,w;
        ck(multiply(s,a,b,x,true,true)==want,"adaptive");
        ck(multiply(s,a,b,y,true,false)==want,"forced");
        ck(multiply(s,a,b,z,false,false)==want,"scalar");
        ck(multiply(s,a,b,w,true,false,true)==want,"collision");
        if(mode>=1&&mode<=3)ck(y.proportional_mode==2&&y.primitive_groups==1,"proportional group");
        if(y.proportional_mode==2){
            ck(y.products==m*y.primitive_active*n,"product count");
            if(mode==2)ck(y.primitive_active==0,"weighted cancellation");
            ++grouped;wide+=y.wide;cancel+=!y.primitive_active;
        }
        ck(manti::matrix174::eigen_full(s,a,b)==want,"Eigen");
        ck(manti::matrix174::flint_full(s,a,b)==want,"FLINT");
        ck(manti::matrix174::blas_full(s,a,b)==want,"OpenBLAS");
        ++cases;
    }
    Shape edge{8,512,8};Values a(edge.m*edge.k,I(1)<<20),b(edge.k*edge.n,I(1)<<20);Stats t;
    auto c=multiply(edge,a,b,t,true,false);
    ck(c==oracle(edge,a,b)&&t.primitive_groups==1&&t.wide&&t.primitive_max==(I(1)<<49),"wide endpoint");
    for(auto x:c)ck(x==(I(1)<<49),"signed endpoint");
    std::fill(b.begin(),b.end(),-(I(1)<<20));ck(multiply(edge,a,b,t,true,false)==oracle(edge,a,b),"negative endpoint");
    Stats sentinel;sentinel.products=77;sentinel.primitive_groups=99;
    try{multiply({2,2,2},{1,1,1,INT64_MIN},{0,0,0,0},sentinel,true,false);throw std::logic_error("invalid accepted");}catch(const std::range_error&){}
    ck(sentinel.products==77&&sentinel.primitive_groups==99,"transaction");
    ck(cases==648&&grouped&&wide&&cancel,"coverage");
    std::cout<<"GMP_cases="<<cases<<" proportional_groups="<<grouped<<" wide="<<wide<<" cancelled="<<cancel<<" endpoint=PASS ALL_PARITY_PASS\n";
}
