#include "matrix.hpp"
#include "../v174/market.hpp"
#include <gmpxx.h>
#include <random>
#include <iostream>
using namespace manti::matrix176;
void ck(bool v,const char* s){if(!v)throw std::runtime_error(s);}
Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;for(std::size_t k=0;k<s.k;++k)v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }return c;
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(17601);std::size_t cases=0,bypasses=0,reductions=0,exhaustions=0;
    for(std::size_t m:{1u,7u,16u,65u})for(std::size_t n:{1u,8u,17u,128u})
    for(std::size_t k:{1u,3u,17u,65u})for(I mag:{I(0),I(63),I(32767),I(1)<<20})for(unsigned p=0;p<4;++p){
        Shape s{m,k,n};Values a(m*k),b(k*n);
        for(auto& v:a)v=(rng()&1)?mag:-mag;for(auto& v:b)v=(rng()&1)?mag:-mag;
        if(p&1)for(std::size_t i=1;i<m;++i)std::copy_n(a.data(),k,a.data()+i*k);
        if(p&2)for(std::size_t j=1;j<n;++j)for(std::size_t q=0;q<k;++q)b[q*n+j]=b[q*n];
        auto ref=oracle(s,a,b);Stats x,y,z,w;
        ck(multiply(s,a,b,x,true,true)==ref,"adaptive");
        ck(multiply(s,a,b,y,true,false)==ref,"always");
        ck(multiply(s,a,b,z,false,false)==ref,"scalar");
        ck(multiply(s,a,b,w,true,false,true)==ref,"collision");
        ck(x.products==x.rows*k*x.cols&&y.products==y.rows*k*y.cols,"account");
        ck(!(p&1)||y.rows==1,"row dedup");ck(!(p&2)||y.cols==1,"col dedup");
        ck(manti::matrix174::eigen_full(s,a,b)==ref,"Eigen");
        ck(manti::matrix174::flint_full(s,a,b)==ref,"FLINT");
        ck(manti::matrix174::blas_full(s,a,b)==ref,"OpenBLAS");
        bypasses+=x.mode==0;reductions+=x.mode==2;exhaustions+=w.exhausted;++cases;
    }
    // Distinct rows share all sampled elements and long common prefixes.
    auto adversarial=sampled_axis(512,64,[](std::size_t i,std::size_t k){return k==62?I(i):I(0);},true);
    ck(adversarial.exhausted&&adversarial.size==512&&adversarial.checks<=8*512*64,"bounded collision");
    for(std::size_t i=0;i<512;++i)ck(adversarial.ids[i]==i&&adversarial.reps[i]==i,"identity fallback");
    Shape s{64,65,128};Values a(s.m*s.k),b(s.k*s.n);
    for(std::size_t i=0;i<s.m;++i)a[i*s.k+63]=I(i);
    for(std::size_t j=0;j<s.n;++j)b[63*s.n+j]=I(j);
    Stats t;ck(multiply(s,a,b,t,true,false,true)==oracle(s,a,b),"end-to-end exhausted");
    ck(t.exhausted>0,"end-to-end budget");
    Stats sentinel{7,8,9,10,2,3,4,5};
    try{multiply({1,1,1},{(I(1)<<20)+1},{1},sentinel);throw std::logic_error("invalid accepted");}catch(const std::range_error&){}
    ck(sentinel.rows==7&&sentinel.cols==8&&sentinel.products==9&&sentinel.isa==10&&sentinel.mode==2&&sentinel.checks==3&&sentinel.probes==4&&sentinel.exhausted==5,"transaction");
    ck(cases==1024&&bypasses&&reductions,"coverage");
    std::cout<<"GMP_cases="<<cases<<" adaptive_bypass="<<bypasses<<" adaptive_reduced="<<reductions<<" forced_axis_exhaustions="<<exhaustions<<" adversarial_budget=PASS ALL_PARITY_PASS\n";
}
