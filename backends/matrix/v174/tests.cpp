#include "market.hpp"
#include <gmpxx.h>
#include <random>
#include <iostream>
using namespace manti::matrix174;
void ck(bool v,const char* s){if(!v)throw std::runtime_error(s);}
Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;for(std::size_t k=0;k<s.k;++k)v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }return c;
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(17401);std::size_t cases=0;
    for(std::size_t m:{1u,3u,8u,17u})for(std::size_t n:{1u,7u,8u,19u})
    for(std::size_t k:{1u,3u,16u,33u,512u})for(I mag:{I(0),I(63),I(32767),I(1)<<20})
    for(unsigned p=0;p<4;++p){
        Shape s{m,k,n};Values a(m*k),b(k*n);
        for(auto& v:a)v=(rng()&1)?mag:-mag;for(auto& v:b)v=(rng()&1)?mag:-mag;
        if(p&1)for(std::size_t i=1;i<m;++i)std::copy_n(a.data(),k,a.data()+i*k);
        if(p&2)for(std::size_t j=1;j<n;++j)for(std::size_t q=0;q<k;++q)b[q*n+j]=b[q*n];
        auto ref=oracle(s,a,b);Stats x,y,z;
        ck(multiply(s,a,b,x)==ref,"MANTI");ck(multiply(s,a,b,y,false)==ref,"scalar");
        ck(multiply(s,a,b,z,true,true)==ref,"forced hash collision");
        ck(x.rows==z.rows&&x.cols==z.cols&&x.products==z.products,"collision accounting");
        ck(!(p&1)||x.rows==1,"row dedup");ck(!(p&2)||x.cols==1,"column dedup");
        ck(eigen_full(s,a,b)==ref,"Eigen");ck(flint_full(s,a,b)==ref,"FLINT");ck(blas_full(s,a,b)==ref,"OpenBLAS");++cases;
    }
    ck(cases==1280,"count");Stats st{7,8,9,10};
    try{multiply({1,1,1},{(I(1)<<20)+1},{1},st);throw std::logic_error("invalid input accepted");}catch(const std::range_error&){}
    ck(st.rows==7&&st.cols==8&&st.products==9&&st.isa==10,"transaction");
    std::cout<<"GMP_cases="<<cases<<" ALL_PARITY_PASS\n";
}
