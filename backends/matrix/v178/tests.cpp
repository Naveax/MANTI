#include "matrix.hpp"
#include "../v174/market.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
using namespace manti::matrix178;
void ck(bool v,const char* s){if(!v)throw std::runtime_error(s);}
Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;for(std::size_t k=0;k<s.k;++k)v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }return c;
}
template<class Read> void check_axis(std::size_t count,std::size_t width,Read read,const Axis& a){
    ck(a.size>=1&&a.size<=count&&a.refinements<=4&&a.checks<=8*count*width&&a.probes<=8*count+1024&&a.hash_reads<=(width+22)*count,"axis budget");
    for(std::size_t i=0;i<count;++i){
        ck(a.ids[i]<a.size&&a.reps[a.ids[i]]<=i,"axis ownership");
        for(std::size_t k=0;k<width;++k)ck(read(i,k)==read(a.reps[a.ids[i]],k),"axis exact");
    }
    if(a.exhausted){ck(a.size==count,"identity fallback");return;}
    for(std::size_t i=0;i<count;++i)for(std::size_t j=0;j<i;++j){
        bool same=true;for(std::size_t k=0;k<width;++k)same&=read(i,k)==read(j,k);
        ck((a.ids[i]==a.ids[j])==same,"complete partition");
    }
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::size_t cases=0,refined=0,full=0,axis_cases=0;
    for(std::size_t m:{8u,17u,64u})for(std::size_t n:{8u,17u,64u})
    for(std::size_t k:{17u,65u})for(I mag:{I(1),I(1000000)})for(unsigned mode=0;mode<4;++mode){
        Shape s{m,k,n};Values a(m*k,mag),b(k*n,mag);
        auto value=[&](std::size_t i,std::size_t j){
            if(mode==0)return mag+I(j==k-2?i:0);
            if(mode==1)return mag+I(j==k-2?i%4:0);
            if(mode==2)return mag+I(j==k-2-i%8?1:0);
            return mag+I(j==k-2?i/8:j==k-3?i%8:0);
        };
        for(std::size_t i=0;i<m;++i)for(std::size_t q=0;q<k;++q)a[i*k+q]=value(i,q);
        for(std::size_t j=0;j<n;++j)for(std::size_t q=0;q<k;++q)b[q*n+j]=value(j,q);
        auto readA=[&](auto i,auto q){return a[i*k+q];};
        auto readB=[&](auto j,auto q){return b[q*n+j];};
        for(bool collision:{false,true}){
            auto x=refined_axis(m,k,readA,collision),y=refined_axis(n,k,readB,collision);
            check_axis(m,k,readA,x);check_axis(n,k,readB,y);axis_cases+=2;
        }
        auto want=oracle(s,a,b);Stats x,y,z,w;
        ck(multiply(s,a,b,x,true,true)==want,"adaptive");
        ck(multiply(s,a,b,y,false,false)==want,"scalar");
        ck(axis_multiply(s,a,b,z,true,false,true)==want,"forced collision");
        ck(axis_multiply(s,a,b,w,true,false)==want,"forced axis");
        ck(manti::matrix174::eigen_full(s,a,b)==want,"Eigen");
        ck(manti::matrix174::flint_full(s,a,b)==want,"FLINT");
        ck(manti::matrix174::blas_full(s,a,b)==want,"OpenBLAS");
        ck(w.products==std::uint64_t(w.rows)*k*w.cols,"product count");
        refined+=w.refinements>0;full+=w.full_axes>0;++cases;
    }
    auto bad=[](std::size_t i,std::size_t k){return k==62?I(i):I(1);};
    auto f=refined_axis(512,64,bad,true);ck(f.exhausted&&f.full,"forced full hash budget");
    check_axis(512,64,bad,f);
    auto good=refined_axis(512,64,bad);ck(!good.exhausted&&good.size==512&&good.refinements==1,"late pivot separation");
    check_axis(512,64,bad,good);
    Stats sentinel;sentinel.refinements=7;sentinel.products=11;
    try{multiply({1,1,1},{(I(1)<<20)+1},{1},sentinel);throw std::logic_error("invalid accepted");}catch(const std::range_error&){}
    ck(sentinel.refinements==7&&sentinel.products==11,"transaction");
    ck(cases==144&&axis_cases==576&&refined&&full,"coverage");
    std::cout<<"GMP_cases="<<cases<<" axis_cases="<<axis_cases<<" refined="<<refined<<" full_hash="<<full<<" budget=PASS ALL_PARITY_PASS\n";
}
