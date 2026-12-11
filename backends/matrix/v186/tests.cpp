#include "matrix.hpp"
#include "../v174/market.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
using namespace manti::matrix186;
void ck(bool x,const char* s){if(!x)throw std::runtime_error(s);}
Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;for(std::size_t k=0;k<s.k;++k)v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }return c;
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(18301);std::size_t cases=0,compact=0,reduced=0,zero=0;
    for(std::size_t m:{8u,17u,64u})for(std::size_t n:{8u,17u,64u})
    for(std::size_t k:{4u,9u,17u,64u})for(I mag:{I(63),I(32767),I(1)<<20})for(unsigned p=0;p<6;++p){
        Shape s{m,k,n};Values a(m*k),b(k*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        auto base=p==0?k:p==1?std::size_t(0):p==2?std::size_t(1):k/2;
        // Active slices are nonzero by construction. Repetition is hidden
        // by distinct entries in B-zero slices, and vice versa.
        if(p!=0){
            for(std::size_t q=0;q<k;++q){
                if(q<base){
                    for(std::size_t i=0;i<m;++i)if(p>=3)a[i*k+q]=I(1+i%(p==3?1:4));
                    if(p>=4)for(std::size_t j=0;j<n;++j)b[q*n+j]=I(1+j%(p==4?1:4));
                    a[q]=1;b[q*n]=1;
                }else if(q%2){for(std::size_t i=0;i<m;++i)a[i*k+q]=0;}
                else{for(std::size_t j=0;j<n;++j)b[q*n+j]=0;}
            }
        }
        auto expected=oracle(s,a,b);Stats x,y,z,w;
        auto meta=manti::matrix185::inspect(s,a,b);auto ref=manti::matrix177::support(s,a,b);auto bounds=manti::matrix176::validate(s,a,b);
        ck(meta.bounds.a==bounds.a&&meta.bounds.b==bounds.b,"bounds parity");
        ck(meta.support.size==ref.size&&meta.support.indices==ref.indices&&meta.support.reads==a.size()+b.size(),"metadata parity");
        manti::matrix183::Stats old; manti::matrix184::Stats projected; ck(manti::matrix184::multiply(s,a,b,projected,true,false)==expected,"V184 parity"); ck(manti::matrix185::multiply(s,a,b,old,true,false)==expected,"V185 parity");ck(manti::matrix183::multiply(s,a,b,old,true,false)==expected,"V183 parity");
        ck(manti::matrix186::multiply(s,a,b,x,true,true)==expected,"adaptive");
        ck(manti::matrix186::multiply(s,a,b,y,true,false)==expected,"forced");
        ck(manti::matrix186::multiply(s,a,b,z,false,false)==expected,"scalar");
        ck(manti::matrix186::multiply(s,a,b,w,true,false,true)==expected,"forced collision");
        if(p==1)ck(y.support_mode==2&&y.products==0,"zero");
        if(p==2)ck(y.support_mode==3&&y.active==1,"singleton");
        if(p>=3){
            ck(y.support_mode==4&&y.active==base&&y.compact_mode==3,"compact reduction");
            ck(y.packed_a==y.compact_rows*base&&y.packed_b==base*y.compact_cols,"projected packing");
            ck(y.compact_rows<m&&y.compact_products==y.compact_rows*base*y.compact_cols&&y.compact_products<y.products,"exact products");
            ck(y.compact_checks<=8*(m+n)*base&&y.compact_probes<=8*(m+n)+2048&&y.compact_hash<=(m+n)*(base+22),"budget");
        }
        ck(manti::matrix174::eigen_full(s,a,b)==expected,"Eigen");
        ck(manti::matrix174::flint_full(s,a,b)==expected,"FLINT");
        ck(manti::matrix174::blas_full(s,a,b)==expected,"OpenBLAS");
        compact+=y.compact_mode!=0;reduced+=y.compact_mode==3;zero+=y.support_mode==2;++cases;
    }
    // Active k are 0 and 1; discarded input is still range checked.
    Stats sentinel;sentinel.products=77;sentinel.compact_products=99;
    try{manti::matrix186::multiply({2,4,2},{1,1,0,INT64_MIN,1,1,0,0},{1,1,1,1,0,0,0,0},sentinel,true,false);throw std::logic_error("invalid accepted");}catch(const std::range_error&){}
    ck(sentinel.products==77&&sentinel.compact_products==99,"transaction");
    // Range checking must not be skipped for zero-contribution B slices.
    try{manti::matrix186::multiply({2,4,2},{1,0,0,0,1,0,0,0},{1,1,0,0,INT64_MAX,0,0,0},sentinel,true,false);throw std::logic_error("invalid B accepted");}catch(const std::range_error&){}
    ck(sentinel.products==77&&sentinel.compact_products==99,"transaction B");
    try{manti::matrix185::inspect({0,1,1},{},{0});throw std::logic_error("invalid shape accepted");}catch(const std::invalid_argument&){}
    ck(cases==648&&compact&&reduced&&zero,"coverage");
    std::cout<<"GMP_cases="<<cases<<" compact="<<compact<<" reduced="<<reduced<<" zero="<<zero<<" ALL_PARITY_PASS\n";
}
