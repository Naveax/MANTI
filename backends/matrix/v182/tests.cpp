#include "matrix.hpp"
#include "../v174/market.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
using namespace manti::matrix182;
void ck(bool v,const char* s){if(!v)throw std::runtime_error(s);}
Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;for(std::size_t k=0;k<s.k;++k)v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }return c;
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(18101);std::size_t cases=0,rank0=0,rank1=0,rank2=0,rejected=0,fractional=0;
    for(std::size_t m:{3u,9u,33u})for(std::size_t n:{1u,9u,33u})
    for(std::size_t k:{3u,8u,17u,64u})for(I mag:{I(63),I(32767),I(1)<<20})for(unsigned mode=0;mode<6;++mode){
        Shape s{m,k,n};Values a(m*k),b(k*n),u(k),v(k);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:u)x=I(rng()%(2*(mag/8)+1))-mag/8;
        for(auto& x:v)x=I(rng()%(2*(mag/8)+1))-mag/8;
        u[0]=1;u[1]=0;v[0]=0;v[1]=1;
        if(mode==1)std::fill(a.begin(),a.end(),0);
        if(mode==2)for(std::size_t i=0;i<m;++i)for(std::size_t q=0;q<k;++q)a[i*k+q]=(i==0?2:I(i%5)-2)*u[q];
        if(mode==3||mode==5){
            for(std::size_t i=0;i<m;++i)for(std::size_t q=0;q<k;++q)a[i*k+q]=i==0?2*u[q]:i==1?3*v[q]:u[q]+v[q];
            if(mode==5)++a.back();
        }
        if(mode==4){
            for(std::size_t i=0;i<m;++i)for(std::size_t q=0;q<k;++q)a[i*k+q]=q%2==0?(i%2?mag:-mag):(i%3?mag:-mag);
            // First two rows independent even at maximum allowed magnitudes.
            for(std::size_t q=0;q<k;++q){a[q]=mag;a[k+q]=q%2?-mag:mag;}
        }
        auto want=oracle(s,a,b);Stats x,y,z;
        ck(multiply(s,a,b,x,true,true)==want,"adaptive");
        ck(multiply(s,a,b,y,true,false)==want,"forced");
        ck(multiply(s,a,b,z,false,false)==want,"scalar");
        if(mode==1)ck(y.rank_mode==2&&y.rank==0,"rank0");
        if(mode==2)ck(y.rank_mode==3&&y.rank==1&&y.integer_rows==m,"rank1 integer");
        if(mode==3)ck(y.rank_mode==4&&y.rank==2&&y.integer_rows==m,"rank2 integer");
        if(mode==4)ck(y.rank_mode==4&&y.rank==2,"rank2 endpoint");
        if(mode==5)ck(y.rank_mode==1,"late reject");
        if(y.rank_mode>=3){ck(y.fast_rows+y.wide_rows==m&&y.integer_rows+y.fractional_rows==m,"reconstruct paths");}
        if(y.rank_mode>=2){
            ck(y.products==y.rank*(k+m)*n&&y.basis_products==y.rank*k*n&&y.reconstruct_products==y.rank*m*n,"account");
            ck(y.verified<=2*m*k&&y.determinant<=(std::uint64_t(1)<<41),"certificate bound");
        }
        ck(manti::matrix174::eigen_full(s,a,b)==want,"Eigen");
        ck(manti::matrix174::flint_full(s,a,b)==want,"FLINT");
        ck(manti::matrix174::blas_full(s,a,b)==want,"OpenBLAS");
        rank0+=y.rank_mode==2;rank1+=y.rank_mode==3;rank2+=y.rank_mode==4;rejected+=y.rank_mode==1;fractional+=y.integer_rows>0;++cases;
    }
    Shape e{8,512,8};Values a(e.m*e.k,I(1)<<20),b(e.k*e.n,I(1)<<20);Stats t;
    auto c=multiply(e,a,b,t,true,false);ck(c==oracle(e,a,b)&&t.rank==1,"endpoint rank1");
    for(auto x:c)ck(x==(I(1)<<49),"endpoint");
    // Primitive basis rows need not span the integer lattice: half-sum is exact.
    Shape q{3,3,2};Values qa{1,1,3,1,-1,1,1,0,2},qb{1,2,3,4,5,6};
    ck(multiply(q,qa,qb,t,true,false)==oracle(q,qa,qb)&&t.fractional_rows==1,"genuine fractional");
    Shape d{3,3,1};Values da{1,0,0,0,1,0,0,0,1},db{1,2,3};
    ck(multiply(d,da,db,t,true,false)==oracle(d,da,db)&&t.early_reject==1,"nonzero minor");
    Shape w{3,2,2};Values wa{1048576,1048575,1048575,-1048576,1048576,0},wb{1048576,1048576,1048576,-1048576};
    ck(multiply(w,wa,wb,t,true,false)==oracle(w,wa,wb)&&t.rank==2&&t.wide_rows>=1,"forced signed128 reconstruction");
    Stats sentinel;sentinel.rank=99;sentinel.products=77;
    try{multiply({2,2,2},{1,1,1,INT64_MIN},{0,0,0,0},sentinel,true,false);throw std::logic_error("invalid accepted");}catch(const std::range_error&){}
    ck(sentinel.rank==99&&sentinel.products==77,"transaction");
    ck(cases==648&&rank0&&rank1&&rank2&&rejected&&fractional,"coverage");
    std::cout<<"GMP_cases="<<cases<<" rank0="<<rank0<<" rank1="<<rank1<<" rank2="<<rank2<<" rejected="<<rejected<<" integer_fixture="<<fractional<<" endpoint=PASS ALL_PARITY_PASS\n";
}
