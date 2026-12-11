#include "matrix.hpp"
#include "../v174/market.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace manti::matrix188;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class v=0;
        for(std::size_t k=0;k<s.k;++k)
            v+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(v.get_str());
    }
    return c;
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(188009);
    std::size_t cases=0,axis=0,dense=0,scalar=0;
    for(std::size_t m:{8u,17u,64u})
    for(std::size_t n:{8u,17u,64u})
    for(std::size_t k:{4u,9u,17u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned p=0;p<6;++p) {
        Shape s{m,k,n};Values a(m*k),b(k*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(p==1||p==3)for(std::size_t i=1;i<m;++i)
            std::copy_n(a.data(),k,a.data()+i*k);
        if(p==2||p==3)for(std::size_t j=1;j<n;++j)
            for(std::size_t q=0;q<k;++q)b[q*n+j]=b[q*n];
        if(p==4)for(std::size_t q=1;q<k;q+=2)for(std::size_t i=0;i<m;++i)a[i*k+q]=0;
        if(p==5)for(std::size_t q=1;q<k;q+=2)for(std::size_t j=0;j<n;++j)b[q*n+j]=0;
        const auto expected=oracle(s,a,b);
        Stats st,st2;
        auto got=multiply(s,a,b,st,true);
        auto got_scalar=multiply(s,a,b,st2,false);
        require(got==expected&&got_scalar==expected,"GMP parity / scalar");
        require(st.products<=std::uint64_t(m)*k*n,"product bound");
        require(st.sampled_reads<=64&&st2.sampled_reads<=64,"bounded sampling");
        require(st.route==st2.route&&st.row_matches==st2.row_matches&&st.col_matches==st2.col_matches,"stable dispatch");
        if(std::uint64_t(m)*n*k<=32768)require(!st.sampled_reads&&st.route==Route::dense,"small bypass");
        if(std::uint64_t(m)*n*k>32768&&k>=8&&(p==1||p==2||p==3))
            require(st.route==Route::exact_axis,"expected structural candidate");
        axis+=st.route==Route::exact_axis;dense+=st.route==Route::dense;++scalar;++cases;
    }
    Stats before;before.products=57;before.sampled_reads=123;
    try{multiply({2,2,2},{1,1,1},{1,1,1,1},before);throw std::runtime_error("invalid shape accepted");}
    catch(const std::invalid_argument&){}
    require(before.products==57&&before.sampled_reads==123,"shape transaction");
    try{multiply({2,2,2},{1,1,1,1},{INT64_MIN,0,0,0},before);throw std::runtime_error("invalid B accepted");}
    catch(const std::range_error&){}
    require(before.products==57&&before.sampled_reads==123,"value transaction");
    require(cases==648&&axis&&dense&&scalar==648,"coverage");
    std::cout<<"GMP_cases="<<cases<<" axis="<<axis<<" dense="<<dense
             <<" scalar="<<scalar<<" ALL_PARITY_PASS\n";
}
