#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace manti::matrix187;
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values out(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class sum=0;
        for(std::size_t q=0;q<s.k;++q)
            sum+=mpz_class(long(a[i*s.k+q]))*mpz_class(long(b[q*s.n+j]));
        out[i*s.n+j]=std::stoll(sum.get_str());
    }
    return out;
}
int main(){
    std::mt19937_64 random(1870317);
    std::size_t cases=0,reduced=0,collision_cases=0,mutated_source=0;
    for(std::size_t m:{8u,17u,64u})
    for(std::size_t k:{4u,9u,17u,64u})
    for(std::size_t n:{8u,17u,64u})
    for(I mag:{I(63),I(1)<<20})
    for(unsigned p=0;p<3;++p){
        Shape shape{m,k,n};
        Values a(m*k);
        for(auto& x:a)x=I(random()%(2*mag+1))-mag;
        if(p){
            const std::size_t distinct=p==1?1:std::min<std::size_t>(m,4);
            for(std::size_t i=distinct;i<m;++i)
                std::copy_n(a.data()+(i%distinct)*k,k,a.data()+i*k);
        }
        const Values original=a;
        PreparedLeft prepared(shape,a);
        if(p==1)check(prepared.reduced()&&prepared.unique_rows()==1,"one repeated row");
        if(p==2)check(prepared.reduced()&&prepared.unique_rows()<=4,"four repeated rows");
        if(!p)check(!prepared.reduced(),"random identity");
        check(prepared.stored_elements()==prepared.unique_rows()*k,"owned packed size");
        // The prepared left input is a snapshot, not an alias.
        a[0]=a[0]==mag?-mag:mag;
        ++mutated_source;
        for(unsigned bcase=0;bcase<3;++bcase){
            Values b(k*n);
            for(auto& x:b)x=I(random()%(2*mag+1))-mag;
            if(bcase==2)for(std::size_t q=1;q<k;q+=2)
                std::fill_n(b.data()+q*n,n,0);
            const auto expected=oracle(shape,original,b);
            Stats st;
            const auto got=prepared.multiply(b,st,bcase!=1);
            check(got==expected,"prepared GMP parity");
            check(st.products==prepared.unique_rows()*k*n,"exact product accounting");
            check(st.b_reads==b.size()&&st.stored_elements==prepared.stored_elements(),"metadata");
            check(st.reduced==prepared.reduced(),"admission");
            check(st.reconstructed_elements==(prepared.reduced()?m*n:0),"reconstruction count");
            if(p==2&&bcase==0){
                PreparedLeft collision(shape,original,true);
                Stats cst;
                check(collision.multiply(b,cst)==expected,"hash collision safe fallback");
                ++collision_cases;
            }
            ++cases;reduced+=st.reduced;
        }
    }
    check(cases==648&&reduced>=432&&collision_cases==216&&mutated_source==216,"coverage");
    Shape s{2,2,2};Values left{1,2,1,2};
    PreparedLeft p(s,left);
    Stats st;st.products=77;st.stored_elements=99;
    try{p.multiply({1,2,3},st);throw std::logic_error("invalid B shape accepted");}
    catch(const std::invalid_argument&){}
    check(st.products==77&&st.stored_elements==99,"invalid shape transaction");
    try{p.multiply({1,2,INT64_MIN,4},st);throw std::logic_error("invalid B value accepted");}
    catch(const std::range_error&){}
    check(st.products==77&&st.stored_elements==99,"invalid value transaction");
    try{PreparedLeft bad(s,{INT64_MIN,0,0,0});throw std::logic_error("invalid A accepted");}
    catch(const std::range_error&){}
    try{PreparedLeft bad({0,2,2},{});throw std::logic_error("zero shape accepted");}
    catch(const std::invalid_argument&){}
    Stats normal;check(p.multiply({1,0,0,1},normal)==Values({1,2,1,2}),"after-error recovery");
    std::cout<<"GMP_cases="<<cases<<" reduced="<<reduced
             <<" collision="<<collision_cases<<" owned_snapshot="<<mutated_source
             <<" ALL_PARITY_PASS\n";
}
