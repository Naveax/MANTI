#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <limits>
using namespace manti::matrix222;
static void require(bool x,const char* s){if(!x)throw std::runtime_error(s);}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class z=0;
        for(std::size_t k=0;k<s.k;++k)z+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(z.get_str());
    }
    return c;
}
int main(){
    std::size_t cases=0,forced=0,rejects=0,fallbacks=0;
    for(Shape s:{Shape{16,16,16},Shape{17,19,24},Shape{31,32,32}})
    for(unsigned p:{4u,8u})for(bool sparse:{false,true})for(bool wide:{false,true}){
        Values a(s.m*s.k),b(s.k*s.n,0);const I mag=wide?1048576:63;
        std::size_t active=0;
        for(std::size_t k=0;k<s.k;++k){
            if(sparse&&k%3==1)continue;
            ++active;
            for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=(j%p==0?mag:I(j%p))*(k%2?-1:1);
        }
        for(std::size_t i=0;i<a.size();++i)a[i]=i%2?-mag:mag;
        auto expected=oracle(s,a,b);
        PreparedRight q(s,b);Workspace w;Stats st;
        q.multiply_into(a,w,st);require(q.output(w)==expected,"V222 automatic GMP");
        if(available(Isa::avx2)){
            require(st.isa==(p==4?66u:67u)&&st.active_b_rows==active&&st.unique_columns==p&&st.original_a_reads==a.size()&&st.products==s.m*active*p&&w.compact_a.empty()&&w.tiny_output.empty(),"V222 direct receipt");
            auto d=TinyPeriodic::admit(s,b);require(bool(d),"V222 direct admission");
            d->multiply_into(a,w,st,true,Isa::avx2);require(w.panel_output==expected&&st.reused_output,"V222 forced warm GMP");++forced;
            const auto saved=w.panel_output;const auto old=st;const auto* ptr=w.panel_output.data();
            for(auto req:{Isa::avx512bw,Isa::scalar}){
                bool rejected=false;try{d->multiply_into(a,w,st,true,req);}catch(const std::invalid_argument&){rejected=true;}
                require(rejected&&w.panel_output==saved&&w.panel_output.data()==ptr&&st.isa==old.isa,"V222 unsupported ISA unchanged");++rejects;
            }
            bool rejected=false;try{d->multiply_into(a,w,st,false,Isa::avx2);}catch(const std::invalid_argument&){rejected=true;}
            require(rejected&&w.panel_output==saved&&w.panel_output.data()==ptr&&st.isa==old.isa,"V222 disabled ISA unchanged");++rejects;
        }
        q.multiply_into(a,w,st,false);require(q.output(w)==expected&&st.isa==0,"V222 scalar GMP");
        auto saved=q.output(w);auto old=st;auto* ptr=q.output(w).data();auto bad=a;
        bad[sparse?1:a.size()-1]=std::numeric_limits<I>::min();bool rejected=false;
        try{q.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&q.output(w)==saved&&q.output(w).data()==ptr&&st.products==old.products,"V222 invalid original A unchanged");++rejects;
        bad=b;bad.back()=std::numeric_limits<I>::max();rejected=false;
        try{PreparedRight invalid(s,bad);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V222 invalid repeated B");++rejects;
        auto broken=b;broken.back()=12345;
        require(!TinyPeriodic::admit(s,broken),"V222 broken period fallback");
        PreparedRight z(s,broken);require(z.multiply(a,st)==oracle(s,a,broken),"V222 broken fallback GMP");++fallbacks;
        std::fill(b.begin(),b.end(),0);require(q.multiply(a,st)==expected,"V222 immutable B");
        ++cases;
    }
    require(cases==24&&fallbacks==24&&forced==(available(Isa::avx2)?24u:0u)&&rejects==(available(Isa::avx2)?120u:48u),"V222 fixture domain");
    std::cout<<"V222 GMP cases="<<cases<<" forced256="<<forced<<" rejects="<<rejects<<" fallbacks="<<fallbacks<<"\n";
}
