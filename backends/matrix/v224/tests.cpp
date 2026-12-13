#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <limits>
using namespace manti::matrix224;
static void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
int main(){
 unsigned cases=0,forced256=0,forced512=0,rejects=0;
 for(Shape s:{Shape{64,128,64},Shape{65,129,72},Shape{67,511,68},Shape{64,512,64}})
 for(unsigned p:{4u,8u})for(bool wide:{false,true}){
    if(s.n%p)continue;
    Values a(s.m*s.k),b(s.k*s.n);
    for(std::size_t i=0;i<a.size();++i)a[i]=wide?(i%2?-1048576:1048576):(i%2?-32768:32767);
    for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)
       b[k*s.n+j]=(k%2?-1:1)*(j%p==0?127:I(j%p+1));
    Values expected(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(unsigned j=0;j<p;++j){
       mpz_class z=0;
       for(std::size_t k=0;k<s.k;++k)z+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
       const I x=std::stoll(z.get_str());
       for(std::size_t q=j;q<s.n;q+=p)expected[i*s.n+q]=x;
    }
    PreparedRight q(s,b);manti::matrix223::PreparedRight prev(s,b);Workspace w,old;Stats st,ps;
    q.multiply_into(a,w,st);prev.multiply_into(a,old,ps);
    require(q.output(w)==expected&&prev.output(old)==expected,"V224 GMP previous automatic");
    if(available(Isa::avx2)){
      auto n=NarrowPeriodic::admit(s,b);require(bool(n),"V224 direct admission");
      n->multiply_into(a,w,st,true,Isa::avx2);require(w.panel_output==expected&&st.isa==(wide?58u:68u),"V224 forced AVX2");++forced256;
      if(available(Isa::avx512bw)){n->multiply_into(a,w,st,true,Isa::avx512bw);require(w.panel_output==expected&&st.isa==(wide?59u:69u),"V224 forced AVX512");++forced512;}
      n->multiply_into(a,w,st,false);require(w.panel_output==expected&&st.isa==0,"V224 scalar");
      auto bad=a;bad.back()=std::numeric_limits<I>::min();auto saved=w.panel_output;auto ptr=w.panel_output.data();auto receipt=st;
      bool rejected=false;try{n->multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
      require(rejected&&w.panel_output==saved&&w.panel_output.data()==ptr&&st.isa==receipt.isa,"V224 invalid A atomic");++rejects;
      rejected=false;try{n->multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){rejected=true;}
      require(rejected&&w.panel_output==saved&&st.isa==receipt.isa,"V224 alias atomic");++rejects;
      rejected=false;try{n->multiply_into(a,w,st,false,Isa::avx2);}catch(const std::invalid_argument&){rejected=true;}
      require(rejected&&w.panel_output==saved&&st.isa==receipt.isa,"V224 unavailable ISA atomic");++rejects;
    }
    auto bad=b;bad.back()=std::numeric_limits<I>::max();bool rejected=false;
    try{PreparedRight bad_engine(s,bad);}catch(const std::range_error&){rejected=true;}require(rejected,"V224 invalid repeated B");++rejects;
    std::fill(b.begin(),b.end(),0);require(q.multiply(a,st)==expected,"V224 immutable B");
    ++cases;
 }
 require(cases==14&&forced256==(available(Isa::avx2)?14u:0u)&&forced512==(available(Isa::avx512bw)?14u:0u)&&rejects==(available(Isa::avx2)?56u:14u),"V224 fixture domain");
 std::cout<<"V224 GMP cases="<<cases<<" forced256="<<forced256<<" forced512="<<forced512<<" rejects="<<rejects<<"\n";
}
