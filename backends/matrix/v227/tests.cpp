#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <limits>
#include <tuple>
using namespace manti::matrix227;
static void require(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
static auto receipt(const Stats& s){return std::make_tuple(s.route,s.original_a_reads,s.active_b_rows,s.pair_budget_used,s.unique_columns,s.retained_right_payload_bytes,s.workspace_capacity_bytes,s.products,s.isa,s.panel_avx2,s.reused_output,s.exact_panel,s.validation_avx2,s.single_entry);}
int main(){
 unsigned cases=0,forced256=0,packed256=0,forced512=0,rejects=0,previous=0;
 for(Shape s:{Shape{64,128,64},Shape{65,129,68},Shape{66,256,64},Shape{67,257,68},Shape{65,511,64},Shape{64,512,68}})
 for(bool mixed:{false,true}){
   Values a(s.m*s.k),b(s.k*s.n);
   for(std::size_t i=0;i<a.size();++i)a[i]=mixed?I((i*131071ULL)%2097153)-1048576:1048576;
   for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)
     b[k*s.n+j]=mixed?(j%4==0?1048576:(k%2?-1:1)*I(1048576-j%4)):((j%4)%2?-1048576:1048576);
   Values expected(s.m*s.n);
   for(std::size_t i=0;i<s.m;++i)for(unsigned j=0;j<4;++j){
     mpz_class z=0;for(std::size_t k=0;k<s.k;++k)z+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
     const I x=std::stoll(z.get_str());for(std::size_t q=j;q<s.n;q+=4)expected[i*s.n+q]=x;
   }
   PreparedRight q(s,b);manti::matrix226::PreparedRight old(s,b);Workspace w,wo;Stats st,so;
   for(bool simd:{true,false,true}){
     q.multiply_into(a,w,st,simd);old.multiply_into(a,wo,so,simd);
     require(q.output(w)==expected&&old.output(wo)==expected,"V227 GMP previous parity");++previous;
   }
   if(available(Isa::avx2)){
     require(q.engine_index()==2&&q.right_payload_bytes()==s.k*4*sizeof(std::int32_t),"V227 wide route");
     auto p=WidePeriodic::admit(s,b);require(bool(p),"V227 wide admission");
     p->multiply_into(a,w,st,true,Isa::avx2);require(w.panel_output==expected&&st.isa==(s.k>=256?70u:60u),"V227 forced AVX2");++forced256;if(s.k>=256)++packed256;
     if(available(Isa::avx512bw)){p->multiply_into(a,w,st,true,Isa::avx512bw);require(w.panel_output==expected&&st.isa==71,"V227 forced AVX512");++forced512;}
     p->multiply_into(a,w,st,false);require(w.panel_output==expected&&st.isa==0,"V227 scalar");
     const auto saved=w.panel_output;const auto* ptr=w.panel_output.data();const auto rs=receipt(st);
     auto bad=a;bad.back()=std::numeric_limits<I>::min();bool denied=false;
     try{p->multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
     require(denied&&w.panel_output==saved&&w.panel_output.data()==ptr&&receipt(st)==rs,"V227 invalid A atomic");++rejects;
     denied=false;try{p->multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){denied=true;}
     require(denied&&w.panel_output==saved&&receipt(st)==rs,"V227 alias atomic");++rejects;
     denied=false;try{p->multiply_into(a,w,st,false,Isa::avx2);}catch(const std::invalid_argument&){denied=true;}
     require(denied&&w.panel_output==saved&&receipt(st)==rs,"V227 denied ISA atomic");++rejects;
   }
   auto bad=b;bad.back()=std::numeric_limits<I>::max();bool denied=false;
   try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}require(denied,"V227 invalid B");++rejects;
   std::fill(b.begin(),b.end(),0);require(q.multiply(a,st)==expected,"V227 immutable B");++cases;
 }
 require(cases==12&&previous==36&&forced256==(available(Isa::avx2)?12u:0u)&&packed256==(available(Isa::avx2)?8u:0u)&&forced512==(available(Isa::avx2)&&available(Isa::avx512bw)?12u:0u)&&rejects==(available(Isa::avx2)?48u:12u),"V227 coverage");
 std::cout<<"V227 GMP cases="<<cases<<" previous parity="<<previous<<" forced256="<<forced256<<" packed256="<<packed256<<" forced512="<<forced512<<" rejects="<<rejects<<"\n";
}
