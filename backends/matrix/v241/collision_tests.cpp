#include "cached_matrix.hpp"
#include "factor_matrix.hpp"
#include "../v240/fixture.hpp"
#include "../v240/full_matrix.hpp"
#include <iostream>
using namespace manti::matrix240full;
using Cache=manti::matrix241cache::RatioPanel;
using Factor=manti::matrix241factor::RatioPanel;
namespace f=manti::matrix240fixture;
static void req(bool x,const char*why){if(!x)throw std::runtime_error(why);}
template<class P> static void run(unsigned&outputs,unsigned&denials){
 std::mt19937_64 rng(241777);
 for(unsigned style:{0u,1u})for(unsigned groups:{3u,7u})for(unsigned density:{50u,100u}){
  Shape s{129,256,144};Values b(s.k*s.n);
  // All groups share first, second, midpoint and final values; only
  // nonsampled coordinates separate distinct exact directions.
  for(std::size_t k=0;k<s.k*density/100;++k){
   unsigned g=k%groups,cycle=k/groups;
   I w=style?I(cycle%2+2):I(cycle%3+1);if(cycle%2)w=-w;
   for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=w*(j==5?I(g+2):j==17?-I(g+3):I(j%7+1));
  }
  auto p=P::admit(s,b);req(bool(p)==available(Isa::avx2),"collision admission");if(!p)continue;
  req(p->unique_rows()==groups,"collision group separation");
  Values a(s.m*s.k);for(auto&x:a)x=I(rng()%2097153)-1048576;
  auto e=f::oracle(s,a,b);Workspace w;Stats st;
  for(auto isa:{Isa::avx2,Isa::avx512bw,Isa::avx512vnni})if(available(isa)){p->multiply_into(a,w,st,true,isa);req(w.panel_output==e,"collision full oracle");++outputs;}
  p->multiply_into(a,w,st,false);req(w.panel_output==e,"collision scalar");++outputs;
  // Same cache key and sampled cells, invalid in a late unsampled cell.
  // Never accept stale bounds or a wrong group via a cache hit.
  auto bad=b;bad[(s.k*density/100-1)*s.n+17]=1048577;
  req(!P::admit(s,bad),"late invalid cached row");++denials;
  bad=b;bad[(s.k*density/100-1)*s.n+17]+=1;
  req(!P::admit(s,bad),"late nonproportional cached row");++denials;
  auto snapshot=w.panel_output;auto ptr=w.panel_output.data();auto cap=w.panel_output.capacity();auto bad_a=a;bad_a.back()=1048577;
  bool denied=false;try{p->multiply_into(bad_a,w,st);}catch(const std::range_error&){denied=true;}
  req(denied&&w.panel_output==snapshot&&w.panel_output.data()==ptr&&w.panel_output.capacity()==cap,"transactional A");++denials;
  std::fill(b.begin(),b.end(),std::numeric_limits<I>::min());p->multiply_into(a,w,st);req(w.panel_output==e,"immutable cached B");++outputs;
 }
}
int main(){unsigned out=0,den=0;run<Cache>(out,den);run<Factor>(out,den);std::cout<<"V241 collision outputs="<<out<<" denials="<<den<<"\n";}
