#include "fast_matrix.hpp"
#include "fixture.hpp"
#include "wrapper_fixture.hpp"
#include <iostream>
using namespace manti::matrix240optimized;
namespace f=manti::matrix240fixture;
using manti::matrix240wrapperfixture::random_b;
static void req(bool x,const char*s){if(!x)throw std::runtime_error(s);}
int main(){
 std::mt19937_64 rng(240915);unsigned checks=0,denials=0,selected=0;
 for(Shape s:{Shape{128,128,128},Shape{129,256,144},Shape{16,16,16}})
 for(unsigned mode=0;mode<8;++mode){
   auto b=random_b(s,mode,rng);PreparedRight q(s,b);manti::matrix239::PreparedRight old(s,b);
   req(!q.ratio_selected(),"unexpected admission");Values a(s.m*s.k);for(auto&x:a)x=I(rng()%2097153)-1048576;
   Workspace w,u;Stats st,os;q.multiply_into(a,w,st);old.multiply_into(a,u,os);
   auto e=f::oracle(s,a,b);req(q.output(w)==e&&old.output(u)==e,"fallback parity");checks+=2;
   req(q.multiply(a,st,false)==e,"scalar fallback");++checks;
   auto bad=b;bad.back()=std::numeric_limits<I>::min();bool denied=false;try{PreparedRight nope(s,bad);}catch(const std::range_error&){denied=true;}
   req(denied,"invalid B fallback");++denials;
 }
 for(unsigned style:{0u,1u}){
   Shape s{128,128,128};auto b=f::make(s,3,100,style,rng);PreparedRight q(s,b);req(q.ratio_selected()==available(Isa::avx2),"integrated admission");
   selected+=q.ratio_selected();Values a(s.m*s.k,1048576);auto e=f::oracle(s,a,b);Workspace w;Stats st;
   q.multiply_into(a,w,st);req(q.output(w)==e&&q.multiply(a,st,false)==e,"integrated parity");checks+=2;
   auto saved=q.output(w);auto ptr=q.output(w).data();auto cap=q.output(w).capacity();
   auto bad=a;bad.back()=1048577;bool denied=false;try{q.multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
   req(denied&&q.output(w)==saved&&q.output(w).data()==ptr&&q.output(w).capacity()==cap,"integrated invalid A");++denials;
 }
 std::cout<<"V240 wrapper outputs="<<checks<<" denials="<<denials<<" selected="<<selected<<"\n";
}
