#include "factor_panel.hpp"
#include "../v240/fixture.hpp"
#include <iostream>
#include <tuple>
using namespace manti::matrix239;
using manti::matrix241factor::RatioPanel;
namespace f=manti::matrix240fixture;
static void req(bool x,const char*s){if(!x)throw std::runtime_error(s);}
static auto receipt(const Stats& s){return std::make_tuple(s.route,s.original_a_reads,s.active_b_rows,s.pair_budget_used,s.unique_columns,s.retained_right_payload_bytes,s.workspace_capacity_bytes,s.products,s.isa,s.panel_avx2,s.reused_output,s.exact_panel,s.validation_avx2,s.single_entry);}
int main(){
 std::mt19937_64 rng(240031);
 unsigned cases=0,outputs=0,denials=0,forced2=0,forced512=0,forcedvnni=0;
 for(Shape s:{Shape{128,128,128},Shape{129,128,144},Shape{131,256,160},Shape{128,512,128}})
 for(unsigned groups:{3u,7u})for(unsigned style:{0u,1u}){
   auto b=f::make(s,groups,100,style,rng);
   auto p=RatioPanel::admit(s,b);req(bool(p)==available(Isa::avx2),"admission");
   if(!p)continue;
   req(p->unique_rows()==groups&&p->active_rows()==s.k,"group proof");
   PreparedRight old(s,b);Workspace w,u;Stats st,os;Values a(s.m*s.k);
   for(I mag:{I(1),I(63),I(32768),I(1048576),I(-1048576)}){
      if(mag<0)std::fill(a.begin(),a.end(),mag);else for(auto&x:a)x=I(rng()%std::uint64_t(2*mag+1))-mag;
      auto e=f::oracle(s,a,b);
      old.multiply_into(a,u,os);req(old.output(u)==e,"baseline");++outputs;
      p->multiply_into(a,w,st,false);req(w.panel_output==e,"scalar");++outputs;
      for(auto isa:{Isa::avx2,Isa::avx512bw,Isa::avx512vnni})if(available(isa)){
          auto compact=w.compact_a;auto cp=w.compact_a.data();auto cc=w.compact_a.capacity();
          p->multiply_into(a,w,st,true,isa);
          unsigned r=isa==Isa::avx2?131:isa==Isa::avx512bw?132:133;
          req(w.panel_output==e&&(st.isa==r||st.isa==r+3),"forced ISA parity");
          req(w.compact_a==compact&&w.compact_a.data()==cp&&w.compact_a.capacity()==cc,"fused reduction");
          req(st.original_a_reads==a.size()&&st.products==std::uint64_t(s.m)*groups*s.n*(st.isa>=134?2:1),"receipt");
          forced2+=isa==Isa::avx2;forced512+=isa==Isa::avx512bw;forcedvnni+=isa==Isa::avx512vnni;++outputs;
      }
   }
   auto saved=w.panel_output;auto ptr=w.panel_output.data();auto cap=w.panel_output.capacity();auto rs=receipt(st);
   auto pack=w.packed_a;auto pp=w.packed_a.data();auto pc=w.packed_a.capacity();
   auto compact=w.compact_a;auto cp=w.compact_a.data();auto cc=w.compact_a.capacity();
   for(auto pos:{std::size_t(0),s.k-1,a.size()-1})for(I x:{I(-1048577),I(1048577),std::numeric_limits<I>::min(),std::numeric_limits<I>::max()}){
     auto bad=a;bad[pos]=x;bool denied=false;try{p->multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
     req(denied&&w.panel_output==saved&&w.panel_output.data()==ptr&&w.panel_output.capacity()==cap&&receipt(st)==rs&&w.packed_a==pack&&w.packed_a.data()==pp&&w.packed_a.capacity()==pc&&w.compact_a==compact&&w.compact_a.data()==cp&&w.compact_a.capacity()==cc,"transactional range");++denials;
   }
   bool denied=false;try{p->multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){denied=true;}req(denied&&w.panel_output==saved&&receipt(st)==rs,"alias");++denials;
   auto bad=b;bad.back()=std::numeric_limits<I>::min();req(!RatioPanel::admit(s,bad),"invalid B rejection");++denials;
   auto e=f::oracle(s,a,b);std::fill(b.begin(),b.end(),0);p->multiply_into(a,w,st);req(w.panel_output==e,"immutable");++outputs;++cases;
 }
 // Bound-edge: one group, 512 rows, +/-3 and max signed20 A.
 {Shape s{128,512,128};Values b(s.k*s.n),a(s.m*s.k);for(std::size_t k=0;k<s.k;++k){I w=k==0?2:3;for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=w*(j%2?I(42):I(1));}
 auto p=RatioPanel::admit(s,b);req(bool(p)==available(Isa::avx2),"bound admission");if(p){std::fill(a.begin(),a.end(),1048576);Workspace w;Stats st;p->multiply_into(a,w,st);req(w.panel_output==f::oracle(s,a,b),"maximum coefficient aggregate");++outputs;}
 auto bad=b;bad.back()=127;req(!RatioPanel::admit(s,bad),"nonproportional late row");++denials;
 }
 std::cout<<"V241 cases="<<cases<<" outputs="<<outputs<<" denials="<<denials<<" forced2="<<forced2<<" forced512="<<forced512<<" forcedvnni="<<forcedvnni<<"\n";
}
