#include "ratio_panel.hpp"
#include "segment_panel.hpp"
#include "fixture.hpp"
#include <chrono>
#include <iostream>
using namespace manti::matrix239;
using manti::matrix240ratio::RatioPanel;
namespace f=manti::matrix240fixture;
using Seg=manti::matrix240segment::RatioPanel;
using Clock=std::chrono::steady_clock;
static long long ns(Clock::time_point a,Clock::time_point b){return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();}
static void req(bool x){if(!x)throw std::runtime_error("V240 parity/admission");}
int main(){
 std::mt19937_64 rng(240381),order(240382);unsigned verified=0;
 std::cout<<"m,k,n,groups,density,style,mag,route,calls,rep,ns,prep_ns,isa,payload,workspace,checksum\n";
 for(Shape s:{Shape{128,128,128},Shape{129,256,144}})for(unsigned g:{3u,7u})for(unsigned density:{50u,100u})for(unsigned style:{0u,1u})for(I mag:{I(63),I(1048576)}){
   auto b=f::make(s,g,density,style,rng);
   auto p=RatioPanel::admit(s,b);req(bool(p));auto q=Seg::admit(s,b);req(bool(q));PreparedRight old(s,b);Workspace w,u,vw;Stats st,os,vs;
   std::vector<Values> a(64,Values(s.m*s.k)),e;
   for(auto&v:a){for(auto&x:v)x=I(rng()%std::uint64_t(2*mag+1))-mag;e.push_back(f::oracle(s,v,b));p->multiply_into(v,w,st);old.multiply_into(v,u,os);req(w.panel_output==e.back()&&old.output(u)==e.back());q->multiply_into(v,vw,vs);req(vw.panel_output==e.back());verified+=3;}
   auto emit=[&](unsigned route,unsigned calls,unsigned rep,long long t,long long prep,const Stats& st,std::size_t payload,const Values& out){
     req(t>0&&prep>=0&&prep<=t&&out==e[calls?calls-1:rep]);
     std::cout<<s.m<<','<<s.k<<','<<s.n<<','<<g<<','<<density<<','<<style<<','<<mag<<','<<route<<','<<calls<<','<<rep<<','<<t<<','<<prep<<','<<st.isa<<','<<payload<<','<<st.workspace_capacity_bytes<<','<<std::uint64_t(out[(g+rep+calls)%out.size()])<<'\n';
   };
   for(unsigned rep=0;rep<9;++rep)for(unsigned t=0,start=order()%3;t<3;++t){
     unsigned r=(t+start)%3;auto begin=Clock::now();if(r==0)p->multiply_into(a[rep],w,st);else if(r==1)old.multiply_into(a[rep],u,os);else q->multiply_into(a[rep],vw,vs);auto end=Clock::now();
     if(r==0)emit(r,0,rep,ns(begin,end),0,st,p->retained_bytes(),w.panel_output);else if(r==1)emit(r,0,rep,ns(begin,end),0,os,old.right_payload_bytes(),old.output(u));else emit(r,0,rep,ns(begin,end),0,vs,q->retained_bytes(),vw.panel_output);
   }
   std::vector<std::pair<unsigned,unsigned>> jobs;for(unsigned c:{1u,4u,16u,64u})for(unsigned rep=0;rep<3;++rep)jobs.emplace_back(c,rep);std::shuffle(jobs.begin(),jobs.end(),order);
   for(auto[c,rep]:jobs)for(unsigned t=0,start=order()%3;t<3;++t){
     unsigned r=(t+start)%3;Workspace z;Stats zs;
     if(r==0){auto begin=Clock::now();auto q=RatioPanel::admit(s,b);auto prep=Clock::now();req(bool(q));for(unsigned j=0;j<c;++j)q->multiply_into(a[j],z,zs);auto end=Clock::now();emit(r,c,rep,ns(begin,end),ns(begin,prep),zs,q->retained_bytes(),z.panel_output);}
     else if(r==1){auto begin=Clock::now();PreparedRight q(s,b);auto prep=Clock::now();for(unsigned j=0;j<c;++j)q.multiply_into(a[j],z,zs);auto end=Clock::now();emit(r,c,rep,ns(begin,end),ns(begin,prep),zs,q.right_payload_bytes(),q.output(z));}
     else{auto begin=Clock::now();auto q=Seg::admit(s,b);auto prep=Clock::now();req(bool(q));for(unsigned j=0;j<c;++j)q->multiply_into(a[j],z,zs);auto end=Clock::now();emit(r,c,rep,ns(begin,end),ns(begin,prep),zs,q->retained_bytes(),z.panel_output);}
   }
 }
 std::cerr<<"V240 PREFLIGHT "<<verified<<"\n";
 std::cout<<"ALL_RATIO_PARITY_PASS\n";
}
