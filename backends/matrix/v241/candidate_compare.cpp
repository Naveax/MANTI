#include "cached_matrix.hpp"
#include "factor_matrix.hpp"
#include "../v240/full_matrix.hpp"
#include "../v240/fixture.hpp"
#include <chrono>
#include <iostream>
using namespace manti::matrix240full;
using Cache=manti::matrix241cachefull::PreparedRight;
using Factor=manti::matrix241factorfull::PreparedRight;
namespace f=manti::matrix240fixture;
using Clock=std::chrono::steady_clock;
static long long ns(Clock::time_point a,Clock::time_point b){return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();}
static void req(bool x){if(!x)throw std::runtime_error("V241 parity/admission");}
int main(){
 std::mt19937_64 rng(241381),order(241382);unsigned verified=0;
 std::cout<<"m,k,n,groups,density,style,mag,route,calls,rep,ns,prep_ns,isa,payload,workspace,checksum\n";
 for(Shape s:{Shape{128,128,128},Shape{129,256,144},Shape{133,512,160}})
 for(unsigned g:{3u,7u})for(unsigned density:{50u,100u})for(unsigned style:{0u,1u})for(I mag:{I(63),I(1048576)}){
  auto b=f::make(s,g,density,style,rng);
  PreparedRight v240(s,b);manti::matrix239::PreparedRight v239(s,b);Cache cache(s,b);Factor factor(s,b);
  req(v240.ratio_selected()&&cache.ratio_selected()&&factor.ratio_selected());
  Workspace w[4];Stats st[4];
  auto prepared=[&](unsigned r,const Values&a,Workspace&z,Stats&stat)->const Values&{
   switch(r){case 0:v240.multiply_into(a,z,stat);return v240.output(z);case 1:v239.multiply_into(a,z,stat);return v239.output(z);case 2:cache.multiply_into(a,z,stat);return cache.output(z);default:factor.multiply_into(a,z,stat);return factor.output(z);}
  };
  auto payload=[&](unsigned r){switch(r){case 0:return v240.right_payload_bytes();case 1:return v239.right_payload_bytes();case 2:return cache.right_payload_bytes();default:return factor.right_payload_bytes();}};
  std::vector<Values> a(64,Values(s.m*s.k)),e;
  for(auto&v:a){for(auto&x:v)x=I(rng()%std::uint64_t(2*mag+1))-mag;e.push_back(f::oracle(s,v,b));for(unsigned r=0;r<4;++r){req(prepared(r,v,w[r],st[r])==e.back());++verified;}}
  auto emit=[&](unsigned r,unsigned c,unsigned i,long long t,long long prep,const Stats&stat,std::size_t bytes,const Values&out){
   req(t>0&&prep>=0&&prep<=t&&out==e[c?c-1:i]);
   std::cout<<s.m<<','<<s.k<<','<<s.n<<','<<g<<','<<density<<','<<style<<','<<mag<<','<<r<<','<<c<<','<<i<<','<<t<<','<<prep<<','<<stat.isa<<','<<bytes<<','<<stat.workspace_capacity_bytes<<','<<std::uint64_t(out[(g+c+i)%out.size()])<<'\n';
  };
  for(unsigned i=0;i<9;++i)for(unsigned q=0,start=order()%4;q<4;++q){
    unsigned r=(start+q)%4;auto begin=Clock::now();auto&out=prepared(r,a[i],w[r],st[r]);auto end=Clock::now();emit(r,0,i,ns(begin,end),0,st[r],payload(r),out);
  }
  std::vector<std::pair<unsigned,unsigned>> jobs;for(unsigned c:{1u,4u,16u,64u})for(unsigned i=0;i<3;++i)jobs.emplace_back(c,i);
  std::shuffle(jobs.begin(),jobs.end(),order);
  for(auto[c,i]:jobs)for(unsigned q=0,start=order()%4;q<4;++q){
    unsigned r=(start+q)%4;
    auto batch=[&](auto* tag){
      using E=std::remove_pointer_t<decltype(tag)>;Workspace z;Stats stat;
      auto begin=Clock::now();E engine(s,b);auto prep=Clock::now();for(unsigned j=0;j<c;++j)engine.multiply_into(a[j],z,stat);auto end=Clock::now();
      emit(r,c,i,ns(begin,end),ns(begin,prep),stat,engine.right_payload_bytes(),engine.output(z));
    };
    switch(r){case 0:batch(static_cast<PreparedRight*>(nullptr));break;case 1:batch(static_cast<manti::matrix239::PreparedRight*>(nullptr));break;case 2:batch(static_cast<Cache*>(nullptr));break;case 3:batch(static_cast<Factor*>(nullptr));break;}
  }
 }
 std::cerr<<"V241 CANDIDATE_PREFLIGHT "<<verified<<"\n";std::cout<<"ALL_V241_CANDIDATE_PARITY_PASS\n";
}
