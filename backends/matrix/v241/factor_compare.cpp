// Held-out wrapper study: no planted first-32 admission witness. Includes
// nonproportional, signed-only, out-of-bound weights and sparse fallback.
#include "../v240/wrapper_fixture.hpp"
#include "factor_matrix.hpp"
#include "../v240/full_matrix.hpp"
#include <iostream>
using namespace manti::matrix240full;
using Fast=manti::matrix241factorfull::PreparedRight;
namespace f=manti::matrix240fixture;
using manti::matrix240wrapperfixture::random_b;
static void req(bool x,const char*s){if(!x)throw std::runtime_error(s);}
#include <chrono>
using Clock=std::chrono::steady_clock;
static long long ns(Clock::time_point a,Clock::time_point b){return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();}
int main(){
 std::mt19937_64 rng(240952),order(240953);unsigned verified=0,selected=0;
 std::cout<<"m,k,n,mode,mag,route,calls,rep,ns,prep_ns,isa,payload,workspace,selected,checksum\n";
 for(Shape s:{Shape{128,128,128},Shape{129,256,144},Shape{16,16,16}})
 for(unsigned mode=0;mode<10;++mode){
   if(mode>=8&&s.m<128)continue;
   Values b;
   if(mode<8)b=random_b(s,mode,rng);
   else{
      b=f::make(s,7,mode==8?50:100,mode-8,rng);
      // Independent reshuffle removes the explicit gate witness.
      for(std::size_t k=s.k-1;k>0;--k){auto j=rng()%(k+1);if(j!=k)std::swap_ranges(b.data()+k*s.n,b.data()+(k+1)*s.n,b.data()+j*s.n);}
   }
   for(I mag:{I(63),I(1048576)}){
     PreparedRight q(s,b);manti::matrix239::PreparedRight old(s,b);Fast fast(s,b);bool sel=q.ratio_selected(),fsel=fast.ratio_selected();selected+=fsel;
     req(mode>=8||(!sel&&!fsel),"false admission");Workspace w,u,fw;Stats st,os,fs;
     std::vector<Values> a(64,Values(s.m*s.k)),e;
     for(auto&v:a){for(auto&x:v)x=I(rng()%std::uint64_t(2*mag+1))-mag;e.push_back(f::oracle(s,v,b));q.multiply_into(v,w,st);old.multiply_into(v,u,os);req(q.output(w)==e.back()&&old.output(u)==e.back(),"wrapper oracle");fast.multiply_into(v,fw,fs);req(fast.output(fw)==e.back(),"fast oracle");verified+=3;}
     auto emit=[&](unsigned route,unsigned calls,unsigned rep,long long time,long long prep,const Stats& stat,std::size_t payload,const Values& o){
       req(time>0&&prep>=0&&prep<=time&&o==e[calls?calls-1:rep],"wrapper time or parity");
       std::cout<<s.m<<','<<s.k<<','<<s.n<<','<<mode<<','<<mag<<','<<route<<','<<calls<<','<<rep<<','<<time<<','<<prep<<','<<stat.isa<<','<<payload<<','<<stat.workspace_capacity_bytes<<','<<(route==0?sel:route==2?fsel:false)<<','<<std::uint64_t(o[(mode+calls+rep)%o.size()])<<'\n';
     };
     for(unsigned rep=0;rep<9;++rep)for(unsigned t=0,start=order()%3;t<3;++t){
       unsigned r=(t+start)%3;auto begin=Clock::now();if(r==0)q.multiply_into(a[rep],w,st);else if(r==1)old.multiply_into(a[rep],u,os);else fast.multiply_into(a[rep],fw,fs);auto end=Clock::now();
       if(r==0)emit(r,0,rep,ns(begin,end),0,st,q.right_payload_bytes(),q.output(w));else if(r==1)emit(r,0,rep,ns(begin,end),0,os,old.right_payload_bytes(),old.output(u));else emit(r,0,rep,ns(begin,end),0,fs,fast.right_payload_bytes(),fast.output(fw));
     }
     std::vector<std::pair<unsigned,unsigned>> jobs;for(unsigned c:{1u,4u,16u,64u})for(unsigned i=0;i<3;++i)jobs.emplace_back(c,i);std::shuffle(jobs.begin(),jobs.end(),order);
     for(auto[c,rep]:jobs)for(unsigned t=0,start=order()%3;t<3;++t){
       unsigned r=(t+start)%3;Workspace z;Stats zs;auto begin=Clock::now();
       if(r==0){PreparedRight q(s,b);auto prep=Clock::now();req(q.ratio_selected()==sel,"stable admission");for(unsigned j=0;j<c;++j)q.multiply_into(a[j],z,zs);auto end=Clock::now();emit(r,c,rep,ns(begin,end),ns(begin,prep),zs,q.right_payload_bytes(),q.output(z));}
       else if(r==1){manti::matrix239::PreparedRight q(s,b);auto prep=Clock::now();for(unsigned j=0;j<c;++j)q.multiply_into(a[j],z,zs);auto end=Clock::now();emit(r,c,rep,ns(begin,end),ns(begin,prep),zs,q.right_payload_bytes(),q.output(z));}
       else{Fast q(s,b);auto prep=Clock::now();req(q.ratio_selected()==fsel,"stable fast admission");for(unsigned j=0;j<c;++j)q.multiply_into(a[j],z,zs);auto end=Clock::now();emit(r,c,rep,ns(begin,end),ns(begin,prep),zs,q.right_payload_bytes(),q.output(z));}
     }
   }
 }
 std::cerr<<"V241 WRAPPER_PREFLIGHT "<<verified<<" selected="<<selected<<"\n";
 std::cout<<"ALL_WRAPPER_PARITY_PASS\n";
}
