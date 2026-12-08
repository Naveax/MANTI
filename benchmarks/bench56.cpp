#include "manti/manti.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
using Clock=std::chrono::steady_clock;
int main(){
 std::mt19937_64 g(5607);
 std::cout<<"n,spacing,moved,threads,dense_ms,sparse_ms,dense_payload,sparse_idle_payload,sparse_peak_payload_lower_bound,sparse_peak_touched\n";
 for(unsigned n:{1024u,8192u})for(int spacing:{8,32,128})for(unsigned threads:{2u,4u})for(unsigned moved:{16u,256u}){
  std::vector<manti::Point> initial(n);for(unsigned i=0;i<n;++i)initial[i]={static_cast<std::int64_t>(i%32)*spacing,static_cast<std::int64_t>((i/32)%32)*spacing,static_cast<std::int64_t>(i/1024)*spacing};
  auto p=initial;std::vector<std::vector<manti::NativeEdit>> edits(8);
  for(auto& e:edits)for(unsigned i=0;i<moved;++i){for(auto& x:p[i])x+=static_cast<std::int64_t>(g()%5)-2;e.push_back({i,p[i]});}
  manti::Config cfg{threads,1,101,2};manti::NativeContact ref(1,32,manti::Rational(1),cfg);ref.reset(initial);
  std::vector<std::vector<std::int64_t>> expected;for(auto& e:edits){ref.update(e);expected.push_back(ref.native_force());}
  std::size_t dense=0,idle=0,peak=0,touched=0;
  auto run=[&](bool sparse){auto c=cfg;c.use_sparse_force=sparse;manti::NativeContact x(1,32,manti::Rational(1),c);x.reset(initial);double ms=0;
   for(unsigned f=0;f<edits.size();++f){auto t=Clock::now();x.update(edits[f]);ms+=std::chrono::duration<double,std::milli>(Clock::now()-t).count();if(x.native_force()!=expected[f])throw std::runtime_error("benchmark parity");}
   if(sparse){idle=x.worker_payload_bytes();peak=x.worker_peak_sparse_payload_bytes();touched=x.worker_peak_sparse_touched();}else dense=x.worker_payload_bytes();return ms;
  };
  run(false);run(true);std::array<std::vector<double>,2> times;
  for(unsigned k=0;k<7;++k){unsigned first=g()%2;times[first].push_back(run(first));times[1-first].push_back(run(1-first));}
  for(auto& v:times)std::sort(v.begin(),v.end());
  std::cout<<n<<','<<spacing<<','<<moved<<','<<threads<<','<<times[0][3]<<','<<times[1][3]<<','<<dense<<','<<idle<<','<<peak<<','<<touched<<'\n';
 }
}
