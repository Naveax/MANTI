#include "manti/manti.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
#include <array>
using Clock=std::chrono::steady_clock;
int main(){
 std::cout<<"span,moved,threads,scalar_ms,avx2_ms,avx512_ms,avx2_available,avx512_available\n";
 std::mt19937_64 g(5307);
 for(int span:{16,64,256})for(unsigned moved:{1u,64u,256u})for(unsigned threads:{1u,4u}){
  constexpr unsigned n=256,frames=12;
  std::vector<manti::Point> initial(n);for(auto& p:initial)for(auto& x:p)x=static_cast<int64_t>(g()%(2*span+1))-span;
  auto p=initial;std::vector<std::vector<manti::NativeEdit>> edits(frames);
  for(auto& e:edits)for(unsigned i=0;i<moved;++i){for(auto& x:p[i])x+=static_cast<int64_t>(g()%7)-3;e.push_back({i,p[i]});}
  manti::Config base{threads,1,50,8,false,false};
  manti::NativeContact oracle(1,32,manti::Rational(1),base);oracle.reset(initial);
  std::vector<std::vector<int64_t>> expected;for(auto& e:edits){oracle.update(e);expected.push_back(oracle.native_force());}
  auto run=[&](unsigned mode){
   auto c=base;c.use_avx2=(mode!=0);c.use_avx512=(mode==2);
   manti::NativeContact x(1,32,manti::Rational(1),c);x.reset(initial);
   double ms=0;for(unsigned f=0;f<frames;++f){auto t=Clock::now();x.update(edits[f]);ms+=std::chrono::duration<double,std::milli>(Clock::now()-t).count();if(x.native_force()!=expected[f])throw std::runtime_error("benchmark parity");}
   return ms;
  };
  for(unsigned m=0;m<3;++m)run(m);
  std::array<std::vector<double>,3> times;
  for(unsigned rep=0;rep<7;++rep){std::array<unsigned,3> order{0,1,2};std::shuffle(order.begin(),order.end(),g);for(auto m:order)times[m].push_back(run(m));}
  std::cout<<span<<','<<moved<<','<<threads;for(auto& v:times){std::sort(v.begin(),v.end());std::cout<<','<<v[3];}
  std::cout<<','<<manti::detail::contact_avx2_available()<<','<<manti::detail::contact_avx512_available()<<'\n';
 }
}
