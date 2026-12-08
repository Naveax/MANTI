#include "manti/manti.hpp"
#include <random>
#include <iostream>
#include <stdexcept>
void require(bool v){if(!v)throw std::runtime_error("sparse engine parity");}
int main(){
 std::mt19937_64 g(561);unsigned frames=0;
 for(unsigned mode=0;mode<7;++mode)for(unsigned threads:{1u,2u,4u})for(unsigned threshold:{0u,50u,101u}){
  manti::Config a{threads,1,threshold,2},b=a;
  a.use_avx2=mode==1||mode==2||mode==3||mode==4||mode==5||mode==6;
  a.use_avx512=mode==2||mode==4||mode==6;a.use_soa=mode==3||mode==4;a.use_compact=mode>=5;
  b=a;b.use_sparse_force=true;
  std::vector<manti::Point> p(128);for(auto& v:p)for(auto& x:v)x=static_cast<std::int64_t>(g()%129)-64;
  manti::NativeContact ref(1,32,manti::Rational(3,5),a),candidate(1,32,manti::Rational(3,5),b);
  ref.reset(p);candidate.reset(p);require(ref.native_force()==candidate.native_force());
  for(unsigned f=0;f<24;++f){
   std::vector<manti::NativeEdit> edits;unsigned count=f%4==0?128:f%4==1?1:f%4==2?16:0;
   for(unsigned i=0;i<count;++i){for(auto& x:p[i])x+=static_cast<std::int64_t>(g()%9)-4;edits.push_back({i,p[i]});}
   auto x=ref.update(edits),y=candidate.update(edits);
   require(x.candidates==y.candidates&&x.contacts==y.contacts&&x.moved==y.moved&&x.rebuilt==y.rebuilt);
   require(ref.native_force()==candidate.native_force()&&candidate.native_positions()==p);
   ++frames;
  }
  if(threads>1){require(ref.worker_payload_bytes()>=threads*128*24);require(candidate.worker_peak_sparse_touched()>0);}
 }
 // Widely spaced scene has no contacts and allocates no force-map entries.
 manti::Config a{4,1,101,2};a.use_sparse_force=true;
 manti::NativeContact sparse(1,8,manti::Rational(1),a);std::vector<manti::Point> p(10000);
 for(std::size_t i=0;i<p.size();++i)p[i]={static_cast<std::int64_t>(i)*32,0,0};
 sparse.reset(p);require(sparse.worker_peak_sparse_touched()==0);require(sparse.worker_payload_bytes()<10000*24);
 std::cout<<"frames="<<frames<<" empty_contact_worker_payload="<<sparse.worker_payload_bytes()<<'\n';
}
