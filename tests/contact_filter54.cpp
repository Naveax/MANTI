#include "manti/contact_soa.hpp"
#include <random>
#include <stdexcept>
#include <iostream>
using namespace manti::detail;
int main(){
 std::mt19937_64 g(540054);std::vector<ContactPoint> p(257);ContactSoA soa;
 std::uint64_t checks=0;auto f4=select_soa4(true);auto f8=select_soa8(true);
 for(std::int64_t r:{1,32768,1048576}){
  for(auto& v:p)for(auto& x:v)x=static_cast<std::int64_t>(g()%(4*r+1))-2*r;
  p[0]={-(std::int64_t(1)<<40),0,0};p[256]={(std::int64_t(1)<<40),0,0};soa.reset(p);
  for(unsigned n=0;n<10000;++n){
   std::size_t j=1+g()%255;p[j]={static_cast<std::int64_t>(g()%(2*r+1))-r,0,0};soa.set(j,p[j]);
   std::array<std::size_t,8> js{};for(auto& i:js)i=g()%p.size();js[0]=0;js[7]=256;js[3]=j;js[4]=j;
   ContactPoint center=n%2?p[j]:p[0];
   std::array<std::size_t,4> four{js[0],js[1],js[2],js[3]};
   auto a=scalar_contacts8(center,soa_load(soa,js),r),b=f8(center,soa,js,r);
   std::array<ContactPoint,8> ref{};for(unsigned i=0;i<8;++i)ref[i]=p[js[i]];
   auto expected=scalar_contacts8(center,ref,r);if(a.mask!=expected.mask||a.distance2!=expected.distance2||b.mask!=expected.mask||b.distance2!=expected.distance2)throw std::runtime_error("SoA8 mismatch");
   auto c=f4(center,soa,four,r);if(c.mask!=(expected.mask&15))throw std::runtime_error("SoA4 mask");for(unsigned i=0;i<4;++i)if(c.distance2[i]!=expected.distance2[i])throw std::runtime_error("SoA4 distance");
   checks+=12;
  }
 }
 soa.reset({});if(select_soa4(false)!=soa_scalar4||select_soa8(false)!=soa_scalar8)throw std::runtime_error("forced fallback");
 std::cout<<"checks="<<checks<<" avx2="<<contact_avx2_available()<<" avx512="<<contact_avx512_available()<<'\n';
}
