#include "manti/sparse_force.hpp"
#include <random>
#include <iostream>
#include <stdexcept>
using namespace manti::detail;
int main(){
 std::mt19937_64 g(560056);SparseForce b;std::vector<std::int64_t> ref(3*1009),out(ref.size());std::uint64_t checks=0;
 for(unsigned frame=0;frame<128;++frame){
  b.clear();std::fill(ref.begin(),ref.end(),0);std::fill(out.begin(),out.end(),0);
  for(unsigned n=0;n<2048;++n){auto i=g()%1009,j=g()%1009;unsigned t=g()%3;auto v=static_cast<std::int64_t>(g()%2000001)-1000000;force_pair(b,i,j,t,v);force_pair(ref,i,j,t,v);}
  b.reduce(out);if(out!=ref)throw std::runtime_error("sparse reduction mismatch");checks+=ref.size();
  for(unsigned t=0;t<3;++t){std::int64_t sum=0;for(unsigned i=0;i<1009;++i)sum+=out[3*i+t];if(sum)throw std::runtime_error("momentum");}
  b.clear();if(b.touched())throw std::runtime_error("clear");
 }
 std::cout<<"checks="<<checks<<'\n';
}
