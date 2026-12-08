#include "manti/compact_coordinates.hpp"
#include <random>
#include <iostream>
#include <stdexcept>
using namespace manti::detail;
void require(bool b){if(!b)throw std::runtime_error("compact mismatch");}
int main(){
 CompactCoordinates c;std::vector<ContactPoint> p(257,ContactPoint{-128,32767,INT32_MIN});c.reset(p);
 require(c.bits()==std::array<unsigned,3>{8,16,32});
 require(c.inline_bytes()>=p.size()*7&&c.inline_bytes()<p.size()*24);
 std::array<std::int64_t,16> edge{INT64_MIN,INT32_MIN-1LL,INT32_MIN,-32769,-32768,-129,-128,-1,0,127,128,32767,32768,INT32_MAX,INT32_MAX+1LL,INT64_MAX};
 std::uint64_t checks=0;
 for(auto x:edge){c.set(3,{x,32767,INT32_MIN});p[3]={x,32767,INT32_MIN};require(c.get(3)==p[3]);for(std::size_t i=0;i<p.size();++i){require(c.get(i)==p[i]);checks+=3;}}
 require(c.bits()==std::array<unsigned,3>{64,16,32});
 std::mt19937_64 g(550055);
 for(unsigned n=0;n<30000;++n){
    if(n%1000==0){for(auto& v:p)for(auto& x:v)x=static_cast<std::int64_t>(g()%255)-127;c.reset(p);require(c.bits()==std::array<unsigned,3>{8,8,8});}
    auto j=g()%p.size();ContactPoint q{edge[g()%edge.size()],edge[g()%edge.size()],edge[g()%edge.size()]};c.set(j,q);p[j]=q;
    std::array<std::size_t,8> ids{};for(auto& i:ids)i=g()%p.size();ids[0]=j;ids[7]=j;
    auto decoded=c.load(ids);for(unsigned i=0;i<8;++i){require(decoded[i]==p[ids[i]]);checks+=3;}
 }
 auto before=c.get(0);try{c.set(p.size(),{0,0,0});throw std::runtime_error("bad index accepted");}catch(const std::out_of_range&){}require(c.get(0)==before);
 c.reset({});require(c.inline_bytes()==0);try{c.get(0);throw std::runtime_error("empty accepted");}catch(const std::out_of_range&){}
 std::cout<<"coordinate_checks="<<checks<<'\n';
}
