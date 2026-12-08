#include "geometry.hpp"
#include <iostream>
#include <random>
#include <limits>
using namespace manti::geometry71;
void ck(bool v){if(!v)throw std::runtime_error("V71 parity");}
int main(){
    P2<I> a{0,0},b{4,0},c{0,4},d{1,1};
    ck(orientation2(a,b,c)==1&&orientation2(a,c,b)==-1&&orientation2(a,b,a)==0);
    ck(locate(a,b,c,d)==Location::inside&&locate(a,c,b,d)==Location::inside);
    ck(locate(a,b,c,{2,2})==Location::boundary&&locate(a,b,c,{3,3})==Location::outside&&locate(a,b,b,d)==Location::degenerate);
    ck(intersects(a,b,{2,-1},{2,1})&&intersects(a,b,{4,0},{8,0})&&!intersects(a,b,{5,0},{8,0}));
    ck(intersects(a,a,a,b)&&!intersects(a,a,b,b));
    ck(compare_distance(a,b,a,c)==0&&compare_distance(a,d,a,b)==-1);
    P3<I> o{0,0,0},x{1,0,0},y{0,1,0},z{0,0,1};
    ck(orientation3(o,x,y,z)==1&&orientation3(o,y,x,z)==-1&&orientation3(o,x,y,x)==0);
    std::mt19937_64 rng(710071);Stats s;std::size_t checks=0;
    constexpr I lo=std::numeric_limits<I>::min(),hi=std::numeric_limits<I>::max();
    const std::array<I,13> edges{lo,lo+1,-bound2-1,-bound2,-bound3-1,-bound3,0,bound3,bound3+1,bound2,bound2+1,hi-1,hi};
    for(unsigned i=0;i<50000;++i){
        auto coord=[&]()->I{if(i%3==0)return edges[rng()%edges.size()];if(i%3==1)return static_cast<I>(rng()%2000001)-1000000;return static_cast<I>(rng()%17)-8;};
        auto p2=[&](){return P2<I>{coord(),coord()};};auto p3=[&](){return P3<I>{coord(),coord(),coord()};};
        auto a=p2(),b=p2(),c=p2(),d=p2();auto e=p3(),f=p3(),g=p3(),h=p3();
        ck(orientation2(a,b,c,Mode::adaptive,&s)==orientation2(a,b,c,Mode::gmp));
        ck(orientation3(e,f,g,h,Mode::adaptive,&s)==orientation3(e,f,g,h,Mode::gmp));
        ck(compare_distance(a,b,c,d,Mode::adaptive,&s)==compare_distance(a,b,c,d,Mode::gmp));
        ck(compare_distance(e,f,g,h,Mode::adaptive,&s)==compare_distance(e,f,g,h,Mode::gmp));
        ck(intersects(a,b,c,d,Mode::adaptive,&s)==intersects(a,b,c,d,Mode::gmp));
        ck(locate(a,b,c,d,Mode::adaptive,&s)==locate(a,b,c,d,Mode::gmp));
        ck(orientation2(a,b,c)==-orientation2(a,c,b)&&orientation3(e,f,g,h)==-orientation3(e,g,f,h));
        ck(intersects(a,b,c,d)==intersects(d,c,b,a));checks+=9;
    }
    ck(s.native+s.gmp==300000);
#if defined(__SIZEOF_INT128__)
    ck(s.native>0&&s.gmp>0);
#else
    ck(!s.native);
#endif
    std::cout<<"comparisons="<<checks<<" adaptive_native="<<s.native<<" adaptive_gmp="<<s.gmp<<'\n';
}
