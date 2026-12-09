#include "tile.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry128;
void ck(bool b){if(!b)throw std::runtime_error("V128 parity");}
int main(){
    std::mt19937_64 rng(1280101);std::size_t checks=0,rejects=0;
    for(I origin:{INT64_MIN,INT64_MAX-16384,I(-8192)}){
        Point lo{origin,origin},hi{origin+16384,origin+16384};
        for(unsigned n:{0u,1u,7u,8u,9u,257u}){
            Queries q;for(unsigned i=0;i<n;++i)q.push_back(i%5==0?Point{INT64_MIN,INT64_MAX}:Point{origin+I(rng()%16385),origin+I(rng()%16385)});
            Tile tile(lo,hi,q);auto saved=q;q.clear();
            for(unsigned k=0;k<32;++k){
                Triangle t;for(auto& p:t)p={origin+I(rng()%16385),origin+I(rng()%16385)};
                if(k%7==0)t[2]=t[1];
                if(k==1)t={{{origin,origin},{origin+16384,origin},{origin,origin+16384}}};
                Locations ref;for(auto p:saved)ref.push_back(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));
                Prepared a(tile,t);
                for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                    if(mode==Mode::avx2&&!manti::geometry124::available())continue;
                    ck(decode(a.locate(tile,mode))==ref);checks+=ref.size();
                }
            }
        }
    }
    // Distinguish true local x=0 and maximum 16384 from exterior sentinel.
    for(I origin:{INT64_MIN,INT64_MAX-16384}){
        Point lo{origin,origin},hi{origin+16384,origin+16384};
        Queries q{lo,hi,{origin+16384,origin},{origin,origin+16384},
            {INT64_MIN,INT64_MAX},{INT64_MAX,INT64_MIN},lo,hi,lo};
        Tile a(lo,hi,q);
        Triangle t{{lo,{hi[0],lo[1]},{lo[0],hi[1]}}};
        Prepared p(a,t);Locations ref;
        for(auto x:q)ref.push_back(manti::geometry71::locate(t[0],t[1],t[2],x,manti::geometry71::Mode::gmp));
        for(auto mode:{Mode::scalar,Mode::adaptive}){ck(decode(p.locate(a,mode))==ref);checks+=q.size();}
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    Tile a({0,0},{10,10},{{0,0},{5,5}}),b({1,0},{11,10},{{1,0}});
    Prepared t(a,Triangle{{{0,0},{10,0},{0,10}}});
    invalid([&]{Tile bad({0,0},{16385,1},{});});
    invalid([&]{Tile bad({1,0},{0,1},{});});
    invalid([&]{Prepared bad(a,Triangle{{{0,0},{11,0},{0,10}}});});
    invalid([&]{t.locate(b);});
    invalid([&]{t.locate(a,static_cast<Mode>(99));});
    ck(decode({0,1,2,3})==Locations{Location::outside,Location::boundary,Location::inside,Location::degenerate});
    for(unsigned i=4;i<256;++i)invalid([&]{decode({static_cast<std::uint8_t>(i)});});
    // Explicit alternating classes catch lane-order and tail mistakes.
    Queries q;
    for(unsigned i=0;i<33;++i)q.push_back(i%3==0?Point{0,0}:i%3==1?Point{1,1}:Point{10,10});
    Tile tile({0,0},{10,10},q);
    Prepared p(tile,Triangle{{{0,0},{4,0},{0,4}}});
    auto bytes=p.locate(tile);
    for(unsigned i=0;i<33;++i)ck(bytes[i]==(i%3==0?1:i%3==1?2:0));
    checks+=33;
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}
