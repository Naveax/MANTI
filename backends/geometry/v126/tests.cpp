#include "tile.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry126;
void ck(bool b){if(!b)throw std::runtime_error("V126 parity");}
int main(){
    std::mt19937_64 rng(1260201);std::size_t checks=0,rejects=0;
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
                for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2,Mode::legacy}){
                    if((mode==Mode::avx2||mode==Mode::legacy)&&!manti::geometry124::available())continue;
                    ck(a.locate(tile,mode)==ref);checks+=ref.size();
                }
            }
        }
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    Tile a({0,0},{10,10},{{0,0},{5,5}}),b({1,0},{11,10},{{1,0}});
    Prepared t(a,Triangle{{{0,0},{10,0},{0,10}}});
    invalid([&]{Tile bad({0,0},{16385,1},{});});
    invalid([&]{Tile bad({1,0},{0,1},{});});
    invalid([&]{Prepared bad(a,Triangle{{{0,0},{11,0},{0,10}}});});
    invalid([&]{t.locate(b);});
    invalid([&]{t.locate(a,static_cast<Mode>(99));});
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}
