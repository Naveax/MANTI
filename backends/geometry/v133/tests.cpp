#include "tile.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry133;
void ck(bool b){if(!b)throw std::runtime_error("V133 parity");}
int main(){
    std::mt19937_64 rng(1330101);std::size_t checks=0,rejects=0,pack_checks=0;
    for(I origin:{INT64_MIN,INT64_MAX-16384,I(-8192)}){
        Point lo{origin,origin},hi{origin+16384,origin+16384};
        for(unsigned n:{0u,1u,7u,8u,9u,15u,16u,17u,257u}){
            Queries q;for(unsigned i=0;i<n;++i)q.push_back(i%5==0?Point{INT64_MIN,INT64_MAX}:Point{origin+I(rng()%16385),origin+I(rng()%16385)});
            Tile tile(lo,hi,q);Tile scalar(lo,hi,q,PackMode::scalar);ck(tile.same_encoding(scalar));pack_checks+=q.size();
            if(manti::geometry124::available()){Tile native(lo,hi,q,PackMode::avx2);ck(native.same_encoding(scalar));pack_checks+=q.size();}
            auto saved=q;q.clear();
            for(unsigned k=0;k<32;++k){
                Triangle t;for(auto& p:t)p={origin+I(rng()%16385),origin+I(rng()%16385)};
                if(k%7==0)t[2]=t[1];
                if(k==1)t={{{origin,origin},{origin+16384,origin},{origin,origin+16384}}};
                Locations ref;for(auto p:saved)ref.push_back(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));
                Prepared a(tile,t),direct(lo,hi,t);
                for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                    if(mode==Mode::avx2&&!manti::geometry124::available())continue;
                    ck(a.locate(tile,mode)==ref);auto bytes=a.locate_bytes(tile,mode);ck(bytes.size()==ref.size());for(std::size_t j=0;j<ref.size();++j)ck(bytes[j]==static_cast<std::uint8_t>(ref[j]));ck(direct.locate_direct(saved,mode)==ref);ck(direct.locate_direct_bytes(saved,mode)==bytes);checks+=4*ref.size();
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
        for(auto mode:{Mode::scalar,Mode::adaptive}){ck(p.locate(a,mode)==ref);auto bytes=p.locate_bytes(a,mode);for(std::size_t j=0;j<ref.size();++j)ck(bytes.at(j)==static_cast<std::uint8_t>(ref[j]));ck(p.locate_direct(q,mode)==ref);ck(p.locate_direct_bytes(q,mode)==bytes);checks+=4*q.size();}
    }
    // Exercise mixed-sign coefficients, all outside batches, and lane order.
    Queries lane{{0,0},{1,1},{10,10},{2,2},{-1,0},{0,4},{4,0},{3,3},{0,0}};
    Tile lt({0,0},{10,10},lane);
    for(Triangle t:{Triangle{{{0,0},{4,0},{0,4}}},Triangle{{{0,4},{4,0},{0,0}}}}){
        Prepared p(lt,t);Locations ref;
        for(auto q:lane)ref.push_back(manti::geometry71::locate(t[0],t[1],t[2],q,manti::geometry71::Mode::gmp));
        ck(p.locate(lt)==ref);auto bytes=p.locate_bytes(lt);for(std::size_t j=0;j<ref.size();++j)ck(bytes.at(j)==static_cast<std::uint8_t>(ref[j]));ck(p.locate_direct(lane)==ref);ck(p.locate_direct_bytes(lane)==bytes);checks+=4*ref.size();
    }
    // Different origins on each axis, full-width outside coordinates,
    // boundary values, one-axis rejection, and every tail length.
    Point lo{INT64_MIN,INT64_MAX-16384},hi{INT64_MIN+8192,INT64_MAX};
    Queries q;
    for(unsigned n=0;n<300;++n){
        if(n%4==0)q.push_back({lo[0]+I(rng()%8193),lo[1]+I(rng()%16385)});
        else if(n%4==1)q.push_back({INT64_MAX,lo[1]});
        else if(n%4==2)q.push_back({lo[0],INT64_MIN});
        else q.push_back(hi);
        Tile a(lo,hi,q),b(lo,hi,q,PackMode::scalar);ck(a.same_encoding(b));pack_checks+=q.size();
    }
    Triangle ta{{lo,{hi[0],lo[1]},hi}};
    Prepared direct(lo,hi,ta);Locations ra;
    for(auto x:q)ra.push_back(manti::geometry71::locate(ta[0],ta[1],ta[2],x,manti::geometry71::Mode::gmp));
    for(auto mode:{Mode::scalar,Mode::adaptive}){
        ck(direct.locate_direct(q,mode)==ra);auto bytes=direct.locate_direct_bytes(q,mode);
        for(std::size_t j=0;j<ra.size();++j)ck(bytes.at(j)==static_cast<std::uint8_t>(ra[j]));
        checks+=2*ra.size();
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    Tile a({0,0},{10,10},{{0,0},{5,5}}),b({1,0},{11,10},{{1,0}});
    Prepared t(a,Triangle{{{0,0},{10,0},{0,10}}});
    invalid([&]{Tile bad({0,0},{16385,1},{});});
    invalid([&]{Tile bad({1,0},{0,1},{});});
    invalid([&]{Prepared bad(a,Triangle{{{0,0},{11,0},{0,10}}});});
    invalid([&]{t.locate(b);});
    invalid([&]{t.locate(a,static_cast<Mode>(99));});
    invalid([&]{t.locate_bytes(b);});
    invalid([&]{t.locate_bytes(a,static_cast<Mode>(99));});
    invalid([&]{Tile bad({0,0},{1,1},{},static_cast<PackMode>(99));});
    invalid([&]{Prepared bad({0,0},{16385,1},Triangle{{{0,0},{1,0},{0,1}}});});
    invalid([&]{t.locate_direct({},static_cast<Mode>(99));});
    invalid([&]{t.locate_direct_bytes({},static_cast<Mode>(99));});
    std::cout<<"pack_checks="<<pack_checks<<" checks="<<checks<<" rejects="<<rejects<<"\n";
}
