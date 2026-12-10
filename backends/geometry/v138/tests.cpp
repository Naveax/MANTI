#include "tile.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry138;
void ck(bool b){if(!b)throw std::runtime_error("V138 parity");}
int main(){
    std::mt19937_64 rng(1380101);std::size_t checks=0,rejects=0;
    for(Point lo:{Point{INT64_MIN,INT64_MAX-16384},Point{-8192,-8192},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        for(unsigned n:{0u,1u,7u,8u,9u,15u,16u,17u,255u,256u,257u,511u,512u,513u}){
            Queries q;for(unsigned j=0;j<n;++j)q.push_back(j%11<8?Point{INT64_MAX,INT64_MAX}:Point{lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)});
            for(unsigned count:{0u,1u,2u,4u,8u,32u}){
                std::vector<Triangle> ts;std::vector<Locations> ref;std::vector<Bytes> bytes;
                for(unsigned k=0;k<count;++k){
                    Triangle t;for(auto& p:t)p={lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)};
                    if(k%4==0)t[2]=t[1];
                    if(k%4==1)t={{{lo[0],lo[1]},{hi[0],lo[1]},{lo[0],hi[1]}}};
                    ts.push_back(t);ref.emplace_back();bytes.emplace_back();
                    for(auto p:q){auto v=manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp);ref.back().push_back(v);bytes.back().push_back(static_cast<std::uint8_t>(v));}
                }
                Batch batch(lo,hi,ts);
                for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                    if(mode==Mode::avx2&&!manti::geometry124::available())continue;
                    ck(batch.locate(q,mode)==ref);ck(batch.locate_bytes(q,mode)==bytes);checks+=2*q.size()*count;
                }
            }
        }
    }
    // Complete exterior blocks and mixed degenerate rows must survive
    // skipped stores, including the scalar tail.
    {
        Point lo{0,0},hi{16384,16384};Queries q(513,Point{INT64_MAX,INT64_MIN});
        q[255]={0,0};q[256]={1,1};q[512]={2,2};
        Triangle a{{{0,0},{4,0},{0,4}}},b{{{1,1},{2,2},{3,3}}};
        Batch batch(lo,hi,{a,b});
        auto out=batch.locate(q);auto bytes=batch.locate_bytes(q);
        for(std::size_t k=0;k<2;++k)for(std::size_t j=0;j<q.size();++j){
            auto t=k?b:a;auto ref=manti::geometry71::locate(t[0],t[1],t[2],q[j],manti::geometry71::Mode::gmp);
            ck(out[k][j]==ref);ck(bytes[k][j]==static_cast<std::uint8_t>(ref));checks+=2;
        }
    }
    // Exhaust every ordered triangle and query on a 4x4 lattice.
    // Include negative edges with another zero edge, all winding orders,
    // collinearity, vertex boundary and outside-sentinel precedence.
    {
        Point lo{0,0},hi{3,3};Queries grid;
        for(I y=0;y<=3;++y)for(I x=0;x<=3;++x)grid.push_back({x,y});
        Queries queries=grid;queries.push_back({-1,0});queries.push_back({INT64_MAX,INT64_MIN});
        std::vector<Triangle> ts;
        for(auto a:grid)for(auto b:grid)for(auto c:grid)ts.push_back({a,b,c});
        Batch batch(lo,hi,ts);
        for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
            if(mode==Mode::avx2&&!manti::geometry124::available())continue;
            auto out=batch.locate(queries,mode);auto bytes=batch.locate_bytes(queries,mode);
            ck(out.size()==ts.size()&&bytes.size()==ts.size());
            for(std::size_t k=0;k<ts.size();++k)for(std::size_t j=0;j<queries.size();++j){
                auto t=ts[k];auto ref=manti::geometry71::locate(t[0],t[1],t[2],queries[j],manti::geometry71::Mode::gmp);
                ck(out[k][j]==ref);ck(bytes[k][j]==static_cast<std::uint8_t>(ref));checks+=2;
            }
        }
    }
    // Exercise strictly interior, strictly exterior, boundary-only and
    // mixed sentinel blocks at both coordinate extremes, both windings.
    for(I origin:{INT64_MIN,INT64_MAX-16384}){
        Point lo{origin,origin},hi{origin+16384,origin+16384};
        Triangle t{{lo,{hi[0],lo[1]},{lo[0],hi[1]}}},rev{{t[2],t[1],t[0]}},deg{{lo,lo,hi}};
        std::vector<Triangle> ts{t,rev,deg};
        Queries q;
        for(unsigned g=0;g<5;++g)for(unsigned j=0;j<256;++j){
            if(g==0)q.push_back({origin+10+I(j%64),origin+10+I(j%64)});
            else if(g==1)q.push_back({hi[0]-I(j%64),hi[1]-I(j%64)});
            else if(g==2)q.push_back({origin+I(j),origin});
            else if(g==3)q.push_back(j%7?Point{origin+100,origin+100}:Point{INT64_MIN,INT64_MAX});
            else q.push_back({origin+I(j%2),hi[1]});
        }
        q.push_back(hi);
        Batch b(lo,hi,ts);
        for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
            if(mode==Mode::avx2&&!manti::geometry124::available())continue;
            auto out=b.locate(q,mode);auto bytes=b.locate_bytes(q,mode);
            for(std::size_t k=0;k<ts.size();++k)for(std::size_t j=0;j<q.size();++j){
                auto a=ts[k];auto ref=manti::geometry71::locate(a[0],a[1],a[2],q[j],manti::geometry71::Mode::gmp);
                ck(out[k][j]==ref);ck(bytes[k][j]==static_cast<std::uint8_t>(ref));checks+=2;
            }
        }
    }
    // Admission can be wrong about clustering, never about geometry.
    // Block 0: sample looks local but unsampled points include far exterior.
    // Block 1: dispersed sample, exact fallback must run.
    // Block 2: local with rejected points, and a scalar tail.
    {
        Point lo{0,0},hi{16384,16384};
        Triangle t{{lo,{hi[0],0},{0,hi[1]}}},rev{{t[2],t[1],t[0]}},deg{{lo,lo,hi}};
        std::vector<Triangle> ts{t,rev,deg};
        Queries q(769,Point{100,100});
        q[1]={16384,16384};q[2]={0,0};
        for(unsigned j=0;j<256;++j)q[256+j]={I((j%2)*16384),I((j%2)*16384)};
        for(unsigned s=0;s<8;++s)q[256+s*255/7]={I((s%2)*16384),I((s%2)*16384)};
        for(unsigned j=0;j<256;++j)if(j%3==1)q[512+j]={INT64_MIN,INT64_MAX};
        q.back()={0,0};
        for(auto policy:{BoundsPolicy::adaptive,BoundsPolicy::always,BoundsPolicy::never}){
            Batch b(lo,hi,ts,policy);AdmissionStats stats;
            auto out=b.locate(q,Mode::adaptive,&stats);auto bytes=b.locate_bytes(q);
            if(manti::geometry124::available()){
                ck(stats.bounds_blocks+stats.plain_blocks==3);
                if(policy==BoundsPolicy::adaptive)ck(stats.bounds_blocks>0&&stats.plain_blocks>0);
                if(policy==BoundsPolicy::always)ck(stats.bounds_blocks==3);
                if(policy==BoundsPolicy::never)ck(stats.plain_blocks==3);
            }else ck(stats.bounds_blocks==0&&stats.plain_blocks==0);
            for(std::size_t k=0;k<ts.size();++k)for(std::size_t j=0;j<q.size();++j){
                auto a=ts[k];auto ref=manti::geometry71::locate(a[0],a[1],a[2],q[j],manti::geometry71::Mode::gmp);
                ck(out[k][j]==ref);ck(bytes[k][j]==static_cast<std::uint8_t>(ref));checks+=2;
            }
        }
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    invalid([&]{Batch bad({0,0},{16385,1},{});});
    invalid([&]{Batch bad({1,0},{0,1},{});});
    invalid([&]{Batch bad({0,0},{1,1},{Triangle{{{0,0},{2,0},{0,1}}}});});
    Batch empty({0,0},{1,1},{});invalid([&]{empty.locate({},static_cast<Mode>(99));});
    invalid([&]{empty.locate_bytes({},static_cast<Mode>(99));});
    invalid([&]{Batch bad({0,0},{1,1},{},static_cast<BoundsPolicy>(99));});
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}
