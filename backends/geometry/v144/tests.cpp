#include "reuse.hpp"
#include <iostream>
#include <random>
using namespace manti::geometry144;
using manti::geometry140::ByteRows;using manti::geometry140::scalar;
void ck(bool b){if(!b)throw std::runtime_error("V144 parity");}
Summary oracle(const std::vector<Triangle>& ts,const Queries& q){
    ByteRows rows;
    for(const auto& t:ts){rows.emplace_back();for(auto p:q)rows.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));}
    return scalar(rows,q.size());
}
int main(){
    std::mt19937_64 rng(1440101);std::size_t checks=0,rejects=0;
    for(Point lo:{Point{INT64_MIN,INT64_MAX-16384},Point{0,0},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        Triangle a{{lo,{hi[0],lo[1]},{lo[0],hi[1]}}};
        Triangle b{{hi,{hi[0],lo[1]},{lo[0],hi[1]}}};
        Triangle d{{lo,lo,hi}};
        std::vector<Triangle> all;
        for(auto t:{a,b,d}){
            std::sort(t.begin(),t.end());
            do{all.push_back(t);}while(std::next_permutation(t.begin(),t.end()));
        }
        std::shuffle(all.begin(),all.end(),rng);
        for(unsigned n:{0u,1u,7u,8u,9u,63u,64u,255u,256u,257u,513u}){
            Queries q;
            for(unsigned j=0;j<n;++j){
                if(j<256)q.push_back(lo);
                else if(j%5==0)q.push_back({INT64_MAX,INT64_MAX});
                else q.push_back({lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)});
            }
            for(auto ts:{all,std::vector<Triangle>{},std::vector<Triangle>{a},std::vector<Triangle>{a,b,d}}){
                const auto ref=oracle(ts,q);
                for(auto policy:{ReusePolicy::off,ReusePolicy::always,ReusePolicy::adaptive})for(auto repeat:{RepeatPolicy::off,RepeatPolicy::adaptive}){
                    Batch p(lo,hi,ts,policy,repeat);
                    ck(p.size()==ts.size());
                    ck(p.evaluated_size()<=ts.size());if(policy==ReusePolicy::off)ck(!p.reused()&&p.evaluated_size()==ts.size());
                    for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                        if(mode==Mode::avx2&&!native_available())continue;
                        ck(p.summarize(q,mode)==ref);checks+=4*ts.size()+1;
                    }
                    // Prepared plan reused with unrelated queries.
                    Queries other{hi,lo,{lo[0]+1,lo[1]+1}};
                    ck(p.summarize(other)==oracle(ts,other));checks+=4*ts.size()+1;
                }
            }
        }
    }
    // Exhaust ordered triples of four points. Equal vertex multisets are
    // grouped, but distinct multisets must not be silently identified.
    {
        Point lo{0,0},hi{1,1};Queries q{{0,0},{0,1},{1,0},{1,1},{2,2}};
        std::vector<Triangle> ts;
        for(unsigned a=0;a<4;++a)for(unsigned b=0;b<4;++b)for(unsigned c=0;c<4;++c)ts.push_back({q[a],q[b],q[c]});
        const auto ref=oracle(ts,q);
        for(auto policy:{ReusePolicy::off,ReusePolicy::always,ReusePolicy::adaptive}){
            Batch p(lo,hi,ts,policy);if(policy==ReusePolicy::always)ck(p.reused()&&p.evaluated_size()==20);ck(p.summarize(q)==ref);checks+=4*ts.size()+1;
        }
    }
    {
        Point lo{0,0},hi{16384,16384};std::vector<Triangle> ts;
        for(I i=0;i<128;++i)ts.push_back(Triangle{{{i+1,0},{16384,i+1},{0,16384}}});
        Queries q{{0,0},{100,100},{16384,16384},{INT64_MAX,INT64_MIN}};
        Batch unique(lo,hi,ts,ReusePolicy::always);ck(!unique.reused()&&unique.evaluated_size()==128);
        ck(unique.summarize(q)==oracle(ts,q));checks+=513;
        ts[1]=ts[0];std::swap(ts[1][0],ts[1][1]);
        Batch miss(lo,hi,ts,ReusePolicy::adaptive),force(lo,hi,ts,ReusePolicy::always);
        ck(!miss.reused()&&miss.evaluated_size()==128&&force.evaluated_size()==127);
        ck(miss.summarize(q)==oracle(ts,q));ck(force.summarize(q)==oracle(ts,q));checks+=1026;
        ts.back()=ts[0];std::rotate(ts.back().begin(),ts.back().begin()+1,ts.back().end());
        Batch hit(lo,hi,ts,ReusePolicy::adaptive);ck(hit.reused()&&hit.evaluated_size()==126);
        ck(hit.summarize(q)==oracle(ts,q));checks+=513;
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    for(auto policy:{ReusePolicy::off,ReusePolicy::always,ReusePolicy::adaptive}){
        invalid([&]{Batch p({0,0},{16385,1},{},policy);});
        invalid([&]{Batch p({0,0},{1,1},{Triangle{{{0,0},{1,0},{2,1}}}},policy);});
        invalid([&]{Batch p({0,0},{1,1},{},policy,static_cast<RepeatPolicy>(99));});
    }
    invalid([&]{Batch p({0,0},{1,1},{},static_cast<ReusePolicy>(99));});
    Batch empty({0,0},{1,1},{});invalid([&]{empty.summarize({},static_cast<Mode>(99));});
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}
