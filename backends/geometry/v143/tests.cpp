#include "reuse.hpp"
#include <iostream>
#include <random>
using namespace manti::geometry143;
using manti::geometry140::ByteRows;using manti::geometry140::scalar;
void ck(bool b){if(!b)throw std::runtime_error("V143 parity");}
Summary oracle(const std::vector<Triangle>& ts,const Queries& q){
    ByteRows rows;
    for(const auto& t:ts){rows.emplace_back();for(auto p:q)rows.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));}
    return scalar(rows,q.size());
}
int main(){
    std::mt19937_64 rng(1430101);std::size_t checks=0,rejects=0;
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
                for(auto index:{IndexMode::sorted,IndexMode::tree})for(auto repeat:{RepeatPolicy::off,RepeatPolicy::adaptive}){
                    Batch p(lo,hi,ts,index,repeat);
                    ck(p.size()==ts.size());
                    ck(p.unique_size()==(ts.empty()?0:ts.size()==1?1:3));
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
        for(auto index:{IndexMode::sorted,IndexMode::tree}){
            Batch p(lo,hi,ts,index);ck(p.unique_size()==20);ck(p.summarize(q)==ref);checks+=4*ts.size()+1;
        }
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    for(auto index:{IndexMode::sorted,IndexMode::tree}){
        invalid([&]{Batch p({0,0},{16385,1},{},index);});
        invalid([&]{Batch p({0,0},{1,1},{Triangle{{{0,0},{1,0},{2,1}}}},index);});
        invalid([&]{Batch p({0,0},{1,1},{},index,static_cast<RepeatPolicy>(99));});
    }
    invalid([&]{Batch p({0,0},{1,1},{},static_cast<IndexMode>(99));});
    Batch empty({0,0},{1,1},{});invalid([&]{empty.summarize({},static_cast<Mode>(99));});
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}
