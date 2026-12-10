#include "tile.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry139;
void ck(bool b){if(!b)throw std::runtime_error("V139 parity");}
int main(){
    std::size_t checks=0,rejects=0;std::mt19937_64 rng(1390101);
    // Exhaust all 4^8 logical code patterns; verify raw canonical planes.
    for(unsigned p=0;p<65536;++p){
        Bytes src;unsigned low=0,high=0;
        for(unsigned i=0;i<8;++i){unsigned c=(p>>(2*i))&3;src.push_back(static_cast<std::uint8_t>(c));low|=(c&1)<<i;high|=((c>>1)&1)<<i;}
        auto row=PlaneRow::encode(src);ck(row.words().size()==1&&row.words()[0]==(low|(high<<8)));ck(row.bytes()==src);
        for(unsigned i=0;i<8;++i)ck(row.at(i)==src[i]);checks+=8;
    }
    for(unsigned n=0;n<33;++n)for(unsigned c=0;c<4;++c){
        PlaneRow row(n,static_cast<Location>(c));ck(row.bytes()==Bytes(n,static_cast<std::uint8_t>(c)));
        ck(row==PlaneRow::encode(row.bytes()));checks+=n;
        if(n%8){unsigned mask=(1u<<(n%8))-1;ck((row.words().back()&~(mask|(mask<<8)))==0);}
    }
    auto verify=[&](Point lo,Point hi,const Queries& q,const std::vector<Triangle>& ts){
        std::vector<Bytes> ref;
        for(auto& t:ts){ref.emplace_back();for(auto p:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));}
        Batch batch(lo,hi,ts);auto expected=encode_rows(ref);
        for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
            if(mode==Mode::avx2&&!manti::geometry124::available())continue;
            auto rows=batch.locate_planes(q,mode);ck(rows==expected);ck(decode_rows(rows)==ref);
            for(std::size_t k=0;k<ts.size();++k)for(std::size_t j=0;j<q.size();++j)ck(rows[k].at(j)==ref[k][j]);
            checks+=q.size()*ts.size();
        }
    };
    for(Point lo:{Point{INT64_MIN,INT64_MAX-16384},Point{-8192,-8192},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        std::vector<Triangle> ts{{{lo,{hi[0],lo[1]},{lo[0],hi[1]}}},{{lo,lo,hi}}};
        for(unsigned k=0;k<8;++k){Triangle t;for(auto& p:t)p={lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)};ts.push_back(t);}
        for(unsigned n:{0u,1u,7u,8u,9u,255u,256u,257u,513u}){
            Queries q;for(unsigned j=0;j<n;++j)q.push_back(j%5==0?Point{INT64_MIN,INT64_MAX}:Point{lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)});
            verify(lo,hi,q,ts);verify(lo,hi,q,{});
        }
        Queries q;
        for(unsigned j=0;j<1025;++j){
            unsigned g=j/256;
            if(g==0)q.push_back({lo[0]+10+I(j%64),lo[1]+10+I(j%64)});
            else if(g==1)q.push_back({hi[0]-I(j%64),hi[1]-I(j%64)});
            else if(g==2)q.push_back({lo[0]+I(j%256),lo[1]});
            else q.push_back(j%3?lo:Point{INT64_MAX,INT64_MAX});
        }verify(lo,hi,q,ts);
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    for(unsigned c=4;c<256;++c)invalid([&]{PlaneRow::encode({static_cast<std::uint8_t>(c)});});
    invalid([&]{PlaneRow bad(1,static_cast<Location>(4));});
    invalid([&]{Batch bad({0,0},{16385,1},{});});
    invalid([&]{Batch bad({0,0},{1,1},{Triangle{{{0,0},{2,0},{0,1}}}});});
    Batch empty({0,0},{1,1},{});invalid([&]{empty.locate_planes({},static_cast<Mode>(99));});
    try{PlaneRow(0).at(0);throw std::logic_error("accepted");}catch(const std::out_of_range&){++rejects;}
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}
