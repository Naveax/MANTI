#include "packed.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <random>
#include <iostream>
using namespace manti::geometry108;
using OracleWide=boost::multiprecision::int256_t;
void ck(bool b){if(!b)throw std::runtime_error("V108 parity");}
int oracle(const Case3& a){
    std::array<std::array<OracleWide,3>,4> p{};
    for(unsigned i=0;i<4;++i)for(unsigned j=0;j<3;++j)p[i][j]=a[i][j];
    OracleWide x=p[1][0]-p[0][0],y=p[1][1]-p[0][1],z=p[1][2]-p[0][2];
    OracleWide u=p[2][0]-p[0][0],v=p[2][1]-p[0][1],w=p[2][2]-p[0][2];
    OracleWide r=p[3][0]-p[0][0],s=p[3][1]-p[0][1],t=p[3][2]-p[0][2];
    OracleWide d=x*(v*t-w*s)-y*(u*t-w*r)+z*(u*s-v*r);return (d>0)-(d<0);
}
int main(){
    std::mt19937_64 rng(1080108);std::size_t checks=0,wide=0;
    for(unsigned n:{0u,1u,7u,8u,9u,15u,16u,17u,16387u})for(unsigned profile=0;profile<5;++profile){
        Rows rows(n);Signs expected;std::size_t fallback=0;
        for(unsigned i=0;i<n;++i){
            auto& a=rows[i];I origin=i%2?INT64_MAX-65536:INT64_MIN+65536;
            for(auto& p:a)for(auto& v:p){
                if(profile==0)v=I(rng()%2001)-1000;
                if(profile==1)v=origin+I(rng()%32768);
                if(profile==2)v=I(rng()%65536)-32768;
                if(profile==3)v=static_cast<I>(rng());
                if(profile==4)v=i%8?I(rng()%2001)-1000:static_cast<I>(rng());
            }
            if(i%17==0)a[3]=a[2];
            expected.push_back(oracle(a));
            bool fits=true;
            for(unsigned j=1;j<4;++j)for(unsigned k=0;k<3;++k){
                OracleWide v=OracleWide(a[j][k])-a[0][k];if(v>32767||v< -32767)fits=false;
            }
            if(!fits)++fallback;
        }
        Packed prepared(rows);ck(prepared.fallback_count()==fallback);
        // The representation owns its data; later caller edits cannot forge range proof.
        rows.clear();rows.shrink_to_fit();
        for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
            if(mode==Mode::avx2&&!avx2_available())continue;
            ck(prepared.evaluate(mode)==expected);checks+=n;
        }
        wide+=fallback;
    }
    Rows edge{
        Case3{{{INT64_MIN,INT64_MIN,INT64_MIN},{INT64_MIN+32767,INT64_MIN,INT64_MIN},{INT64_MIN,INT64_MIN+32767,INT64_MIN},{INT64_MIN,INT64_MIN,INT64_MIN+32767}}},
        Case3{{{0,0,0},{32768,0,0},{0,32767,0},{0,0,-32767}}},
        Case3{{{INT64_MIN,0,0},{INT64_MAX,0,0},{0,1,0},{0,0,1}}}};
    Packed p(edge);ck(p.fallback_count()==2);Signs expected;for(auto& a:edge)expected.push_back(oracle(a));
    ck(p.evaluate()==expected);checks+=edge.size();
    try{p.evaluate(static_cast<Mode>(99));throw std::logic_error("mode accepted");}catch(const std::invalid_argument&){}
    std::cout<<"checks="<<checks<<" fallback_rows="<<wide<<" avx2="<<avx2_available()<<"\n";
}
