#include "triangle.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry125;
void ck(bool b){if(!b)throw std::runtime_error("V125 parity");}
int main(){
    std::mt19937_64 rng(1250101);std::size_t checks=0,native=0,gmp=0,rejects=0,eight=0,early=0;
    auto verify=[&](const Triangle& t,const Queries& q){
        Locations ref;for(auto p:q)ref.push_back(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));
        Prepared a(t);
        for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2,Mode::four}){
            if((mode==Mode::avx2||mode==Mode::four)&&!available())continue;
            Stats s;ck(a.locate(q,mode,&s)==ref);
            ck(s.vector_rows+s.scalar_rows+s.fallback_rows==q.size());
            ck(s.eight_rows<=s.vector_rows&&s.early_reject_rows<=s.eight_rows);
            if(mode==Mode::four)ck(s.eight_rows==0);
            eight+=s.eight_rows;early+=s.early_reject_rows;native+=s.vector_rows;gmp+=s.fallback_rows;checks+=q.size();
        }
    };
    for(unsigned k=0;k<192;++k){
        I origin=k%2?INT64_MAX-2048:INT64_MIN+2048;Triangle t;
        for(auto& p:t)for(auto& x:p)x=k%3==0?origin+I(rng()%1024):k%3==1?I(rng()%2048)-1024:static_cast<I>(rng());
        if(k%11==0)t[2]=t[1];
        Queries q{t[0],t[1],t[2],{INT64_MIN,INT64_MAX},{INT64_MAX,INT64_MIN}};
        for(unsigned i=0;i<256;++i){
            if(k%3==0)q.push_back({origin+I(rng()%2048),origin+I(rng()%2048)});
            else if(k%3==1)q.push_back({I(rng()%4096)-2048,I(rng()%4096)-2048});
            else q.push_back({static_cast<I>(rng()),static_cast<I>(rng())});
        }verify(t,q);
        std::swap(t[1],t[2]);verify(t,q);
    }
    for(I span:{I(1)<<30,(I(1)<<30)+1}){
        Triangle t{{{INT64_MAX-span,INT64_MIN},{INT64_MAX,INT64_MIN},{INT64_MAX-span,INT64_MIN+span}}};
        Prepared a(t);ck(a.compact()==(span==(I(1)<<30)));
        verify(t,{{INT64_MAX-span,INT64_MIN},{INT64_MAX,INT64_MIN+span},{INT64_MAX-span+1,INT64_MIN+1}});
    }
    for(I span:{I(1)<<62,(I(1)<<62)+1}){
        Triangle t{{{INT64_MAX-span,INT64_MIN},{INT64_MAX,INT64_MIN},{INT64_MAX-span,INT64_MIN+span}}};
        verify(t,{{INT64_MAX-span,INT64_MIN},{INT64_MAX,INT64_MIN+span},{INT64_MAX-span+1,INT64_MIN+1}});
    }
    verify(Triangle{{{INT64_MIN,INT64_MIN},{INT64_MAX,INT64_MIN},{INT64_MIN,INT64_MAX}}},
        {{INT64_MIN,INT64_MIN},{INT64_MAX,INT64_MAX},{0,-1},{-1,0},{0,0}});
    for(unsigned n:{0u,1u,3u,4u,5u,7u,8u,9u,17u}){
        Queries q;for(unsigned i=0;i<n;++i)q.push_back(i%3==0?Point{INT64_MIN,INT64_MAX}:i%3==1?Point{1,1}:Point{0,1});
        verify(Triangle{{{0,0},{2,0},{0,2}}},q);
        verify(Triangle{{{0,0},{1,1},{2,2}}},q);
    }
    for(I span:{I(1)<<14,(I(1)<<14)+1}){
        Triangle t{{{INT64_MAX-span,INT64_MIN},{INT64_MAX,INT64_MIN},{INT64_MAX-span,INT64_MIN+span}}};
        Prepared a(t);ck(a.narrow()==(span==(I(1)<<14)));
        Queries q(16,Point{INT64_MIN,INT64_MAX});
        q.insert(q.end(),{t[0],t[1],t[2],{INT64_MAX-span+1,INT64_MIN+1},{INT64_MAX,INT64_MAX}});
        verify(t,q);
    }
    Prepared a(Triangle{{{0,0},{1,0},{0,1}}});
    ck(a.locate({}).empty());
    try{a.locate({},static_cast<Mode>(99));throw std::logic_error("mode accepted");}catch(const std::invalid_argument&){++rejects;}
    ck(gmp>0);if(available())ck(native>0&&eight>0&&early>0);std::cout<<"checks="<<checks<<" native="<<native<<" gmp="<<gmp<<" eight="<<eight<<" early="<<early<<" rejects="<<rejects<<"\n";
}
