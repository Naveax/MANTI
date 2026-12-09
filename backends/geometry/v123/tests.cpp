#include "triangle.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry123;
void ck(bool b){if(!b)throw std::runtime_error("V123 parity");}
int main(){
    std::mt19937_64 rng(1230101);std::size_t checks=0;std::array<std::size_t,4> tiers{};
    auto verify=[&](const Triangle& t,const Queries& q){
        Locations ref;for(auto p:q)ref.push_back(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));
        Prepared a(t);
        ck(a.locate(q)==ref);checks+=q.size();++tiers[static_cast<unsigned>(a.tier())];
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
        Prepared a(t);ck((a.tier()==Tier::native64)==(span==(I(1)<<30)));
        verify(t,{{INT64_MAX-span,INT64_MIN},{INT64_MAX,INT64_MIN+span},{INT64_MAX-span+1,INT64_MIN+1}});
    }
    for(I span:{I(1)<<62,(I(1)<<62)+1}){
        Triangle t{{{INT64_MAX-span,INT64_MIN},{INT64_MAX,INT64_MIN},{INT64_MAX-span,INT64_MIN+span}}};
        verify(t,{{INT64_MAX-span,INT64_MIN},{INT64_MAX,INT64_MIN+span},{INT64_MAX-span+1,INT64_MIN+1}});
    }
    verify(Triangle{{{INT64_MIN,INT64_MIN},{INT64_MAX,INT64_MIN},{INT64_MIN,INT64_MAX}}},
        {{INT64_MIN,INT64_MIN},{INT64_MAX,INT64_MAX},{0,-1},{-1,0},{0,0}});
    Prepared a(Triangle{{{0,0},{1,0},{0,1}}});
    ck(a.locate({}).empty());
    ck(a.tier()==Tier::native64);
    ck(Prepared(Triangle{{{0,0},{1,1},{2,2}}}).tier()==Tier::degenerate);
#if defined(__SIZEOF_INT128__)
    ck(Prepared(Triangle{{{0,0},{I(1)<<62,0},{0,1}}}).tier()==Tier::native128);
    ck(Prepared(Triangle{{{0,0},{(I(1)<<62)+1,0},{0,1}}}).tier()==Tier::sign_only);
    ck(tiers[2]>0);
#endif
    ck(tiers[0]>0&&tiers[1]>0&&tiers[3]>0);
    std::cout<<"checks="<<checks<<" tiers="<<tiers[0]<<','<<tiers[1]<<','<<tiers[2]<<','<<tiers[3]<<"\n";
}
