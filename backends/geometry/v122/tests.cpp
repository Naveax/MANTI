#include "triangle.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry122;
void ck(bool b){if(!b)throw std::runtime_error("V122 parity");}
int main(){
    std::mt19937_64 rng(1220101);std::size_t checks=0,native=0,gmp=0,rejects=0;
    auto verify=[&](const Triangle& t,const Queries& q){
        Locations ref;for(auto p:q)ref.push_back(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));
        Prepared a(t);
        for(auto mode:{Mode::native,Mode::portable}){
            Stats s;ck(a.locate(q,mode,&s)==ref);
            ck(s.native+s.portable+s.rejected+s.degenerate==q.size());
            native+=s.native;gmp+=s.portable;checks+=q.size();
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
        Prepared a(t);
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
    try{a.locate({},static_cast<Mode>(99));throw std::logic_error("mode accepted");}catch(const std::invalid_argument&){++rejects;}
    ck(gmp>0);
#if defined(__SIZEOF_INT128__)
    ck(native>0);
#endif
    using Wide=manti::geometry117::Wide;
    std::size_t products=0;
    auto check_product=[&](U a,U b){
        auto p=portable_product(a,b),n=native_product(a,b);
        Wide exact=Wide(a)*Wide(b),actual=(Wide(p.hi)<<64)+p.lo;
        ck(actual==exact&&p.hi==n.hi&&p.lo==n.lo);++products;
    };
    std::array<U,7> boundaries{0,1,UINT64_C(0xffffffff),UINT64_C(0x100000000),UINT64_C(1)<<63,UINT64_MAX-1,UINT64_MAX};
    for(auto a:boundaries)for(auto b:boundaries)check_product(a,b);
    for(unsigned k=0;k<100000;++k)check_product(rng(),rng());
    std::cout<<"product_checks="<<products<<"\n";std::cout<<"checks="<<checks<<" native="<<native<<" gmp="<<gmp<<" rejects="<<rejects<<"\n";
}
