#pragma once
#include "../v239/matrix.hpp"
#include <random>
#include <numeric>
namespace manti::matrix240fixture{
using namespace manti::matrix239;
inline Values make(Shape s,unsigned groups,unsigned density,unsigned style,std::mt19937_64& rng){
 Values b(s.k*s.n),base(groups*s.n);
 for(unsigned g=0;g<groups;++g){
   auto* r=base.data()+g*s.n;
   for(std::size_t j=0;j<s.n;++j)r[j]=I(rng()%85)-42;
   r[0]=1;r[1]=I(g)+2;r[2]=-42;
 }
 std::vector<std::size_t> ids(s.k);std::iota(ids.begin(),ids.end(),0);
 std::shuffle(ids.begin(),ids.end(),rng);
 for(std::size_t x=0;x<s.k*density/100;++x){
   auto g=x%groups;auto k=ids[x];I w=style==0?I((x/groups)%3+1):I((x/groups)%2+2);
   if((x/groups)%2)w=-w;
   for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=w*base[g*s.n+j];
 }
 // Ensure gate witness deterministically without altering row content:
 // move two proportional nonunit rows to the first two positions.
 auto find=[&](I x){for(std::size_t k=0;k<s.k;++k)if(b[k*s.n]==x&&b[k*s.n+1]==x*2)return k;throw std::runtime_error("fixture witness");};
 auto x=find(style==0?1:2);std::swap_ranges(b.begin(),b.begin()+s.n,b.begin()+x*s.n);
 auto y=find(style==0?-2:-3);std::swap_ranges(b.begin()+s.n,b.begin()+2*s.n,b.begin()+y*s.n);
 return b;
}
inline Values oracle(Shape s,const Values&a,const Values&b){
 Values out(s.m*s.n);
 for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k){auto x=a[i*s.k+k];for(std::size_t j=0;j<s.n;++j)out[i*s.n+j]+=x*b[k*s.n+j];}
 return out;
}
}
