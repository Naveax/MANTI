#include "wide39.hpp"
#include "signed39.hpp"
#include <cassert>
#include <random>
#include <iostream>
using namespace u39;
V rnd(std::mt19937_64&r,unsigned b){V v{};for(unsigned j=0;j<4;++j){unsigned nb=b>j*64?std::min(64u,b-j*64):0;v[j]=r()&mask(nb);}return v;}
mpz_class z(const V&v){mpz_class a;mpz_import(a.get_mpz_t(),4,-1,8,0,0,v.data());return a;}
int main(){std::mt19937_64 r(3900);size_t cases=0,checks=0,reject=0,sc=0;for(unsigned w=1;w<=256;++w)for(size_t n:{0,1,2,3,7,17,65,129}){std::vector<V>a(n),b(n);for(size_t i=0;i<n;++i){a[i]=rnd(r,w-1);b[i]=rnd(r,w-1);}auto p=Wide::pack(a,w),q=Wide::pack(b,w),o=Wide::empty_like(p);Wide::sum(o,p,q);for(size_t i=0;i<n;++i){assert(z(o.get(i))==z(a[i])+z(b[i]));assert(p.get(i)==a[i]);assert(q.get(i)==b[i]);checks+=3;}auto alias=p;Wide::sum(alias,alias,q);assert(alias.raw()==o.raw());++cases;}
for(unsigned w=1;w<=256;++w){V v{};v[(w-1)/64]=W(1)<<((w-1)%64);auto p=Wide::pack({v},w),o=Wide::empty_like(p);try{Wide::sum(o,p,p);assert(false);}catch(const std::overflow_error&){++reject;}assert(o.get(0)==V{});}
for(unsigned b=1;b<=63;++b)for(size_t n:{0,1,3,17,65,257})for(bool div:{false,true}){if(!div&&b>32)continue;unsigned w=div?b+1:2*b;std::vector<int64_t>a(n),d(n);for(size_t i=0;i<n;++i){a[i]=int64_t(r()&mask(b));d[i]=int64_t(r()&mask(b));if(div&&!d[i])d[i]=1;if(r()&1)a[i]=-a[i];if(r()&1)d[i]=-d[i];}SignedPacked p(SignedBatch(a,d,w,div));p.run();for(size_t i=0;i<n;++i){assert(p.get(i)==native_signed(a[i],d[i],div));++sc;}}
for(int64_t a:{INT64_MIN,INT64_MAX,int64_t(-1),int64_t(0),int64_t(1)})for(int64_t b:{INT64_MIN,INT64_MAX,int64_t(-1),int64_t(1)})for(bool div:{false,true}){mpz_class v=signed_exact(mpz_class(a),mpz_class(b),div);I x=native_signed(a,b,div);bool neg=x<0;UW m=neg?UW(0)-UW(x):UW(x);V t{W(m),W(m>>64),0,0};assert(v==(neg?-z(t):z(t)));++sc;}
for(unsigned b=65;b<=256;++b){mpz_class a=-(mpz_class(1)<<b)+13,d=(mpz_class(1)<<(b/2))+7;assert(signed_exact(a,d,false)==a*d);assert(signed_exact(a,d,true)==a/d);sc+=2;}mpz_class a=-(mpz_class(1)<<1048576)+3;assert(signed_exact(a,mpz_class(-2),false)==-2*a);++sc;
try{SignedBatch({1},{0},2,true);assert(false);}catch(const std::domain_error&){++reject;}try{signed_exact(1,0,true);assert(false);}catch(const std::domain_error&){++reject;}
std::cout<<"{\"wide_cases\":"<<cases<<",\"wide_checks\":"<<checks<<",\"signed_checks\":"<<sc<<",\"rejections\":"<<reject<<",\"mismatches\":0}\n";}
