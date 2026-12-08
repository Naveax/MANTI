#include "lanes38.hpp"
#include <random>
#include <cassert>
#include <iostream>
using namespace u38;
int main(){std::mt19937_64 r(381);size_t cases=0,checks=0,reject=0;for(unsigned w=1;w<=64;++w)for(size_t n:{0,1,2,3,7,8,15,16,17,31,32,63,64,65,129,257})for(int rep=0;rep<4;++rep){W lim=mask(w)/2;std::vector<int64_t>a(n),b(n);for(size_t i=0;i<n;++i){a[i]=int64_t(r()%(lim+1))-int64_t(lim/2);b[i]=int64_t(r()%(lim+1))-int64_t(lim/2);}auto p=Packed::pack(a,w),q=Packed::pack(b,w),o=Packed::empty_like(p);for(bool sub:{false,true}){Packed::addsub(o,p,q,sub);for(size_t i=0;i<n;++i){assert(o.get(i)==(sub?I(a[i])-b[i]:I(a[i])+b[i]));++checks;}auto alias=p;Packed::addsub(alias,alias,q,sub);for(size_t i=0;i<n;++i){assert(alias.get(i)==o.get(i));++checks;}++cases;}
std::vector<W>x(n),y(n);unsigned b1=w/2,b2=w-b1;for(size_t i=0;i<n;++i){x[i]=r()&mask(b1);y[i]=r()&mask(b2);}auto px=Packed::unsigned_pack(x,w),py=Packed::unsigned_pack(y,w),out=Packed::empty_like(px);Packed::mul(out,px,py);for(size_t i=0;i<n;++i){assert(out.get(i)==I(U(x[i])*y[i]));++checks;}++cases;
if(w>=2){for(size_t i=0;i<n;++i){x[i]=r()&mask(w-1);y[i]=1+r()%mask(w-1);}px=Packed::unsigned_pack(x,w);py=Packed::unsigned_pack(y,w);out=Packed::empty_like(px);Packed::div(out,px,py);for(size_t i=0;i<n;++i){assert(out.get(i)==I(x[i]/y[i]));++checks;}++cases;}}
for(unsigned w=1;w<=64;++w){auto a=Packed::unsigned_pack({mask(w)},w),o=Packed::empty_like(a);try{Packed::addsub(o,a,a,false);assert(false);}catch(const std::overflow_error&){++reject;}if(w>=2){auto b=Packed::unsigned_pack({0},w),p=Packed::unsigned_pack({1},w);try{Packed::div(p,p,b);assert(false);}catch(const std::domain_error&){++reject;}assert(p.get(0)==1);}}
// signed extremes using full-width offsets
for(auto a: {INT64_MIN,INT64_MAX})for(auto b:{INT64_MIN,INT64_MAX}){auto p=Packed::pack({a},64),q=Packed::pack({b},64),o=Packed::empty_like(p);Packed::addsub(o,p,q,true);assert(o.get(0)==I(a)-b);++checks;Packed::addsub(o,p,q,false);assert(o.get(0)==I(a)+b);++checks;}
std::cout<<"{\"cases\":"<<cases<<",\"checks\":"<<checks<<",\"rejections\":"<<reject<<",\"mismatches\":0}\n";}
