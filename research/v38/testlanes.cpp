#include "lanes37.hpp"
#include <cassert>
#include <random>
#include <iostream>
using namespace lanes37;
int main(){std::mt19937_64 r(37300);size_t cases=0,checks=0,reject=0;for(unsigned w=1;w<=64;++w)for(W k:{W(0),W(1),W(3),W(7),UINT64_MAX})for(size_t n:{0,1,3,4,5,31,32,33,63,64,65,127,129,257}){W lim=W(U(mask(w))/(U(k)+1));std::vector<W>a(n),b(n);for(size_t i=0;i<n;++i){a[i]=lim?r()%(lim==UINT64_MAX?lim:lim+1):0;b[i]=lim?r()%(lim==UINT64_MAX?lim:lim+1):0;}if(n)a[0]=b[0]=lim;auto p=pack(a,w),q=pack(b,w),o=p;for(bool simd:{false,true}){affine(o,p,q,k,simd);for(size_t i=0;i<n;++i){assert(U(get(o,i))==U(a[i])*k+b[i]);++checks;}auto alias=p;affine(alias,alias,q,k,simd);for(size_t i=0;i<n;++i){assert(get(alias,i)==get(o,i));++checks;}++cases;}}
for(unsigned w=1;w<=64;++w){auto p=pack({mask(w)},w),o=p;try{affine(o,p,p,1,true);assert(false);}catch(const std::overflow_error&){++reject;}}
try{auto p=pack({1},1),q=pack({1,1},1),o=p;affine(o,p,q,1,true);assert(false);}catch(const std::invalid_argument&){++reject;}
try{pack({1},0);assert(false);}catch(const std::invalid_argument&){++reject;}
std::cout<<"{\"cases\":"<<cases<<",\"comparisons\":"<<checks<<",\"rejections\":"<<reject<<",\"mismatches\":0}\n";}
