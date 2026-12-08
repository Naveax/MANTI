#include "lanes38.hpp"
#include <cassert>
#include <random>
#include <iostream>
using namespace u38;
int main(){size_t checks=0,reject=0;std::mt19937_64 r(3833);for(unsigned w=2;w<=64;++w){for(size_t n:{1,3,7,65,257}){std::vector<W>a(n),b(n);for(size_t i=0;i<n;++i){a[i]=r()&mask(w/2);b[i]=r()&mask(w-w/2);}auto p=Packed::unsigned_pack(a,w),q=Packed::unsigned_pack(b,w),z=p;Packed::mul(z,z,q);for(size_t i=0;i<n;++i){assert(z.get(i)==I(U(a[i])*b[i]));++checks;}z=q;Packed::mul(z,p,z);for(size_t i=0;i<n;++i){assert(z.get(i)==I(U(a[i])*b[i]));++checks;}for(size_t i=0;i<n;++i){a[i]=r()&mask(w-1);b[i]=1+r()%mask(w-1);}p=Packed::unsigned_pack(a,w);q=Packed::unsigned_pack(b,w);z=p;Packed::div(z,z,q);for(size_t i=0;i<n;++i){assert(z.get(i)==I(a[i]/b[i]));++checks;}z=q;Packed::div(z,p,z);for(size_t i=0;i<n;++i){assert(z.get(i)==I(a[i]/b[i]));++checks;}b.back()=0;q=Packed::unsigned_pack(b,w);z=p;try{Packed::div(z,p,q);assert(false);}catch(const std::domain_error&){++reject;}for(size_t i=0;i<n;++i){assert(z.get(i)==I(a[i]));++checks;}}}
auto a=Packed::pack({INT64_MAX},64);I ref=INT64_MAX;for(int i=0;i<64;++i){Packed::addsub(a,a,a,false);ref*=2;assert(a.get(0)==ref);++checks;}try{Packed::addsub(a,a,a,false);assert(false);}catch(const std::overflow_error&){++reject;}assert(a.get(0)==ref);++checks;
auto b=Packed::pack({INT64_MIN},64);ref=INT64_MIN;for(int i=0;i<64;++i){Packed::addsub(b,b,b,false);ref*=2;assert(b.get(0)==ref);++checks;}try{Packed::addsub(b,b,b,false);assert(false);}catch(const std::overflow_error&){++reject;}assert(b.get(0)==ref);++checks;
std::cout<<"{\"checks\":"<<checks<<",\"rejections\":"<<reject<<",\"mismatches\":0}\n";}
