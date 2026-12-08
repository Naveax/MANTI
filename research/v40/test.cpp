#include "packed40.hpp"
#include <random>
#include <iostream>
#include <cassert>
using namespace u40;
mpz_class val(const W*p,size_t l){mpz_class z;mpz_import(z.get_mpz_t(),l,-1,8,0,0,p);return z;}
int main(){std::mt19937_64 r(401);size_t checks=0,cases=0,rejected=0;std::vector<size_t> widths;for(size_t b=1;b<=513;++b)widths.push_back(b);for(size_t b:{769,1024,2049,4097,16385,65537,1048577})widths.push_back(b);for(auto w:widths)for(size_t n:{0,1,3,17,65}){if(w>16385&&n>3)continue;size_t b=w-1,L=std::max(size_t(1),limbs(b));std::vector<W>x(n*L),y(n*L);for(size_t i=0;i<n;++i)for(size_t j=0;j<L;++j){auto m=mask(b>64*j?b-64*j:0);x[i*L+j]=r()&m;y[i*L+j]=r()&m;if(i==0){x[i*L+j]=0;y[i*L+j]=m;}if(i==1){x[i*L+j]=m;y[i*L+j]=0;}if(i==2)x[i*L+j]=y[i*L+j]=m;}
 auto a=Packed::pack(x,n,L,w),d=Packed::pack(y,n,L,w),g=Packed::pack(x,n,L,w,w),o=Packed::empty(n,w),s=Packed::empty(n,w);Packed::add(o,a,d);Packed::sub(s,g,d);for(size_t i=0;i<n;++i){auto X=val(x.data()+i*L,L),Y=val(y.data()+i*L,L);assert(a.value(i)==X);assert(d.value(i)==Y);assert(o.value(i)==X+Y);assert(s.value(i)==X-Y);checks+=4;}Packed::add(a,a,d);Packed::sub(g,g,d);assert(a.raw()==o.raw());assert(g.raw()==s.raw());++cases;
 try{Packed::sub(s,g,d);assert(false);}catch(const std::overflow_error&){++rejected;}}
 for(size_t w=1;w<=256;++w){size_t L=limbs(w);std::vector<W>x(L,~W(0));x.back()&=mask(w%64?w%64:64);auto a=Packed::pack(x,1,L,w),z=Packed::empty(1,w);try{Packed::add(z,a,a);assert(false);}catch(const std::overflow_error&){++rejected;}try{Packed::pack(x,1,L,w,w);assert(false);}catch(const std::overflow_error&){++rejected;}}
 std::cout<<"{\"widths\":"<<widths.size()<<",\"cases\":"<<cases<<",\"comparisons\":"<<checks<<",\"rejected\":"<<rejected<<"}\n";
}
