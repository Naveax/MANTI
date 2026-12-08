#include "wide39.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <cassert>
#include <numeric>
using namespace u39;using C=std::chrono::steady_clock;volatile W sink=0;
V rnd(std::mt19937_64&r,unsigned b){V v{};for(unsigned j=0;j<4;++j){unsigned nb=b>j*64?std::min(64u,b-j*64):0;v[j]=r()&mask(nb);}return v;}
template<unsigned A,unsigned O> __attribute__((noinline)) void native(W*out,const W*a,const W*b,size_t n){for(size_t i=0;i<n;++i){U c=0;for(unsigned j=0;j<A;++j){c=U(a[i*A+j])+b[i*A+j]+(c>>64);out[i*O+j]=W(c);}if constexpr(O>A)out[i*O+A]=W(c>>64);}}
template<unsigned A,unsigned O> __attribute__((noinline)) void gbase(W*out,const W*a,const W*b,size_t n){for(size_t i=0;i<n;++i){W c=mpn_add_n(out+i*O,a+i*A,b+i*A,A);if constexpr(O>A)out[i*O+A]=c;}}
using F=void(*)(W*,const W*,const W*,size_t);
std::pair<F,F> funcs(unsigned a,unsigned o){if(a==1)return {native<1,2>,gbase<1,2>};if(a==2&&o==2)return {native<2,2>,gbase<2,2>};if(a==2)return {native<2,3>,gbase<2,3>};if(a==3&&o==3)return {native<3,3>,gbase<3,3>};if(a==3)return {native<3,4>,gbase<3,4>};return {native<4,4>,gbase<4,4>};}
double med(std::vector<double> a){std::sort(a.begin(),a.end());return a[a.size()/2];}
int main(int argc,char**argv){std::mt19937_64 r(std::stoull(argv[1]));size_t n=1027;std::cout<<"bits,width,n,packed_ns,native_ns,gmp_ns,packed_bytes,typed_bytes,full_ns,checks\n";for(unsigned b=64;b<=255;++b){unsigned A=(b+63)/64,O=(b+64)/64;std::vector<V>x(n),y(n),ref(n);std::vector<W>a(n*A),d(n*A),o(n*O);for(size_t i=0;i<n;++i){x[i]=rnd(r,b);y[i]=rnd(r,b);}for(unsigned j=0;j<4;++j)x[0][j]=y[0][j]=mask(b>j*64?std::min(64u,b-j*64):0);for(size_t i=0;i<n;++i){ref[i]=add(x[i],y[i]);for(unsigned j=0;j<A;++j){a[i*A+j]=x[i][j];d[i*A+j]=y[i][j];}}auto f=funcs(A,O);std::vector<unsigned> widths(256-b);std::iota(widths.begin(),widths.end(),b+1);std::shuffle(widths.begin(),widths.end(),r);
for(unsigned w:widths){auto p=Wide::pack(x,w),q=Wide::pack(y,w),z=Wide::empty_like(p),expect=Wide::pack(ref,w);std::vector<double> ts[3];for(int k=0;k<9;++k){int ord[]={0,1,2};std::shuffle(ord,ord+3,r);for(int mode:ord){auto t=C::now();if(mode==0)Wide::sum(z,p,q);else (mode==1?f.first:f.second)(o.data(),a.data(),d.data(),n);auto end=C::now();if(k>=2)ts[mode].push_back(std::chrono::duration<double,std::nano>(end-t).count());if(mode==0){sink^=z.checksum();assert(z.raw()==expect.raw());}else{sink^=o.back();for(size_t i=0;i<n;++i)for(unsigned j=0;j<O;++j)assert(o[i*O+j]==ref[i][j]);}}}
auto t=C::now();std::vector<V> xx(n),yy(n);for(size_t i=0;i<n;++i)for(unsigned j=0;j<A;++j){xx[i][j]=a[i*A+j];yy[i][j]=d[i*A+j];}auto pp=Wide::pack(xx,w),qq=Wide::pack(yy,w),zz=Wide::empty_like(pp);Wide::sum(zz,pp,qq);for(size_t i=0;i<n;++i){V v=zz.get(i);for(unsigned j=0;j<O;++j)o[i*O+j]=v[j];}auto e=C::now();for(size_t i=0;i<n;++i)for(unsigned j=0;j<O;++j)assert(o[i*O+j]==ref[i][j]);for(size_t i=0;i<n;++i)assert(z.get(i)==ref[i]);sink^=o.back();std::cout<<b<<','<<w<<','<<n<<','<<med(ts[0])<<','<<med(ts[1])<<','<<med(ts[2])<<','<<z.bytes()<<','<<n*O*8<<','<<std::chrono::duration<double,std::nano>(e-t).count()<<','<<29*n<<'\n';}}
return 0;
}
