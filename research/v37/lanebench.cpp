#include "lanes37.hpp"
#include <random>
#include <chrono>
#include <iostream>
#include <algorithm>
#include <cassert>
#include <type_traits>
using namespace lanes37;using C=std::chrono::steady_clock;
volatile W sink=0;
template<class T,W K> __attribute__((noinline)) void native_k(T*o,const T*a,const T*b,size_t n){for(size_t i=0;i<n;++i)o[i]=T(T(a[i])*T(K)+T(b[i]));}
template<class T> void native(T*o,const T*a,const T*b,size_t n,W k){if(k==1)native_k<T,1>(o,a,b,n);else if(k==3)native_k<T,3>(o,a,b,n);else native_k<T,7>(o,a,b,n);}
template<class T> double base(const std::vector<W>&a,const std::vector<W>&b,W k){std::vector<T>x(a.begin(),a.end()),y(b.begin(),b.end()),o(a.size());std::vector<double>ts;for(int r=0;r<9;++r){auto t=C::now();native(o.data(),x.data(),y.data(),x.size(),k);auto e=C::now();sink^=o[r];if(r>1)ts.push_back(std::chrono::duration<double,std::nano>(e-t).count());}for(size_t i=0;i<a.size();++i)assert(W(o[i])==a[i]*k+b[i]);std::sort(ts.begin(),ts.end());return ts[ts.size()/2];}
int main(int argc,char**argv){std::mt19937_64 r(std::stoull(argv[1]));size_t n=16387;std::cout<<"bits,k,width,scalar_ns,avx_ns,native_ns,full_ns,bytes,native_bytes,raw64_ns,checks\n";for(W k:{1,3,7})for(unsigned b=1;b<=63;++b){U mx=U(mask(b))*(k+1);if(mx>UINT64_MAX)continue;unsigned minw=bits(W(mx));std::vector<W>a(n),y(n);for(size_t i=0;i<n;++i){a[i]=r()&mask(b);y[i]=r()&mask(b);}a[0]=y[0]=mask(b);unsigned stdw=minw<=8?8:minw<=16?16:minw<=32?32:64;double ref=stdw==8?base<uint8_t>(a,y,k):stdw==16?base<uint16_t>(a,y,k):stdw==32?base<uint32_t>(a,y,k):base<uint64_t>(a,y,k);double raw64=base<uint64_t>(a,y,k);std::vector<unsigned> ws;for(unsigned w=minw;w<=64;++w)ws.push_back(w);std::shuffle(ws.begin(),ws.end(),r);for(unsigned w:ws){auto x=pack(a,w),z=pack(y,w);auto o=x;std::vector<double>s,v,f;for(int rep=0;rep<7;++rep){for(int j=0;j<2;++j){bool simd=(rep+j)%2;auto t=C::now();affine(o,x,z,k,simd);auto e=C::now();sink^=o.words[rep%o.words.size()];if(rep)(simd?v:s).push_back(std::chrono::duration<double,std::nano>(e-t).count());}for(size_t i=0;i<n;++i)assert(get(o,i)==a[i]*k+y[i]);} // cold conversion: uint64 input and output, not same as typed resident baseline
for(int rep=0;rep<3;++rep){auto t=C::now();auto p=pack(a,w),q=pack(y,w),out=p;affine(out,p,q,k,true);std::vector<W>decoded(n);for(size_t i=0;i<n;++i)decoded[i]=get(out,i);auto e=C::now();sink^=decoded[rep];for(size_t i=0;i<n;++i)assert(decoded[i]==a[i]*k+y[i]);f.push_back(std::chrono::duration<double,std::nano>(e-t).count());}auto med=[](auto&v){std::sort(v.begin(),v.end());return v[v.size()/2];};std::cout<<b<<','<<k<<','<<w<<','<<med(s)<<','<<med(v)<<','<<ref<<','<<med(f)<<','<<o.words.size()*8<<','<<n*stdw/8<<','<<raw64<<','<<10*n<<'\n';}} // rejected overflow and layout
try{auto a=pack({7},3),o=a;affine(o,a,a,1,true);assert(false);}catch(const std::overflow_error&){}try{auto a=pack({8},3);assert(false);}catch(const std::invalid_argument&){} }
