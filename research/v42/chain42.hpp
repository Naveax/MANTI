#pragma once
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace u42 {
using W=uint64_t;
inline W mask(unsigned b){return b>=64?~W(0):b?(W(1)<<b)-1:0;}
struct Layout { unsigned b,w,lanes; W keep; size_t n,words;
 Layout(size_t n_,unsigned b_,unsigned w_):b(b_),w(w_),n(n_){if(b>62||w<b+2||w>64)throw std::invalid_argument("width");lanes=64/w;words=n/lanes+(n%lanes!=0);keep=0;for(unsigned j=0;j<lanes;j++)keep|=mask(b)<<(j*w);}
 template<class T> std::vector<W> pack_t(const std::vector<T>&x)const{if(x.size()!=n)throw std::invalid_argument("shape");std::vector<W> a(words);for(size_t i=0;i<n;i++){if(x[i]>mask(b))throw std::overflow_error("input bound");a[i/lanes]|=W(x[i])<<((i%lanes)*w);}return a;}
 std::vector<W> pack(const std::vector<W>&x)const{return pack_t(x);}
 template<class T> void unpack_t(const std::vector<W>&a,std::vector<T>&x)const{if(a.size()!=words||x.size()!=n)throw std::invalid_argument("shape");for(size_t i=0;i<n;i++)x[i]=T((a[i/lanes]>>((i%lanes)*w))&mask(b));}
 std::vector<W> unpack(const std::vector<W>&a)const{if(a.size()!=words)throw std::invalid_argument("shape");std::vector<W>x(n);for(size_t i=0;i<n;i++)x[i]=(a[i/lanes]>>((i%lanes)*w))&mask(b);return x;}
};
inline W step(W x,W y,W keep){return ((3*x+y)>>2)&keep;}
}
