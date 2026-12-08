#pragma once
#include <gmp.h>
#include <array>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <type_traits>
namespace u39 {
using W=uint64_t; using U=__uint128_t; using V=std::array<W,4>;
static_assert(GMP_NUMB_BITS==64 && sizeof(mp_limb_t)==8 && std::is_same<W,mp_limb_t>::value,"64-bit GMP limbs required");
inline W mask(unsigned b){return b==64?~W(0):b?((W(1)<<b)-1):0;}
inline unsigned bits(const V&v){for(unsigned i=4;i-->0;)if(v[i])return i*64+64-__builtin_clzll(v[i]);return 0;}
inline V add(const V&a,const V&b){V o{};U c=0;for(unsigned k=0;k<4;++k){c=U(a[k])+b[k]+(c>>64);o[k]=W(c);}if(c>>64)throw std::overflow_error("256-bit output");return o;}
class Wide {unsigned w_,bound_;size_t n_;std::vector<W> words_;
 static size_t limbs(size_t n,unsigned w){if(!w||w>256)throw std::invalid_argument("width");if(n>(std::numeric_limits<size_t>::max()-63)/w)throw std::length_error("size");return (n*w+63)/64;}
 Wide(size_t n,unsigned w):w_(w),bound_(0),n_(n),words_(limbs(n,w)){}
public:
 static Wide pack(const std::vector<V>&a,unsigned w){Wide p(a.size(),w);for(size_t i=0;i<a.size();++i){unsigned b=bits(a[i]);if(b>w)throw std::overflow_error("width");p.bound_=std::max(p.bound_,b);size_t off=i*w;for(unsigned j=0;j<(w+63)/64;++j){unsigned nb=std::min(64u,w-j*64);W v=a[i][j]&mask(nb);size_t k=off/64+j;unsigned s=off%64;p.words_[k]|=v<<s;if(s&&nb>64-s)p.words_[k+1]|=v>>(64-s);}}return p;}
 static Wide empty_like(const Wide&p){return Wide(p.n_,p.w_);}
 V get(size_t i)const{if(i>=n_)throw std::out_of_range("index");V v{};size_t off=i*w_;unsigned s=off%64;for(unsigned j=0;j<(w_+63)/64;++j){unsigned nb=std::min(64u,w_-j*64);size_t k=off/64+j;W x=words_[k]>>s;if(s&&nb>64-s)x|=words_[k+1]<<(64-s);v[j]=x&mask(nb);}return v;}
 // Conservative bit-bound proof. No cross-lane carry because each sum is < 2^w.
 static void sum(Wide&o,const Wide&a,const Wide&b){if(a.w_!=b.w_||o.w_!=a.w_||a.n_!=b.n_||o.n_!=a.n_)throw std::invalid_argument("shape");unsigned k=std::max(a.bound_,b.bound_)+(a.bound_&&b.bound_?1:0);if(k>a.w_)throw std::overflow_error("lane carry");if(!o.words_.empty()) {auto c=mpn_add_n(o.words_.data(),a.words_.data(),b.words_.data(),o.words_.size());if(c)throw std::logic_error("bound invariant");}o.bound_=k;}
 size_t bytes()const{return words_.size()*8;}const std::vector<W>&raw()const{return words_;}W checksum()const{return words_.empty()?0:words_.back();}
};
}
