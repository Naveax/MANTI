#pragma once
#include <gmpxx.h>
#include <vector>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <type_traits>
namespace u40 {
using W=uint64_t; using U=__uint128_t;
static_assert(GMP_NUMB_BITS==64 && std::is_same<W,mp_limb_t>::value);
inline W mask(size_t n){return n>=64?~W(0):n?(W(1)<<n)-1:0;}
inline size_t limbs(size_t w){return w/64+(w%64!=0);}
inline size_t bits(const W* p,size_t n){while(n && !p[n-1])--n;return n?(n-1)*64+64-__builtin_clzll(p[n-1]):0;}
class Packed {
 size_t n_,w_,bound_=0,guard_=0; // guard_ = exponent+1, zero means unbiased
 std::vector<W> words_;
 static size_t count(size_t n,size_t w){if(!w)throw std::invalid_argument("zero width");if(n && w>(SIZE_MAX-63)/n)throw std::length_error("size");auto s=limbs(n*w);if(s>size_t(std::numeric_limits<mp_size_t>::max()))throw std::length_error("GMP size");return s;}
 Packed(size_t n,size_t w):n_(n),w_(w),words_(count(n,w)){}
 static void shape(const Packed&o,const Packed&a,const Packed&b){if(o.n_!=a.n_||a.n_!=b.n_||o.w_!=a.w_||a.w_!=b.w_)throw std::invalid_argument("shape");}
public:
 static Packed empty(size_t n,size_t w){return Packed(n,w);}
 static Packed pack(const std::vector<W>&a,size_t n,size_t stride,size_t w,size_t guard=0){if(!stride||stride>SIZE_MAX/64||n>SIZE_MAX/stride||a.size()!=n*stride)throw std::invalid_argument("input shape");if(guard && guard>w)throw std::invalid_argument("guard");Packed p(n,w);p.guard_=guard;
 for(size_t i=0;i<n;++i){const W* v=a.data()+i*stride;size_t b=bits(v,stride);if(b>w||(guard&&b>=guard))throw std::overflow_error("input width");p.bound_=std::max(p.bound_,b);size_t off=i*w,s=off%64,k=off/64;
 for(size_t j=0;j<std::min(stride,limbs(w));++j){size_t nb=std::min(size_t(64),w-64*j);W x=v[j]&mask(nb);p.words_[k+j]|=x<<s;if(s&&nb>64-s)p.words_[k+j+1]|=x>>(64-s);}
 if(guard){size_t bit=off+guard-1;p.words_[bit/64]|=W(1)<<(bit%64);}}
 return p;}
 void unpack(size_t i,W*out,size_t len)const{if(i>=n_||len<limbs(w_))throw std::invalid_argument("unpack");size_t off=i*w_,s=off%64,k=off/64;for(size_t j=0;j<limbs(w_);++j){size_t nb=std::min(size_t(64),w_-j*64);W x=words_[k+j]>>s;if(s&&nb>64-s)x|=words_[k+j+1]<<(64-s);out[j]=x&mask(nb);}std::fill(out+limbs(w_),out+len,0);}
 mpz_class value(size_t i)const{std::vector<W> v(limbs(w_));unpack(i,v.data(),v.size());mpz_class z;mpz_import(z.get_mpz_t(),v.size(),-1,8,0,0,v.data());if(guard_)z-=mpz_class(1)<<(guard_-1);return z;}
 static void add(Packed&o,const Packed&a,const Packed&b){shape(o,a,b);if(a.guard_||b.guard_)throw std::invalid_argument("biased addition");size_t k=std::max(a.bound_,b.bound_);if(k==a.w_&&a.bound_&&b.bound_)throw std::overflow_error("sum bound");k+=bool(a.bound_&&b.bound_);if(!o.words_.empty()&&mpn_add_n(o.words_.data(),a.words_.data(),b.words_.data(),o.words_.size()))throw std::logic_error("carry invariant");o.bound_=k;o.guard_=0;}
 // Each encoded lane is 2^g+x-y; x,y<2^g, so subtraction never borrows across lanes.
 static void sub(Packed&o,const Packed&a,const Packed&b){shape(o,a,b);size_t g=a.guard_;if(!g||b.guard_||a.bound_>=g||b.bound_>=g)throw std::overflow_error("guard bound");if(!o.words_.empty()&&mpn_sub_n(o.words_.data(),a.words_.data(),b.words_.data(),o.words_.size()))throw std::logic_error("borrow invariant");o.bound_=g;o.guard_=g; // result may not be reused as guarded input: bound_==guard_
 }
 const std::vector<W>&raw()const{return words_;}size_t bytes()const{return words_.size()*8;}size_t width()const{return w_;}
};
}
