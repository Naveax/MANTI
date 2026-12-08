#pragma once
#include "packed40.hpp"
#include <numeric>
namespace u41 {
using namespace u40;
// Prepared, immutable plan. All inputs are validated at pack time; result bounds are propagated.
class Plan {
 size_t n_,w_,b_,s_,nw_; W k_; std::vector<W> keep_;
public:
 Plan(size_t n,size_t w,size_t b,W k,size_t s,bool prepare_div=true,bool compact=false):n_(n),w_(w),b_(b),s_(s),k_(k){
  if(!w||b>w||s==0||s>=64||w<s||!k||n>(SIZE_MAX-63)/w)throw std::invalid_argument("plan");
  size_t kb=64-__builtin_clzll(k); if(k!=1 && kb>w-b)throw std::overflow_error("mul bound");
  nw_=limbs(n*w); if(nw_>size_t(std::numeric_limits<mp_size_t>::max()))throw std::length_error("GMP size"); if(!prepare_div)return; size_t lanes=compact?std::min(n,64/std::gcd(w,size_t(64))):n; keep_.assign(limbs(lanes*w),~W(0));
  // Drop bits imported from the low end of the following lane by a global right shift.
  for(size_t i=0;i<lanes;++i){size_t pos=i*w+w-s,j=pos/64,t=pos%64;keep_[j]&=~(mask(s)<<t);if(t+s>64)keep_[j+1]&=~mask(t+s-64);}
  if(!keep_.empty()&&(lanes*w)%64)keep_.back()&=mask((lanes*w)%64);
 }
 size_t width()const{return w_;}size_t words()const{return nw_;}size_t metadata()const{return keep_.size()*8;}
 std::vector<W> pack(const std::vector<W>& a,size_t stride)const{if(!stride||stride>SIZE_MAX/64||n_>SIZE_MAX/stride||a.size()!=n_*stride)throw std::invalid_argument("shape");for(size_t i=0;i<n_;++i)if(bits(a.data()+i*stride,stride)>b_)throw std::overflow_error("input bound");return Packed::pack(a,n_,stride,w_).raw();}
 // Internal kernels: buffers from this plan, non-overlap or exact alias only, no untrusted raw input.
 void mul(W* o,const W* a)const{if(words()&&mpn_mul_1(o,a,words(),k_))throw std::logic_error("carry");}
 template<unsigned S=0> void shift(W* o,const W* a)const{size_t n=words();if(!n)return;if(keep_.empty()||(S&&s_!=S))throw std::logic_error("division mask/shift");unsigned s=S?S:s_;size_t j=0,period=keep_.size();while(j+1<n){size_t len=std::min(period,n-1-j);for(size_t k=0;k<len;++k)o[j+k]=((a[j+k]>>s)|(a[j+k+1]<<(64-s)))&keep_[k];j+=len;}o[n-1]=(a[n-1]>>s)&keep_[(n-1)%period];}
 void div(W* o,const W* a)const{shift(o,a);}
 template<unsigned S> void div_const(W* o,const W* a)const{static_assert(S>0&&S<64);shift<S>(o,a);}
 void unpack(const W* a,size_t i,W* out,size_t len)const{if(i>=n_||len<limbs(w_))throw std::invalid_argument("unpack");size_t off=i*w_,t=off%64,j=off/64;for(size_t k=0;k<limbs(w_);++k){size_t nb=std::min(size_t(64),w_-64*k);W x=a[j+k]>>t;if(t&&nb>64-t)x|=a[j+k+1]<<(64-t);out[k]=x&mask(nb);}std::fill(out+limbs(w_),out+len,0);}
};
// Exact arbitrary signed product and truncated quotient, independent lanes. GMP fallback, no claim of packed speed.
inline std::vector<mpz_class> general(const std::vector<mpz_class>&a,const std::vector<mpz_class>&b,bool division){if(a.size()!=b.size())throw std::invalid_argument("shape");if(division)for(auto&v:b)if(v==0)throw std::domain_error("zero divisor");std::vector<mpz_class> out(a.size());for(size_t i=0;i<a.size();++i){if(division)mpz_tdiv_q(out[i].get_mpz_t(),a[i].get_mpz_t(),b[i].get_mpz_t());else mpz_mul(out[i].get_mpz_t(),a[i].get_mpz_t(),b[i].get_mpz_t());}return out;}
}
