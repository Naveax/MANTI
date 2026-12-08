#pragma once
#include "lanes38.hpp"
#include <gmpxx.h>
namespace u39 {
using I=__int128_t;using UW=__uint128_t;
inline uint64_t mag(int64_t x){return x<0?uint64_t(0)-uint64_t(x):uint64_t(x);}
// Sign bits separate; no signed overflow, including INT64_MIN / -1.
class SignedBatch {friend class SignedPacked;std::vector<uint64_t> mag_a,mag_b,negative;unsigned w;bool divide;size_t n;
public:
 SignedBatch(const std::vector<int64_t>&a,const std::vector<int64_t>&b,unsigned width,bool div):w(width),divide(div),n(a.size()){if(a.size()!=b.size()||!w||w>64)throw std::invalid_argument("shape");mag_a.resize(n);mag_b.resize(n);negative.resize(n/64+(n%64!=0));for(size_t i=0;i<n;++i){mag_a[i]=mag(a[i]);mag_b[i]=mag(b[i]);if(div&&!b[i])throw std::domain_error("zero");if((a[i]<0)!=(b[i]<0))negative[i/64]|=uint64_t(1)<<(i%64);}}
};
class SignedPacked {u38::Packed a_,b_,o_;std::vector<uint64_t> sign_;bool divide_;size_t n_;
public:explicit SignedPacked(const SignedBatch&v):a_(u38::Packed::unsigned_pack(v.mag_a,v.w)),b_(u38::Packed::unsigned_pack(v.mag_b,v.w)),o_(u38::Packed::empty_like(a_)),sign_(v.negative),divide_(v.divide),n_(v.n){}
 void run(){if(divide_)u38::Packed::div(o_,a_,b_);else u38::Packed::mul(o_,a_,b_);}
 I get(size_t i)const{auto v=o_.get(i);return ((sign_[i/64]>>(i%64))&1)?-v:v;}
 size_t bytes()const{return o_.bytes()+sign_.size()*8;}uint64_t checksum()const{return o_.checksum();}
};
inline mpz_class signed_exact(const mpz_class&a,const mpz_class&b,bool divide){mpz_class out;if(divide){if(b==0)throw std::domain_error("zero");mpz_tdiv_q(out.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());}else mpz_mul(out.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());return out;}
// Checked native fallback for the int64 API, including products exceeding a 64-bit packed lane.
inline I native_signed(int64_t a,int64_t b,bool div){if(div){if(!b)throw std::domain_error("zero");return I(a)/I(b);}return I(a)*I(b);}
}
