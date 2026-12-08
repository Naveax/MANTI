#pragma once
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <limits>
namespace u38 {
using W=uint64_t; using U=__uint128_t; using I=__int128_t;
inline W mask(unsigned w){return w==64?~W(0):w?(W(1)<<w)-1:0;}
inline unsigned bits(W x){return x?64-__builtin_clzll(x):0;}
struct Layout {unsigned w,l; W low, used, guard; explicit Layout(unsigned width):w(width){if(w==0||w>64)throw std::invalid_argument("width");l=64/w;low=0;for(unsigned j=0;j<l;++j)low|=W(1)<<(j*w);used=low*mask(w);guard=low<<(w-1);} };
// Encoded nonnegative offsets from a common signed origin. Words never exposed for mutation.
class Packed {
 Layout lay_; size_t n_; I origin_; W max_; std::vector<W> words_;
 Packed(Layout l,size_t n,I o,W m):lay_(l),n_(n),origin_(o),max_(m),words_(n/l.l+(n%l.l!=0)){}
 static void match(const Packed&a,const Packed&b,const Packed&o){if(a.n_!=b.n_||a.n_!=o.n_||a.lay_.w!=b.lay_.w||a.lay_.w!=o.lay_.w)throw std::invalid_argument("layout");}
 static void clear_tail(Packed&o){unsigned r=o.n_%o.lay_.l;if(r)o.words_.back()&=mask(r*o.lay_.w);}
 public:
 static Packed pack(const std::vector<int64_t>&x,unsigned w){Layout l(w);I lo=x.empty()?0:*std::min_element(x.begin(),x.end());W m=0;Packed p(l,x.size(),lo,0);for(size_t i=0;i<x.size();++i){W v=W(I(x[i])-lo);if(v>mask(w))throw std::overflow_error("pack");m=std::max(m,v);p.words_[i/l.l]|=v<<((i%l.l)*w);}p.max_=m;return p;}
 static Packed unsigned_pack(const std::vector<W>&x,unsigned w){Layout l(w);Packed p(l,x.size(),0,0);for(size_t i=0;i<x.size();++i){W v=x[i];if(v>mask(w))throw std::overflow_error("pack");p.max_=std::max(p.max_,v);p.words_[i/l.l]|=v<<((i%l.l)*w);}return p;}
 static Packed empty_like(const Packed&p){return Packed(p.lay_,p.n_,0,0);}
 I get(size_t i)const{if(i>=n_)throw std::out_of_range("index");return origin_+I((words_[i/lay_.l]>>((i%lay_.l)*lay_.w))&mask(lay_.w));}
 size_t bytes()const{return words_.size()*sizeof(W);} W checksum()const{return words_.empty()?0:words_[0];} W maximum()const{return max_;} I origin()const{return origin_;}
 // Signed add/sub in offset domain; no cross-lane borrow because each digit <= maxB.
 static void addsub(Packed&o,const Packed&a,const Packed&b,bool sub){match(a,b,o);auto l=a.lay_;U bound=U(a.max_)+b.max_;if(bound>mask(l.w))throw std::overflow_error("addsub");I origin;if(sub){I t;if(__builtin_sub_overflow(a.origin_,b.origin_,&t)||__builtin_sub_overflow(t,I(b.max_),&origin))throw std::overflow_error("origin");}else if(__builtin_add_overflow(a.origin_,b.origin_,&origin))throw std::overflow_error("origin");I top;if(__builtin_add_overflow(origin,I(bound),&top))throw std::overflow_error("result");W fill=l.low*b.max_;for(size_t i=0;i<o.words_.size();++i)o.words_[i]=a.words_[i]+(sub?fill-b.words_[i]:b.words_[i]);o.origin_=origin;o.max_=W(bound);clear_tail(o);}
 // Independent unsigned multiplication by bit decomposition. Each partial sum bounded by final maximum.
 static void mul(Packed&o,const Packed&a,const Packed&b){match(a,b,o);auto l=a.lay_;if(a.origin_||b.origin_)throw std::invalid_argument("unsigned origin");U bound=U(a.max_)*b.max_;if(bound>mask(l.w))throw std::overflow_error("mul");unsigned rounds=bits(b.max_);W m=mask(l.w);for(size_t i=0;i<o.words_.size();++i){W x=a.words_[i],y=b.words_[i],z=0;for(unsigned j=0;j<rounds;++j){W sel=((y>>j)&l.low)*m;z+=(x&sel)<<j;}o.words_[i]=z;}o.origin_=0;o.max_=W(bound);}
 // Restoring division with an extra guard bit per lane. Divisor zero rejected by pack-time metadata? Validate each lane here via guard test.
 static void div(Packed&o,const Packed&a,const Packed&b){match(a,b,o);auto l=a.lay_;if(a.origin_||b.origin_||l.w<2||a.max_>= (W(1)<<(l.w-1))||b.max_>= (W(1)<<(l.w-1)))throw std::invalid_argument("div guard");W payload=mask(l.w-1);for(size_t i=0;i<b.words_.size();++i){W valid=l.guard;if(i+1==b.words_.size()&&b.n_%l.l)valid&=mask(unsigned(b.n_%l.l)*l.w);if(((b.words_[i]+l.low*payload)&valid)!=valid)throw std::domain_error("zero divisor");}unsigned rounds=bits(a.max_);for(size_t i=0;i<o.words_.size();++i){W x=a.words_[i],y=b.words_[i],rem=0,q=0;for(unsigned j=rounds;j-->0;){rem=(rem<<1)|((x>>j)&l.low);W test=(rem|l.guard)-y;W take=(test&l.guard)>>(l.w-1);rem-=y&(take*payload);q|=take<<j;}o.words_[i]=q;}o.origin_=0;o.max_=a.max_;clear_tail(o);}
};
}
