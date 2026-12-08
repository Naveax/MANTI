#pragma once
#include "kernels42.hpp"
#include "native_simd42.hpp"
#include "wide41.hpp"
#include "profiles42.hpp"
#include <memory>
namespace u42 {
// Explicit opt-in to this host's measured resident profile. Unknown profiles and one-shot inputs use the reference.
template<size_t N> const Profile* select_profile(const Profile(&p)[N],unsigned b,size_t n,unsigned d,size_t budget,bool use_profile){if(!use_profile)return nullptr;for(auto&v:p)if(v.b==b&&v.n==n&&v.d==d&&v.bytes<=budget)return &v;return nullptr;}
template<class T> class NarrowPlan{unsigned b,d;size_t n;int mode=0;bool ready=false;std::unique_ptr<Layout> l;std::vector<T>x,y,z;std::vector<W>px,py,pz;public:
 NarrowPlan(std::vector<T>a,std::vector<T>c,unsigned bits,unsigned depth,bool resident_profile=false,size_t packed_budget=SIZE_MAX):b(bits),d(depth),n(a.size()){static_assert(std::is_unsigned_v<T>);if(!d||b>62||b>sizeof(T)*8||n!=c.size())throw std::invalid_argument("shape/width/depth");for(size_t i=0;i<n;i++)if(a[i]>mask(b)||c[i]>mask(b))throw std::overflow_error("bound");auto p=select_profile(narrow_profiles,b,n,d,packed_budget,resident_profile);size_t minbytes=b<=8?1:b<=16?2:b<=32?4:8;if(p&&sizeof(T)==minbytes){l=std::make_unique<Layout>(n,b,p->w);mode=p->mode;px=l->pack_t(a);py=l->pack_t(c);pz.resize(l->words);}else{x=std::move(a);y=std::move(c);z.resize(n);}}
 bool packed_selected()const{return bool(l);}void run(){if(l){if(b==1){for(size_t i=0;i<pz.size();i++)pz[i]=px[i]&py[i];}else packed(*l,px,py,pz,d,mode);}else native_simd(x,y,z,b,d);ready=true;}
 std::vector<T> output()const{if(!ready)throw std::logic_error("not run");if(!l)return z;std::vector<T>o(n);l->unpack_t(pz,o);return o;}
};
class WidePlan{unsigned b,d;size_t n;bool ready=false;std::unique_ptr<u41::Plan> p;std::vector<W>px,py,pz;std::vector<mpz_class>x,y,z;public:
 WidePlan(std::vector<mpz_class>a,std::vector<mpz_class>c,unsigned bits,unsigned depth,bool resident_profile=false,size_t packed_budget=SIZE_MAX):b(bits),d(depth),n(a.size()){if(!d||!b||b>1048576||n!=c.size())throw std::invalid_argument("shape/width/depth");for(size_t i=0;i<n;i++){if(a[i]<0||c[i]<0||mpz_sizeinbase(a[i].get_mpz_t(),2)>b||mpz_sizeinbase(c[i].get_mpz_t(),2)>b)throw std::overflow_error("bound");}auto f=select_profile(wide_profiles,b,n,d,packed_budget,resident_profile);if(f){p=std::make_unique<u41::Plan>(n,f->w,b,3,2,true,true);size_t L=(b+63)/64;std::vector<W>tmp(n*L);for(size_t i=0;i<n;i++)mpz_export(tmp.data()+i*L,nullptr,-1,8,0,0,a[i].get_mpz_t());px=p->pack(tmp,L);std::fill(tmp.begin(),tmp.end(),0);for(size_t i=0;i<n;i++)mpz_export(tmp.data()+i*L,nullptr,-1,8,0,0,c[i].get_mpz_t());py=p->pack(tmp,L);pz.resize(p->words());}else{x=std::move(a);y=std::move(c);z.resize(n);}}
 bool packed_selected()const{return bool(p);}void run(){if(p){for(unsigned j=0;j<d;j++){p->mul(pz.data(),j?pz.data():px.data());if(mpn_add_n(pz.data(),pz.data(),py.data(),p->words()))throw std::logic_error("carry");p->div_const<2>(pz.data(),pz.data());}}else{for(size_t i=0;i<n;i++){z[i]=x[i];for(unsigned j=0;j<d;j++){mpz_mul_ui(z[i].get_mpz_t(),z[i].get_mpz_t(),3);mpz_add(z[i].get_mpz_t(),z[i].get_mpz_t(),y[i].get_mpz_t());mpz_fdiv_q_2exp(z[i].get_mpz_t(),z[i].get_mpz_t(),2);}}}ready=true;}
 std::vector<mpz_class> output()const{if(!ready)throw std::logic_error("not run");if(!p)return z;std::vector<mpz_class>o(n);std::vector<W>tmp((p->width()+63)/64);for(size_t i=0;i<n;i++){p->unpack(pz.data(),i,tmp.data(),tmp.size());mpz_import(o[i].get_mpz_t(),tmp.size(),-1,8,0,0,tmp.data());}return o;}
};
}
