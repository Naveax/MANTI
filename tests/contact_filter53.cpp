#include "manti/contact_filter8.hpp"
#include <random>
#include <iostream>
#include <stdexcept>
using namespace manti::detail;
int main(){
    std::mt19937_64 rng(530053);auto f=select_contact_filter8(true);std::uint64_t checks=0;
    for(std::int64_t r:{1,2,32768,65536,1048576})for(unsigned n=0;n<20000;++n){
        ContactPoint p{};ContactPoints8 q{};
        for(unsigned t=0;t<3;++t){p[t]=(n%2?1:-1)*(std::int64_t(1)<<39);for(auto& v:q)v[t]=p[t]+static_cast<std::int64_t>(rng()%(4*r+1))-2*r;}
        q[n%8]=p;q[(n+1)%8]=p;q[(n+1)%8][n%3]+=r;q[(n+2)%8][n%3]=-p[n%3];
        q[(n+3)%8]=p;q[(n+3)%8][n%3]-=r-1;
        auto a=scalar_contacts8(p,q,r),b=f(p,q,r);
        if(a.mask!=b.mask||a.distance2!=b.distance2)throw std::runtime_error("eight-lane mismatch");
        for(unsigned i=0;i<8;++i){std::uint64_t sum=0;bool near=true;
            for(unsigned t=0;t<3;++t){auto d=p[t]-q[i][t];auto m=static_cast<std::uint64_t>(d<0?-d:d);if(m>=static_cast<std::uint64_t>(r)){near=false;break;}sum+=m*m;}
            bool hit=near&&sum<static_cast<std::uint64_t>(r*r);
            if(hit!=bool(b.mask&(1u<<i))||(hit&&sum!=static_cast<std::uint64_t>(b.distance2[i])))throw std::runtime_error("oracle mismatch");++checks;
        }
    }
    if(select_contact_filter8(false)!=scalar_contacts8)throw std::runtime_error("forced scalar");
    std::cout<<"lane_checks="<<checks<<" avx512="<<contact_avx512_available()<<'\n';
}
