#include "manti/contact_filter.hpp"
#include <random>
#include <iostream>
#include <stdexcept>
using namespace manti::detail;
int main(){
    std::mt19937_64 rng(520052);
    const auto selected=select_contact_filter(true);
    std::uint64_t checks=0;
    for(std::int64_t r:{1,2,32768,65536,1048576}){
        for(unsigned n=0;n<20000;++n){
            ContactPoint p{};std::array<ContactPoint,4> q{};
            for(unsigned t=0;t<3;++t){
                p[t]=(n%2?1:-1)*(std::int64_t(1)<<39);
                for(unsigned i=0;i<4;++i){
                    const auto delta=static_cast<std::int64_t>(rng()% (4*r+1))-2*r;
                    q[i][t]=p[t]+delta;
                }
            }
            if(n%5==0)q[0]=p;
            if(n%5==1){q[1]=p;q[1][0]+=r;}
            if(n%5==2){q[2]=p;q[2][1]-=r;}
            if(n%5==3)q[3][0]=-p[0];
            if(n%5==4){q[0]=p;q[0][2]+=r-1;}
            auto a=scalar_contacts4(p,q,r), b=selected(p,q,r);
            if(a.mask!=b.mask||a.distance2!=b.distance2)throw std::runtime_error("SIMD mismatch");
            for(unsigned i=0;i<4;++i){
                // Independent bounded oracle: reject huge axis first, then unsigned squares.
                std::uint64_t sum=0;bool near=true;
                for(unsigned t=0;t<3;++t){auto d=p[t]-q[i][t];auto mag=static_cast<std::uint64_t>(d<0?-d:d);if(mag>=static_cast<std::uint64_t>(r)){near=false;break;}sum+=mag*mag;}
                bool hit=near&&sum<static_cast<std::uint64_t>(r*r);
                if(hit!=bool(b.mask&(1u<<i))||(hit&&sum!=static_cast<std::uint64_t>(b.distance2[i])))throw std::runtime_error("oracle mismatch");
                ++checks;
            }
        }
    }
    if(select_contact_filter(false)!=scalar_contacts4)throw std::runtime_error("forced scalar");
    std::cout<<"lane_checks="<<checks<<" avx2="<<contact_avx2_available()<<"\n";
}
