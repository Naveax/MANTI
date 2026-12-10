#include "matrix.hpp"
#include "../v161/matrix.hpp"
#include "../v162/matrix.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <numeric>
#include <array>
using namespace manti::matrix161;
using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 input(1610201),order_rng(1610202),new_input(1620201),new_order(1620202),mixed_input(1630201),mixed_order(1630202);
    std::cout<<"n,profile,route,rep,ns,products,structured,sum_terms,residual_a,residual_b,hybrid\n";
    for(std::size_t n:{16u,64u,128u,256u})for(unsigned p=0;p<15;++p){
        Shape s{n,n,n};Values a(n*n),b(n*n);auto& rng=p<7?input:p<12?new_input:mixed_input;
        for(auto& x:a)x=I(rng()%127)-63;for(auto& x:b)x=I(rng()%127)-63;
        Session full_state,affected,delta,adaptive;manti::matrix162::Session matched,shift;manti::matrix163::Session prior,hybrid;
        auto expected=full(s,a,b);
        for(auto* q:{&full_state,&affected,&delta,&adaptive})if(q->update(s,a,b).values!=expected)throw std::runtime_error("init");
        const manti::matrix162::Shape sh{n,n,n};
        if(matched.update(sh,a,b).values!=expected||shift.update(sh,a,b,manti::matrix162::Mode::structured).values!=expected)throw std::runtime_error("init162");
        const manti::matrix163::Shape sh3{n,n,n};
        if(prior.update(sh3,a,b,manti::matrix163::Mode::structured).values!=expected||hybrid.update(sh3,a,b,manti::matrix163::Mode::hybrid).values!=expected)throw std::runtime_error("init163");
        std::cout<<"PROFILE,"<<n<<','<<p<<"\n";
        for(unsigned rep=0;rep<10;++rep){
            auto i=rng()%n,k=rng()%n,j=rng()%n;
            if(p==1||p==3)a[i*n+k]+=1;
            if(p==2||p==3)b[k*n+j]-=1;
            if(p==4){for(std::size_t x=0;x<n;++x){a[i*n+x]+=1;b[x*n+j]-=1;}}
            if(p==5){for(auto& x:a)x+=1;for(auto& x:b)x-=1;}
            if(p==6){for(unsigned x=0;x<16;++x){a[rng()%a.size()]+=1;b[rng()%b.size()]-=1;}}
            if(p==7||p==9||p==11)for(std::size_t i0=0;i0<n;++i0){
                const I d=I(i0%5)-2;
                for(std::size_t k0=0;k0<n;++k0)a[i0*n+k0]+=d;
            }
            if(p==8||p==9||p==11)for(std::size_t j0=0;j0<n;++j0){
                const I d=I(j0%7)-3;
                for(std::size_t k0=0;k0<n;++k0)b[k0*n+j0]+=d;
            }
            if(p==10){for(auto& x:a)x=I(rng()%127)-63;for(auto& x:b)x=I(rng()%127)-63;}
            if(p==11)a[i*n+k]+=1;
            if(p>=12){
                for(std::size_t i0=0;i0<n;++i0)for(std::size_t k0=0;k0<n;++k0)a[i0*n+k0]+=I(i0%5)-2;
                for(std::size_t j0=0;j0<n;++j0)for(std::size_t k0=0;k0<n;++k0)b[k0*n+j0]+=I(j0%7)-3;
                if(p==12){a[i*n]+=3;b[(n/2)*n+j]+=5;}
                if(p==13)for(unsigned z=0;z<16;++z){a[rng()%a.size()]+=1;b[rng()%b.size()]-=1;}
                if(p==14)for(auto& x:b)x=I(rng()%127)-63;
            }
            expected=full(s,a,b);
            std::array<unsigned,11> order{0,1,2,3,4,5,6,7,8,9,10};std::shuffle(order.begin(),order.end(),p<7?order_rng:p<12?new_order:mixed_order);
            for(auto route:order){
                auto begin=Clock::now();Result out;bool selected=false,hybrid_selected=false;std::uint64_t sums=0,ra=0,rb=0;
                if(route==0){out.values=full(s,a,b);out.stats.products=n*n*n;}
                else if(route==1){out.values=transposed(s,a,b);out.stats.products=n*n*n;}
                else if(route==2)out=full_state.update(s,a,b,Mode::rebuild);
                else if(route==3)out=affected.update(s,a,b,Mode::affected);
                else if(route==4)out=delta.update(s,a,b,Mode::delta);
                else if(route==5)out=adaptive.update(s,a,b,Mode::adaptive);
                else if(route==6){out.values=manti::matrix162::blocked(sh,a,b);out.stats.products=n*n*n;}
                else if(route<9){
                    auto z=route==7?matched.update(sh,a,b,manti::matrix162::Mode::adaptive):shift.update(sh,a,b,manti::matrix162::Mode::structured);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                }else{
                    auto z=route==9?prior.update(sh3,a,b,manti::matrix163::Mode::structured):hybrid.update(sh3,a,b,manti::matrix163::Mode::hybrid);
                    out.values=std::move(z.values);out.stats.products=z.stats.products;selected=z.stats.structured;sums=z.stats.sum_terms;
                    hybrid_selected=z.stats.hybrid;ra=z.stats.residual_a;rb=z.stats.residual_b;
                }
                auto ns=std::chrono::duration<double,std::nano>(Clock::now()-begin).count();
                if(out.values!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<p<<','<<route<<','<<rep-1<<','<<ns<<','<<out.stats.products<<','<<selected<<','<<sums<<','<<ra<<','<<rb<<','<<hybrid_selected<<'\n';
            }
        }
    }
    std::cout<<"ALL_PARITY_PASS\n";
}
