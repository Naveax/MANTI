#include "matrix.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <numeric>
#include <array>
using namespace manti::matrix161;
using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 input(1610201),order_rng(1610202);
    std::cout<<"n,profile,route,rep,ns,products\n";
    for(std::size_t n:{16u,64u,128u,256u})for(unsigned p=0;p<7;++p){
        Shape s{n,n,n};Values a(n*n),b(n*n);
        for(auto& x:a)x=I(input()%127)-63;for(auto& x:b)x=I(input()%127)-63;
        Session full_state,affected,delta,adaptive;
        auto expected=full(s,a,b);
        for(auto* q:{&full_state,&affected,&delta,&adaptive})if(q->update(s,a,b).values!=expected)throw std::runtime_error("init");
        std::cout<<"PROFILE,"<<n<<','<<p<<"\n";
        for(unsigned rep=0;rep<10;++rep){
            auto i=input()%n,k=input()%n,j=input()%n;
            if(p==1||p==3)a[i*n+k]+=1;
            if(p==2||p==3)b[k*n+j]-=1;
            if(p==4){for(std::size_t x=0;x<n;++x){a[i*n+x]+=1;b[x*n+j]-=1;}}
            if(p==5){for(auto& x:a)x+=1;for(auto& x:b)x-=1;}
            if(p==6){for(unsigned x=0;x<16;++x){a[input()%a.size()]+=1;b[input()%b.size()]-=1;}}
            expected=full(s,a,b);
            std::array<unsigned,6> order{0,1,2,3,4,5};std::shuffle(order.begin(),order.end(),order_rng);
            for(auto route:order){
                auto begin=Clock::now();Result out;
                if(route==0){out.values=full(s,a,b);out.stats.products=n*n*n;}
                else if(route==1){out.values=transposed(s,a,b);out.stats.products=n*n*n;}
                else if(route==2)out=full_state.update(s,a,b,Mode::rebuild);
                else if(route==3)out=affected.update(s,a,b,Mode::affected);
                else if(route==4)out=delta.update(s,a,b,Mode::delta);
                else out=adaptive.update(s,a,b,Mode::adaptive);
                auto ns=std::chrono::duration<double,std::nano>(Clock::now()-begin).count();
                if(out.values!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<p<<','<<route<<','<<rep-1<<','<<ns<<','<<out.stats.products<<'\n';
            }
        }
    }
    std::cout<<"ALL_PARITY_PASS\n";
}
