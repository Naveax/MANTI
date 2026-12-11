#include "matrix.hpp"
#include "../v188/matrix.hpp"
#include "../v174/market.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace manti::matrix190;
using namespace manti;
using Clock=std::chrono::steady_clock;
static std::int64_t elapsed(Clock::time_point start,Clock::time_point stop){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
}
int main(){
    Eigen::setNbThreads(1);
    flint_set_num_threads(1);
    std::mt19937_64 rng(190501),order_rng(190502);
    std::uint64_t checksum=0;
    std::cout<<"n,profile,route,rep,ns,prep190_ns,prep189_ns,selected,stage\n"
             <<std::setprecision(17);
    for(std::size_t n:{16u,64u,128u,256u})
    for(unsigned profile=0;profile<12;++profile){
        Shape s{n,n,n};
        const I mag=(profile==1||profile==8)?(I(1)<<20):63;
        Values b(n*n);
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==2)std::fill(b.begin(),b.end(),0);
        if(profile==3||profile==10){
            for(std::size_t k=1;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
            b[0]=mag;
        }
        if(profile==4||profile==7||profile==11){
            const std::size_t from=profile==11?7*n/8:n/2;
            for(std::size_t k=from;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
        }
        if(profile==5||profile==9)
            for(std::size_t k=n/4;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
        if(profile==6||profile==7||profile==10){
            const std::size_t unique=(profile==6)?4:8;
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+(j%unique)];
        }
        const bool collision=profile==11;
        const auto p0=Clock::now();
        PreparedRight prepared(s,b,collision);
        const auto p1=Clock::now();
        matrix189::PreparedRight previous(s,b,collision);
        const auto p2=Clock::now();
        const auto prep190=elapsed(p0,p1),prep189=elapsed(p1,p2);
        Workspace scalar_workspace,auto_workspace;
        matrix189::Workspace old_workspace;
        // Warm all executable branches before timing; cold startup and both
        // constructor costs are separately distinguishable from warm calls.
        Values warm_a(n*n);
        for(auto& x:warm_a)x=I(rng()%(2*mag+1))-mag;
        {
            Stats st;
            matrix189::Stats old;
            prepared.multiply_scalar_into(warm_a,scalar_workspace,st);
            prepared.multiply_auto_into(warm_a,auto_workspace,st);
            previous.multiply_into(warm_a,old_workspace,old);
            (void)prepared.multiply(warm_a,st);
            (void)previous.multiply(warm_a,old);
            unsigned isa=0;
            auto bounds=matrix176::validate(s,warm_a,b);
            (void)matrix176::dense(s,warm_a,b,bounds,true,isa);
            matrix178::Stats st178;
            matrix184::Stats st184;
            matrix186::Stats st186;
            matrix188::Stats st188;
            (void)matrix178::multiply(s,warm_a,b,st178);
            (void)matrix184::multiply(s,warm_a,b,st184);
            (void)matrix186::multiply(s,warm_a,b,st186);
            (void)matrix188::multiply(s,warm_a,b,st188);
            (void)matrix174::eigen_full(s,warm_a,b);
            (void)matrix174::flint_full(s,warm_a,b);
            (void)matrix174::blas_full(s,warm_a,b);
        }
        for(unsigned rep=0;rep<9;++rep){
            Values a(n*n);
            for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
            const auto reference=matrix166::full({n,n,n},a,b);
            std::array<unsigned,13> order{0,1,2,3,4,5,6,7,8,9,10,11,12};
            std::shuffle(order.begin(),order.end(),order_rng);
            for(unsigned route:order){
                Values owned;
                const Values* answer=&owned;
                unsigned selected=2,isa=0;
                Stats current;
                matrix189::Stats prev;
                const auto start=Clock::now();
                switch(route){
                case 0:owned=prepared.multiply(a,current);break;
                case 1:prepared.multiply_scalar_into(a,scalar_workspace,current);
                       answer=&scalar_workspace.output;break;
                case 2:prepared.multiply_auto_into(a,auto_workspace,current);
                       answer=&auto_workspace.output;
                       selected=current.scalar_workspace?0:1;break;
                case 3:owned=previous.multiply(a,prev);break;
                case 4:previous.multiply_into(a,old_workspace,prev);
                       answer=&old_workspace.output;break;
                case 5:{
                    auto bounds=matrix176::validate(s,a,b);
                    owned=matrix176::dense(s,a,b,bounds,true,isa);break;
                }
                case 6:{matrix178::Stats st;owned=matrix178::multiply(s,a,b,st);break;}
                case 7:{matrix184::Stats st;owned=matrix184::multiply(s,a,b,st);break;}
                case 8:{matrix186::Stats st;owned=matrix186::multiply(s,a,b,st);break;}
                case 9:{matrix188::Stats st;owned=matrix188::multiply(s,a,b,st);break;}
                case 10:owned=matrix174::eigen_full(s,a,b);break;
                case 11:owned=matrix174::flint_full(s,a,b);break;
                case 12:owned=matrix174::blas_full(s,a,b);break;
                default:throw std::logic_error("invalid benchmark route");
                }
                const auto stop=Clock::now();
                if(*answer!=reference)
                    throw std::runtime_error("V190 benchmark parity");
                checksum^=std::uint64_t((*answer)[(profile+rep)%answer->size()])
                          +std::uint64_t(route+1)*193;
                const auto ns=elapsed(start,stop);
                std::cout<<n<<','<<profile<<','<<route<<','<<rep<<','
                         <<ns<<','<<prep190<<','<<prep189<<','
                         <<selected<<','<<(profile<4?0:profile<8?1:2)<<'\n';
            }
        }
    }
    std::cerr<<"checksum "<<checksum<<"\n";
    std::cout<<"ALL_PARITY_PASS\n";
}
