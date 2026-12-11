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
using namespace manti;
using namespace manti::matrix192;
using Clock=std::chrono::steady_clock;
static std::int64_t nanos(Clock::time_point a,Clock::time_point b){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
}
int main(){
    Eigen::setNbThreads(1);
    flint_set_num_threads(1);
    std::mt19937_64 rng(192501),order_rng(192502);
    std::uint64_t checksum=0;
    std::cout<<"n,profile,route,rep,ns,prep192_ns,prep190_ns,prep191_ns,"
                "first192_ns,selected,bytes_right,bytes_workspace,stage\n"
             <<std::setprecision(17);
    for(std::size_t n:{16u,64u,128u,256u})
    for(unsigned p=0;p<12;++p){
        Shape s{n,n,n};
        const I mag=(p==1)?32767:(p==2||p==11)?(I(1)<<20):63;
        Values b(n*n);
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(p==3)std::fill(b.begin(),b.end(),0);
        if(p==4){
            std::fill(b.begin(),b.end(),0);
            b[0]=mag;
        }
        if(p==5||p==6){
            const std::size_t active=p==5?n/4:n/2;
            for(std::size_t k=active;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
        }
        if(p==7||p==8||p==11){
            const auto unique=(p==7)?4u:(p==8)?8u:4u;
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+(j%unique)];
        }
        if(p==9){
            for(std::size_t k=n/2;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
            for(std::size_t j=4;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+(j%4)];
        }
        if(p==10){
            for(std::size_t k=7;k<n;k+=8)
                std::fill_n(b.begin()+k*n,n,0);
        }
        Values first_a(n*n);
        for(auto& x:first_a)x=I(rng()%(2*mag+1))-mag;
        const auto first_expected=matrix166::full({n,n,n},first_a,b);

        const auto p0=Clock::now();
        PreparedRight prepared(s,b);
        const auto p1=Clock::now();
        Workspace selected_ws;
        Stats selected_stats;
        const auto f0=Clock::now();
        prepared.multiply_into(first_a,selected_ws,selected_stats);
        const auto f1=Clock::now();
        if(prepared.output(selected_ws)!=first_expected)
            throw std::runtime_error("V192 separately timed first-call parity");

        matrix190::PreparedRight reduced(s,b);
        const auto p2=Clock::now();
        matrix191::PreparedRight cached(s,b);
        const auto p3=Clock::now();
        matrix189::PreparedRight legacy(s,b);
        matrix190::Workspace reduced_ws;
        matrix191::Workspace cached_ws;
        const auto prep192=nanos(p0,p1),prep190=nanos(f1,p2);
        const auto prep191=nanos(p2,p3),first192=nanos(f0,f1);
        const unsigned chosen=unsigned(prepared.route());
        const std::size_t bytes_right=prepared.right_payload_bytes();

        // Identical fixture, independent A stream for every repeat. All
        // competitor paths are warmed before their 9 timed repetitions.
        {
            matrix190::Stats r190;
            matrix191::Stats r191;
            matrix189::Stats r189;
            unsigned isa=0;
            reduced.multiply_auto_into(first_a,reduced_ws,r190);
            cached.multiply_into(first_a,cached_ws,r191);
            (void)legacy.multiply(first_a,r189);
            const auto bounds=matrix176::validate(s,first_a,b);
            (void)matrix176::dense(s,first_a,b,bounds,true,isa);
            matrix178::Stats a178;matrix184::Stats a184;
            matrix186::Stats a186;matrix188::Stats a188;
            (void)matrix178::multiply(s,first_a,b,a178);
            (void)matrix184::multiply(s,first_a,b,a184);
            (void)matrix186::multiply(s,first_a,b,a186);
            (void)matrix188::multiply(s,first_a,b,a188);
            (void)matrix174::eigen_full(s,first_a,b);
            (void)matrix174::flint_full(s,first_a,b);
            (void)matrix174::blas_full(s,first_a,b);
            (void)prepared.multiply(first_a,selected_stats);
        }
        const std::size_t bytes_ws=
            PreparedRight::workspace_capacity_bytes(selected_ws);
        for(unsigned rep=0;rep<9;++rep){
            Values a(n*n);
            for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
            const auto expected=matrix166::full({n,n,n},a,b);
            std::array<unsigned,13> order{
                0,1,2,3,4,5,6,7,8,9,10,11,12
            };
            std::shuffle(order.begin(),order.end(),order_rng);
            for(unsigned route:order){
                Values owned;
                const Values* answer=&owned;
                unsigned isa=0;
                matrix190::Stats s190;
                matrix191::Stats s191;
                matrix189::Stats s189;
                Stats s192;
                const auto start=Clock::now();
                switch(route){
                case 0:
                    prepared.multiply_into(a,selected_ws,s192);
                    answer=&prepared.output(selected_ws);break;
                case 1:
                    reduced.multiply_auto_into(a,reduced_ws,s190);
                    answer=&reduced_ws.output;break;
                case 2:
                    cached.multiply_into(a,cached_ws,s191);
                    answer=&cached_ws.output;break;
                case 3:owned=legacy.multiply(a,s189);break;
                case 4:{
                    auto bounds=matrix176::validate(s,a,b);
                    owned=matrix176::dense(s,a,b,bounds,true,isa);break;
                }
                case 5:{matrix178::Stats st;
                    owned=matrix178::multiply(s,a,b,st);break;}
                case 6:{matrix184::Stats st;
                    owned=matrix184::multiply(s,a,b,st);break;}
                case 7:{matrix186::Stats st;
                    owned=matrix186::multiply(s,a,b,st);break;}
                case 8:{matrix188::Stats st;
                    owned=matrix188::multiply(s,a,b,st);break;}
                case 9:owned=matrix174::eigen_full(s,a,b);break;
                case 10:owned=matrix174::flint_full(s,a,b);break;
                case 11:owned=matrix174::blas_full(s,a,b);break;
                case 12:owned=prepared.multiply(a,s192);break;
                default:throw std::logic_error("invalid V192 benchmark route");
                }
                const auto finish=Clock::now();
                if(*answer!=expected)
                    throw std::runtime_error("V192 exact benchmark parity");
                checksum^=std::uint64_t((*answer)[(p+rep)%answer->size()])
                         +std::uint64_t(route+1)*193;
                const auto used=(route==0||route==12)?chosen:2u;
                std::cout<<n<<','<<p<<','<<route<<','<<rep<<','
                         <<nanos(start,finish)<<','<<prep192<<','
                         <<prep190<<','<<prep191<<','<<first192<<','
                         <<used<<','<<bytes_right<<','<<bytes_ws<<','
                         <<(p<4?0:p<8?1:2)<<'\n';
            }
        }
    }
    std::cerr<<"checksum "<<checksum<<"\n";
    std::cout<<"ALL_PARITY_PASS\n";
}
