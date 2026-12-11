#include "matrix.hpp"
#include "../v188/matrix.hpp"
#include "../v174/market.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti;
using namespace manti::matrix193;
using Clock=std::chrono::steady_clock;
static std::int64_t ns(Clock::time_point a,Clock::time_point b){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
}
int main(){
    Eigen::setNbThreads(1);
    flint_set_num_threads(1);
    std::mt19937_64 rng(193501),order_rng(193502);
    std::uint64_t checksum=0;
    std::cout<<"n,profile,route,rep,ns,prep193_ns,prep192_ns,prep191_ns,"
                "prep190_ns,first193_ns,right_bytes,workspace_bytes,cache,stage\n";
    for(std::size_t n:{16u,64u,128u,256u})
    for(unsigned profile=0;profile<12;++profile){
        Shape s{n,n,n};
        const I mag=profile==1?32767:
                    (profile==2||profile==11)?(I(1)<<20):63;
        Values b(n*n);
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==3)std::fill(b.begin(),b.end(),0);
        if(profile==4){
            std::fill(b.begin(),b.end(),0);
            b[0]=mag;
        }
        if(profile==5||profile==6){
            const auto active=profile==5?n/4:n/2;
            for(std::size_t k=active;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
        }
        if(profile==7||profile==8||profile==11){
            const auto unique=profile==7?4u:
                              profile==8?8u:4u;
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+(j%unique)];
        }
        if(profile==9){
            for(std::size_t k=n/2;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
            for(std::size_t j=4;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+(j%4)];
        }
        if(profile==10)
            for(std::size_t k=7;k<n;k+=8)
                std::fill_n(b.begin()+k*n,n,0);

        Values first_a(n*n);
        for(auto& x:first_a)x=I(rng()%(2*mag+1))-mag;
        const auto first_expected=matrix166::full({n,n,n},first_a,b);

        const auto p0=Clock::now();
        PreparedRight prepared(s,b);
        const auto p1=Clock::now();
        Workspace prepared_ws;
        Stats st193;
        const auto f0=Clock::now();
        prepared.multiply_into(first_a,prepared_ws,st193);
        const auto f1=Clock::now();
        if(prepared_ws.output!=first_expected)
            throw std::runtime_error("V193 cold first-call parity");

        matrix192::PreparedRight previous192(s,b);
        const auto p2=Clock::now();
        matrix191::PreparedRight previous191(s,b);
        const auto p3=Clock::now();
        matrix190::PreparedRight previous190(s,b);
        const auto p4=Clock::now();
        matrix189::PreparedRight previous189(s,b);
        matrix192::Workspace ws192;
        matrix191::Workspace ws191;
        matrix190::Workspace ws190;
        const auto prep193=ns(p0,p1),prep192=ns(f1,p2),
                   prep191=ns(p2,p3),prep190=ns(p3,p4),
                   first193=ns(f0,f1);
        const auto right_bytes=prepared.retained_right_bytes();

        // Warm all same-run routes before randomized timed measurements.
        {
            matrix192::Stats x192;
            matrix191::Stats x191;
            matrix190::Stats x190;
            matrix189::Stats x189;
            prepared.multiply_into(first_a,prepared_ws,st193);
            (void)prepared.multiply(first_a,st193);
            prepared.multiply_into(first_a,prepared_ws,st193,false);
            previous192.multiply_into(first_a,ws192,x192);
            previous191.multiply_into(first_a,ws191,x191);
            previous190.multiply_auto_into(first_a,ws190,x190);
            (void)previous189.multiply(first_a,x189);
            unsigned isa=0;
            const auto bounds=matrix176::validate(s,first_a,b);
            (void)matrix176::dense(s,first_a,b,bounds,true,isa);
            matrix178::Stats x178;
            matrix184::Stats x184;
            matrix186::Stats x186;
            matrix188::Stats x188;
            (void)matrix178::multiply(s,first_a,b,x178);
            (void)matrix184::multiply(s,first_a,b,x184);
            (void)matrix186::multiply(s,first_a,b,x186);
            (void)matrix188::multiply(s,first_a,b,x188);
            (void)matrix174::eigen_full(s,first_a,b);
            (void)matrix174::flint_full(s,first_a,b);
            (void)matrix174::blas_full(s,first_a,b);
        }
        const auto ws_bytes=prepared_ws.output.capacity()*sizeof(I);
        for(unsigned rep=0;rep<9;++rep){
            Values a(n*n);
            for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
            const auto expected=matrix166::full({n,n,n},a,b);
            std::array<unsigned,15> order{0,1,2,3,4,5,6,7,8,9,
                                           10,11,12,13,14};
            std::shuffle(order.begin(),order.end(),order_rng);
            for(unsigned route:order){
                Values owned;
                const Values* answer=&owned;
                unsigned isa=0,cache=2;
                Stats cur;
                matrix192::Stats x192;
                matrix191::Stats x191;
                matrix190::Stats x190;
                matrix189::Stats x189;
                const auto begin=Clock::now();
                switch(route){
                case 0:
                    prepared.multiply_into(a,prepared_ws,cur);
                    answer=&prepared_ws.output;
                    cache=cur.cache_used?1:0;
                    break;
                case 1:
                    owned=prepared.multiply(a,cur);
                    cache=cur.cache_used?1:0;
                    break;
                case 2:
                    prepared.multiply_into(a,prepared_ws,cur,false);
                    answer=&prepared_ws.output;
                    cache=0;
                    break;
                case 3:
                    previous192.multiply_into(a,ws192,x192);
                    answer=&previous192.output(ws192);
                    break;
                case 4:
                    previous191.multiply_into(a,ws191,x191);
                    answer=&ws191.output;
                    break;
                case 5:
                    previous190.multiply_auto_into(a,ws190,x190);
                    answer=&ws190.output;
                    break;
                case 6:
                    owned=previous189.multiply(a,x189);
                    break;
                case 7:{
                    const auto bounds=matrix176::validate(s,a,b);
                    owned=matrix176::dense(s,a,b,bounds,true,isa);
                    break;
                }
                case 8:{matrix178::Stats x;
                    owned=matrix178::multiply(s,a,b,x);break;}
                case 9:{matrix184::Stats x;
                    owned=matrix184::multiply(s,a,b,x);break;}
                case 10:{matrix186::Stats x;
                    owned=matrix186::multiply(s,a,b,x);break;}
                case 11:{matrix188::Stats x;
                    owned=matrix188::multiply(s,a,b,x);break;}
                case 12:owned=matrix174::eigen_full(s,a,b);break;
                case 13:owned=matrix174::flint_full(s,a,b);break;
                case 14:owned=matrix174::blas_full(s,a,b);break;
                default:throw std::logic_error("invalid V193 route");
                }
                const auto end=Clock::now();
                if(*answer!=expected)
                    throw std::runtime_error("V193 exact benchmark parity");
                checksum^=std::uint64_t(
                    (*answer)[(profile+rep)%answer->size()])+
                    std::uint64_t(route+1)*193;
                std::cout<<n<<','<<profile<<','<<route<<','<<rep<<','
                         <<ns(begin,end)<<','<<prep193<<','
                         <<prep192<<','<<prep191<<','<<prep190<<','
                         <<first193<<','<<right_bytes<<','
                         <<ws_bytes<<','<<cache<<','
                         <<(profile<4?0:profile<8?1:2)<<'\n';
            }
        }
    }
    std::cerr<<"checksum "<<checksum<<"\n";
    std::cout<<"ALL_PARITY_PASS\n";
}
