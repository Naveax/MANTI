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
using namespace manti::matrix191;
using Clock=std::chrono::steady_clock;
static std::int64_t ns_between(Clock::time_point a,Clock::time_point b){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
}
int main(){
    Eigen::setNbThreads(1);
    flint_set_num_threads(1);
    std::mt19937_64 rng(191501),order_rng(191502);
    std::uint64_t checksum=0;
    std::cout<<"n,profile,route,rep,ns,prep191_ns,prep190_ns,used_cache,stage\n"
             <<std::setprecision(17);
    for(std::size_t n:{16u,64u,128u,256u})
    for(unsigned profile=0;profile<12;++profile){
        Shape s{n,n,n};
        const I mag=profile==1?32767:profile==2||profile==11?(I(1)<<20):63;
        Values b(n*n);
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==3)std::fill(b.begin(),b.end(),0);
        if(profile==4){
            std::fill(b.begin(),b.end(),0);
            b[0]=mag;
        }
        if(profile==5||profile==6||profile==7){
            const auto active=profile==5?2u:profile==6?n/4:n/2;
            for(std::size_t k=active;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
        }
        if(profile==8||profile==9){
            const auto unique=profile==8?4u:8u;
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+(j%unique)];
        }
        if(profile==10){
            for(std::size_t k=n/2;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
            for(std::size_t j=4;j<n;++j)
                for(std::size_t k=0;k<n;++k)b[k*n+j]=b[k*n+(j%4)];
        }
        const auto p0=Clock::now();
        PreparedRight prepared(s,b);
        const auto p1=Clock::now();
        matrix190::PreparedRight old(s,b);
        const auto p2=Clock::now();
        const auto prep191=ns_between(p0,p1),prep190=ns_between(p1,p2);
        Workspace prepared_ws;
        matrix190::Workspace prior_ws;
        // All routes are warmed once. Timings intentionally exclude
        // first-use cost; both preparation costs are reported separately.
        Values warming(n*n);
        for(auto& x:warming)x=I(rng()%(2*mag+1))-mag;
        {
            Stats st;
            matrix190::Stats prior;
            prepared.multiply_into(warming,prepared_ws,st);
            (void)prepared.multiply(warming,st);
            prepared.multiply_into(warming,prepared_ws,st,false);
            old.multiply_auto_into(warming,prior_ws,prior);
            (void)old.multiply(warming,prior);
            matrix189::PreparedRight older(s,b);
            matrix189::Stats st189;
            (void)older.multiply(warming,st189);
            unsigned isa=0;
            auto bounds=matrix176::validate(s,warming,b);
            (void)matrix176::dense(s,warming,b,bounds,true,isa);
            matrix178::Stats r178;
            matrix184::Stats r184;
            matrix186::Stats r186;
            matrix188::Stats r188;
            (void)matrix178::multiply(s,warming,b,r178);
            (void)matrix184::multiply(s,warming,b,r184);
            (void)matrix186::multiply(s,warming,b,r186);
            (void)matrix188::multiply(s,warming,b,r188);
            (void)matrix174::eigen_full(s,warming,b);
            (void)matrix174::flint_full(s,warming,b);
            (void)matrix174::blas_full(s,warming,b);
        }
        matrix189::PreparedRight older(s,b);
        for(unsigned rep=0;rep<9;++rep){
            Values a(n*n);
            for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
            const auto expected=matrix166::full({n,n,n},a,b);
            std::array<unsigned,14> order{0,1,2,3,4,5,6,7,8,9,10,11,12,13};
            std::shuffle(order.begin(),order.end(),order_rng);
            for(unsigned route:order){
                Values owned;
                const Values* answer=&owned;
                unsigned isa=0,used_cache=2;
                Stats st;
                matrix190::Stats s190;
                matrix189::Stats s189;
                const auto begin=Clock::now();
                switch(route){
                case 0:
                    prepared.multiply_into(a,prepared_ws,st);
                    answer=&prepared_ws.output;
                    used_cache=st.cache_used?1:0;
                    break;
                case 1:
                    owned=prepared.multiply(a,st);
                    used_cache=st.cache_used?1:0;
                    break;
                case 2:
                    prepared.multiply_into(a,prepared_ws,st,false);
                    answer=&prepared_ws.output;
                    used_cache=0;
                    break;
                case 3:
                    old.multiply_auto_into(a,prior_ws,s190);
                    answer=&prior_ws.output;
                    break;
                case 4:owned=old.multiply(a,s190);break;
                case 5:owned=older.multiply(a,s189);break;
                case 6:{
                    const auto bounds=matrix176::validate(s,a,b);
                    owned=matrix176::dense(s,a,b,bounds,true,isa);break;
                }
                case 7:{matrix178::Stats s178;owned=matrix178::multiply(s,a,b,s178);break;}
                case 8:{matrix184::Stats s184;owned=matrix184::multiply(s,a,b,s184);break;}
                case 9:{matrix186::Stats s186;owned=matrix186::multiply(s,a,b,s186);break;}
                case 10:{matrix188::Stats s188;owned=matrix188::multiply(s,a,b,s188);break;}
                case 11:owned=matrix174::eigen_full(s,a,b);break;
                case 12:owned=matrix174::flint_full(s,a,b);break;
                case 13:owned=matrix174::blas_full(s,a,b);break;
                default:throw std::logic_error("invalid V191 benchmark route");
                }
                const auto finish=Clock::now();
                if(*answer!=expected)
                    throw std::runtime_error("V191 independent exact benchmark parity");
                checksum^=std::uint64_t((*answer)[(profile+rep)%answer->size()])
                         +std::uint64_t(route+1)*193;
                std::cout<<n<<','<<profile<<','<<route<<','<<rep<<','
                         <<ns_between(begin,finish)<<','<<prep191<<','
                         <<prep190<<','<<used_cache<<','
                         <<(profile<4?0:profile<8?1:2)<<'\n';
            }
        }
    }
    std::cerr<<"checksum "<<checksum<<"\n";
    std::cout<<"ALL_PARITY_PASS\n";
}
