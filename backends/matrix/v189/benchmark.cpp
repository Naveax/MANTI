#include "matrix.hpp"
#include "../v188/matrix.hpp"
#include "../v174/market.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>

using namespace manti::matrix189;
using Clock=std::chrono::steady_clock;

int main(){
    Eigen::setNbThreads(1);
    flint_set_num_threads(1);
    std::mt19937_64 rng(189201),shuffle_rng(189202);
    std::uint64_t checksum=0;
    std::cout<<"n,profile,route,rep,ns,prep_ns,stage\n"<<std::setprecision(17);
    for(std::size_t n:{16u,64u,128u,256u})
    for(unsigned profile=0;profile<9;++profile){
        Shape s{n,n,n};
        const I mag=(profile==8)?(I(1)<<20):63;
        Values b(n*n);
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==1||profile==2||profile==3||profile==4||profile==7){
            const std::size_t unique=(profile==1)?1:(profile==2||profile==7)?4:
                                     (profile==3)?n/2:n-1;
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+(j%unique)];
        }
        if(profile==5)for(std::size_t k=1;k<n;k+=2)
            for(std::size_t j=0;j<n;++j)b[k*n+j]=0;
        const auto pre_begin=Clock::now();
        PreparedRight right(s,b,profile==7);
        const auto pre_end=Clock::now();
        const auto prep_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
                           pre_end-pre_begin).count();
        Workspace workspace;
        for(unsigned rep=0;rep<9;++rep){
            Values a(n*n);
            for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
            const auto expected=manti::matrix166::full({n,n,n},a,b);
            std::array<unsigned,9> order{0,1,2,3,4,5,6,7,8};
            std::shuffle(order.begin(),order.end(),shuffle_rng);
            for(auto route:order){
                Values owned;
                const Values* answer=&owned;
                unsigned isa=0;
                Stats pst;
                const auto start=Clock::now();
                switch(route){
                case 0:owned=right.multiply(a,pst);break;
                case 1:right.multiply_into(a,workspace,pst);answer=&workspace.output;break;
                case 2:{
                    const auto bounds=manti::matrix176::validate(s,a,b);
                    owned=manti::matrix176::dense(s,a,b,bounds,true,isa);break;
                }
                case 3:{manti::matrix188::Stats st;owned=manti::matrix188::multiply(s,a,b,st);break;}
                case 4:{manti::matrix184::Stats st;owned=manti::matrix184::multiply(s,a,b,st);break;}
                case 5:{manti::matrix186::Stats st;owned=manti::matrix186::multiply(s,a,b,st);break;}
                case 6:owned=manti::matrix174::eigen_full(s,a,b);break;
                case 7:owned=manti::matrix174::flint_full(s,a,b);break;
                case 8:owned=manti::matrix174::blas_full(s,a,b);break;
                default:throw std::logic_error("invalid route");
                }
                const auto stop=Clock::now();
                if(*answer!=expected)throw std::runtime_error("benchmark exact parity");
                checksum^=std::uint64_t((*answer)[(profile+rep)%answer->size()])
                         +std::uint64_t(route+1)*193;
                const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
                              stop-start).count();
                std::cout<<n<<','<<profile<<','<<route<<','<<rep<<','<<ns<<','
                         <<prep_ns<<','<<(profile<3?0:profile<6?1:2)<<'\n';
            }
        }
    }
    std::cerr<<"benchmark checksum "<<checksum<<"\n";
    std::cout<<"ALL_PARITY_PASS\n";
}
