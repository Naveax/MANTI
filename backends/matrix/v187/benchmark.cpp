#include "matrix.hpp"
#include "../v174/market.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace manti::matrix187;
using Clock=std::chrono::steady_clock;

static Values route(unsigned id,Shape s,const Values& a,const Values& b,
                    const PreparedLeft& prepared,std::int64_t& prepare_ns,
                    std::size_t& rows,unsigned& isa){
    if(id==0){manti::matrix186::Stats st;return manti::matrix186::multiply(s,a,b,st);}
    if(id==1){manti::matrix184::Stats st;return manti::matrix184::multiply(s,a,b,st);}
    if(id==2){manti::matrix185::Stats st;return manti::matrix185::multiply(s,a,b,st);}
    if(id==3)return manti::matrix174::eigen_full(s,a,b);
    if(id==4)return manti::matrix174::flint_full(s,a,b);
    if(id==5)return manti::matrix174::blas_full(s,a,b);
    if(id==6){Stats st;auto c=prepared.multiply(b,st);rows=st.unique_rows;isa=st.isa;return c;}
    if(id==7){
        auto start=Clock::now();
        PreparedLeft cold(s,a);
        auto end=Clock::now();
        prepare_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
        Stats st;auto c=cold.multiply(b,st);rows=st.unique_rows;isa=st.isa;return c;
    }
    throw std::logic_error("route");
}

int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(18703931),order_rng(18703932);
    std::uint64_t digest=0;
    std::cout<<"n,profile,route,rep,ns,prepare_ns,rows,isa,stage\n";
    std::cout<<std::setprecision(17);
    for(std::size_t n:{16u,64u,128u,256u})for(unsigned p=0;p<12;++p){
        Shape s{n,n,n};
        const I mag=(p%2)?(I(1)<<20):63;
        Values a(n*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        if(p>=4){
            std::size_t count= p==4?1:p==5?4:p==6?n/4:p==7?n/2:
                               p==8?2:p==9?4:p==10?n/4:n/2;
            for(std::size_t i=count;i<n;++i)
                std::copy_n(a.data()+(i%count)*n,n,a.data()+i*n);
        }
        PreparedLeft prepared(s,a);
        for(unsigned rep=0;rep<9;++rep){
            Values b(n*n);
            for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
            if(p>=8){
                if(p%2==0)for(std::size_t k=1;k<n;k+=2)
                    std::fill_n(b.data()+k*n,n,0);
                else for(std::size_t j=n/4;j<n;++j)for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+j%(n/4)];
            }
            manti::matrix186::Stats baseline_stats;
            const Values expected=manti::matrix186::multiply(s,a,b,baseline_stats);
            std::array<unsigned,8> order{0,1,2,3,4,5,6,7};
            std::shuffle(order.begin(),order.end(),order_rng);
            for(auto r:order){
                std::int64_t prepare_ns=0;std::size_t rows=0;unsigned isa=0;
                auto start=Clock::now();
                Values got=route(r,s,a,b,prepared,prepare_ns,rows,isa);
                const auto stop=Clock::now();
                if(got!=expected)throw std::runtime_error("cross-route exact parity");
                digest^=std::uint64_t(got[(p+rep)%got.size()])+(r+1)*137;
                auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
                const unsigned stage=p<4?0:p<8?1:2;
                std::cout<<n<<','<<p<<','<<r<<','<<rep<<','<<elapsed<<','
                         <<prepare_ns<<','<<rows<<','<<isa<<','<<stage<<'\n';
            }
        }
    }
    std::cerr<<"benchmark checksum: "<<digest<<"\n";
    std::cout<<"ALL_PARITY_PASS\n";
}
