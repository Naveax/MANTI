#include "matrix.hpp"
#include "../v174/market.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>

using namespace manti::matrix188;
using Clock=std::chrono::steady_clock;

static Values run(unsigned route,Shape s,const Values& a,const Values& b,
                  std::size_t& probes,unsigned& selected) {
    unsigned isa=0;
    switch(route){
    case 0:{Stats st;auto c=multiply(s,a,b,st);probes=st.sampled_reads;selected=unsigned(st.route);return c;}
    case 1:{auto bounds=manti::matrix176::validate(s,a,b);return manti::matrix176::dense(s,a,b,bounds,true,isa);}
    case 2:return manti::matrix166::outer({s.m,s.k,s.n},a,b,true,isa);
    case 3:{manti::matrix176::Stats st;return manti::matrix176::multiply(s,a,b,st,true,true);}
    case 4:{manti::matrix178::Stats st;return manti::matrix178::multiply(s,a,b,st,true,true);}
    case 5:{manti::matrix184::Stats st;return manti::matrix184::multiply(s,a,b,st);}
    case 6:{manti::matrix186::Stats st;return manti::matrix186::multiply(s,a,b,st);}
    case 7:return manti::matrix174::eigen_full(s,a,b);
    case 8:return manti::matrix174::flint_full(s,a,b);
    case 9:return manti::matrix174::blas_full(s,a,b);
    case 10:{manti::matrix183::Stats st;return manti::matrix183::multiply(s,a,b,st);}
    case 11:{manti::matrix179::Stats st;return manti::matrix179::multiply(s,a,b,st);}
    case 12:{manti::matrix180::Stats st;return manti::matrix180::multiply(s,a,b,st,true,false);}
    case 13:return manti::matrix173::multiply<4>(s,a,b,true,isa);
    default:throw std::logic_error("benchmark route");
    }
}

int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(188102),order_rng(188103);
    std::uint64_t digest=0;
    std::cout<<"n,profile,route,rep,ns,selected,probes,stage\n"<<std::setprecision(17);
    for(std::size_t n:{16u,64u,128u,256u})for(unsigned p=0;p<12;++p) {
        Shape s{n,n,n};
        I mag=(p==1||p==8)?(I(1)<<20):63;
        Values a(n*n),b(n*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        const bool rows=(p==2||p==4||p==5||p==9||p==10);
        const bool cols=(p==3||p==4||p==6||p==9);
        if(rows){
            const std::size_t count=(p==2||p==4)?1:p==5||p==9?4:n/2;
            for(std::size_t i=count;i<n;++i)
                std::copy_n(a.data()+(i%count)*n,n,a.data()+i*n);
        }
        if(cols){
            const std::size_t count=(p==3||p==4)?1:4;
            for(std::size_t j=count;j<n;++j)
                for(std::size_t k=0;k<n;++k)b[k*n+j]=b[k*n+j%count];
        }
        if(p==7)for(std::size_t k=1;k<n;k+=2)
            for(std::size_t i=0;i<n;++i)a[i*n+k]=0;
        if(p==11){
            // False positive on bounded samples: whole rows still differ.
            const std::array<std::size_t,4> q{0,n/3,n/2,n-1};
            for(std::size_t i=1;i<n;++i)
                for(auto k:q)a[i*n+k]=a[k];
        }
        for(unsigned rep=0;rep<9;++rep){
            // Keep A fixed; vary B independently to defeat timing memoization.
            Values br=b;
            for(auto& x:br)if(p<2||p==8)x=I(rng()%(2*mag+1))-mag;
            const auto expected=manti::matrix166::full({n,n,n},a,br);
            std::array<unsigned,14> order{0,1,2,3,4,5,6,7,8,9,10,11,12,13};
            std::shuffle(order.begin(),order.end(),order_rng);
            for(auto route:order){
                std::size_t probes=0;unsigned selected=0;
                const auto start=Clock::now();
                auto c=run(route,s,a,br,probes,selected);
                const auto stop=Clock::now();
                if(c!=expected)throw std::runtime_error("same-run exact parity");
                digest^=std::uint64_t(c[(p+rep)%c.size()])+
                        std::uint64_t(route+1)*193;
                const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
                std::cout<<n<<','<<p<<','<<route<<','<<rep<<','<<ns<<','
                         <<selected<<','<<probes<<','<<(p<4?0:p<8?1:2)<<'\n';
            }
        }
    }
    std::cerr<<"benchmark checksum "<<digest<<"\n";
    std::cout<<"ALL_PARITY_PASS\n";
}
