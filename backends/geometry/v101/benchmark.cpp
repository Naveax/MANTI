#include "geometry.hpp"
#include "../v98/geometry.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
#include <numeric>
using namespace manti::geometry101;using Clock=std::chrono::steady_clock;
template<class T> int classical(const Case3& a){
    T x=T(a[1][0])-a[0][0],y=T(a[1][1])-a[0][1],z=T(a[1][2])-a[0][2];
    T u=T(a[2][0])-a[0][0],v=T(a[2][1])-a[0][1],w=T(a[2][2])-a[0][2];
    T p=T(a[3][0])-a[0][0],q=T(a[3][1])-a[0][1],r=T(a[3][2])-a[0][2];
    T d=x*(v*r-w*q)-y*(u*r-w*p)+z*(u*q-v*p);return (d>0)-(d<0);
}
int main(){
    std::mt19937_64 data(1010102),order_rng(1010103);std::cout<<"n,profile,route,rep,ns\n";
    for(unsigned n:{128u,16384u,65536u})for(unsigned profile=0;profile<5;++profile){
        Rows rows(n);Signs expected;expected.reserve(n);
        for(unsigned i=0;i<n;++i){
            auto& a=rows[i];for(auto& p:a)for(auto& v:p){
                if(profile==0)v=I(data()%2001)-1000;
                else if(profile==1)v=I(data()%1048576)-524288;
                else if(profile==2)v=i%8?I(data()%2001)-1000:static_cast<I>(data());
                else v=static_cast<I>(data());
            }
            if(profile==4)a[3]=a[2];
            expected.push_back(classical<boost::multiprecision::int256_t>(a));
        }
        using F=std::function<Signs()>;std::vector<std::pair<std::string,F>> routes;
        routes.push_back({"classic_boost256",[&]{Signs out;out.reserve(n);for(auto& a:rows)out.push_back(classical<boost::multiprecision::int256_t>(a));return out;}});
        if(profile<2)routes.push_back({"classic_int64_bounded",[&]{Signs out;out.reserve(n);for(auto& a:rows)out.push_back(classical<I>(a));return out;}});
        for(auto m:{manti::geometry89::Mode::per_case,manti::geometry89::Mode::batch_probe})
            routes.push_back({"v89_"+std::to_string(int(m)),[&,m]{return manti::geometry89::batch3(rows,m);}});
        for(auto m:{manti::geometry98::Mode::scalar,manti::geometry98::Mode::avx2,manti::geometry98::Mode::avx512f,manti::geometry98::Mode::avx512dq})if(manti::geometry98::available(m))
            routes.push_back({"v98_"+std::to_string(int(m)),[&,m]{return manti::geometry98::batch3(rows,m);}});
        for(auto m:{Mode::fixed,Mode::filtered,Mode::adaptive})
            routes.push_back({"v101_"+std::to_string(int(m)),[&,m]{return batch3(rows,m);}});
        Stats stats;batch3(rows,Mode::adaptive,&stats);
        std::cout<<"FILTER,"<<n<<','<<profile<<','<<stats.native64<<','<<stats.certified<<','<<stats.fixed<<','<<stats.gmp<<'\n';
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),order_rng);for(auto i:order){
            auto t=Clock::now();auto out=routes[i].second();auto ns=std::chrono::duration<double,std::nano>(Clock::now()-t).count();
            if(out!=expected)throw std::runtime_error("benchmark parity");
            if(rep)std::cout<<n<<','<<profile<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
        }}
    }
}
