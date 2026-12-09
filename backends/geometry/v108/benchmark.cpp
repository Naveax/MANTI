#include "packed.hpp"
#include "../v98/geometry.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
#include <numeric>
using namespace manti::geometry108;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1080109),order_rng(1080110);
    std::cout<<"n,profile,route,rep,ns\n";
    for(unsigned n:{128u,16384u,65536u})for(unsigned profile=0;profile<4;++profile){
        Rows rows(n);Signs expected;expected.reserve(n);
        for(unsigned i=0;i<n;++i){
            auto& a=rows[i];I origin=i%2?INT64_MAX-65536:INT64_MIN+65536;
            for(auto& p:a)for(auto& v:p){
                if(profile==0)v=I(rng()%2001)-1000;
                if(profile==1)v=origin+I(rng()%32768);
                if(profile==2)v=i%8?I(rng()%2001)-1000:static_cast<I>(rng());
                if(profile==3)v=static_cast<I>(rng());
            }
            using W=boost::multiprecision::int256_t;
            std::array<manti::geometry71::P3<W>,4> p;
            for(unsigned j=0;j<4;++j)for(unsigned k=0;k<3;++k)p[j][k]=a[j][k];
            expected.push_back(manti::geometry71::sign(manti::geometry71::det3(p[0],p[1],p[2],p[3])));
        }
        auto t=Clock::now();Packed packed(rows);auto prep=std::chrono::duration<double,std::nano>(Clock::now()-t).count();
        std::cout<<"PREP,"<<n<<','<<profile<<','<<packed.fallback_count()<<','<<prep<<'\n';
        using F=std::function<Signs()>;std::vector<std::pair<std::string,F>> routes;
        if(profile==0)routes.push_back({"classic_int64_bounded",[&]{Signs out(n);for(unsigned i=0;i<n;++i)out[i]=manti::geometry89::small3(rows[i]);return out;}});
        routes.push_back({"v101",[&]{return manti::geometry101::batch3(rows);}});
        if(manti::geometry98::available(manti::geometry98::Mode::avx2))
            routes.push_back({"v98_avx2",[&]{return manti::geometry98::batch3(rows,manti::geometry98::Mode::avx2);}});
        routes.push_back({"v108_full",[&]{return batch3(rows);}});
        routes.push_back({"packed_scalar_resident",[&]{return packed.evaluate(Mode::scalar);}});
        routes.push_back({"packed_adaptive_resident",[&]{return packed.evaluate();}});
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<12;++rep){
            std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){auto start=Clock::now();auto result=routes[i].second();
                auto ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(result!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<profile<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }
}
