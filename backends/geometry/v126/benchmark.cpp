#include "tile.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
#include <numeric>
#include <iomanip>
using namespace manti::geometry126;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1260102),order_rng(1260103);
    std::cout<<std::setprecision(17)<<"n,profile,triangles,route,rep,ns\n";
    for(unsigned n:{128u,4096u,65536u})for(unsigned profile:{0u,1u,2u})for(unsigned count:{1u,8u}){
        I origin=profile==1?INT64_MAX-16384:0;
        Point lo{origin,origin},hi{origin+16384,origin+16384};
        Queries q;for(unsigned i=0;i<n;++i)q.push_back(profile==2&&i%8?Point{INT64_MIN,INT64_MAX}:Point{origin+I(rng()%16385),origin+I(rng()%16385)});
        std::vector<Triangle> ts;
        for(unsigned k=0;k<count;++k){I a=I(rng()%4096);ts.push_back({{{origin+a,origin},{origin+16384,origin+a},{origin,origin+16384}}});}
        std::vector<Locations> expected;
        for(auto& t:ts){Locations v;for(auto p:q)v.push_back(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));expected.push_back(std::move(v));}
        Tile tile(lo,hi,q);std::vector<Prepared> packed;std::vector<manti::geometry124::Prepared> prior;
        for(auto& t:ts){packed.emplace_back(tile,t);prior.emplace_back(t);}
        using Out=std::vector<Locations>;using F=std::function<Out()>;
        std::vector<std::pair<std::string,F>> routes{
            {"v124_full",[&]{Out v;for(auto& t:ts)v.push_back(manti::geometry124::Prepared(t).locate(q));return v;}},
            {"v124_resident",[&]{Out v;for(auto& t:prior)v.push_back(t.locate(q));return v;}},
            {"v126_full",[&]{Tile p(lo,hi,q);Out v;for(auto& t:ts)v.push_back(Prepared(p,t).locate(p));return v;}},
            {"v126_packed_scalar",[&]{Out v;for(auto& t:packed)v.push_back(t.locate(tile,Mode::scalar));return v;}},
            {"v126_packed_adaptive",[&]{Out v;for(auto& t:packed)v.push_back(t.locate(tile));return v;}}};
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){auto start=Clock::now();auto got=routes[i].second();
                double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(got!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<profile<<','<<count<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }std::cout<<"ALL_PARITY_PASS\n";
}
