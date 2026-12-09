#include "tile.hpp"
#include "../v129/tile.hpp"
#include <variant>
#include "../v127/tile.hpp"
#include "../v126/tile.hpp"
#include "../v123/triangle.hpp"
#include "../v125/triangle.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
#include <numeric>
#include <iomanip>
using namespace manti::geometry131;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1310102),order_rng(1310103);
    std::cout<<std::setprecision(17)<<"n,profile,triangles,route,rep,ns\n";
    for(unsigned n:{128u,4096u,65536u})for(unsigned profile:{0u,1u,2u,3u})for(unsigned count:{1u,8u}){
        I origin=profile==1?INT64_MAX-16384:0;
        Point lo{origin,origin},hi{origin+16384,origin+16384};
        Queries q;for(unsigned i=0;i<n;++i)q.push_back(((profile==2&&i%8)||(profile==3&&rng()%2))?Point{INT64_MIN,INT64_MAX}:Point{origin+I(rng()%16385),origin+I(rng()%16385)});
        std::vector<Triangle> ts;
        for(unsigned k=0;k<count;++k){I a=I(rng()%4096);ts.push_back({{{origin+a,origin},{origin+16384,origin+a},{origin,origin+16384}}});}
        std::vector<Locations> expected;
        for(auto& t:ts){Locations v;for(auto p:q)v.push_back(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));expected.push_back(std::move(v));}
        Tile tile(lo,hi,q);std::vector<Prepared> packed;std::vector<manti::geometry124::Prepared> prior;
        manti::geometry126::Tile oldtile(lo,hi,q);std::vector<manti::geometry126::Prepared> oldpacked;
        manti::geometry127::Tile tile127(lo,hi,q);std::vector<manti::geometry127::Prepared> p127;
        manti::geometry129::Tile t129(lo,hi,q);std::vector<manti::geometry129::Prepared> p129;
        std::vector<manti::geometry123::Prepared> base123;std::vector<manti::geometry125::Prepared> base125;
        for(auto& t:ts){packed.emplace_back(tile,t);p129.emplace_back(t129,t);p127.emplace_back(tile127,t);oldpacked.emplace_back(oldtile,t);prior.emplace_back(t);base123.emplace_back(t);base125.emplace_back(t);}
        using Out=std::vector<Locations>;using Result=std::variant<Out,Tile>;using F=std::function<Result()>;
        std::vector<std::pair<std::string,F>> routes{
            {"v124_full",[&]{Out v;for(auto& t:ts)v.push_back(manti::geometry124::Prepared(t).locate(q));return v;}},
            {"v124_resident",[&]{Out v;for(auto& t:prior)v.push_back(t.locate(q));return v;}},
            {"v123_full",[&]{Out v;for(auto& t:ts)v.push_back(manti::geometry123::Prepared(t).locate(q));return v;}},
            {"v123_resident",[&]{Out v;for(auto& t:base123)v.push_back(t.locate(q));return v;}},
            {"v125_full",[&]{Out v;for(auto& t:ts)v.push_back(manti::geometry125::Prepared(t).locate(q));return v;}},
            {"v125_resident",[&]{Out v;for(auto& t:base125)v.push_back(t.locate(q));return v;}},
            {"v126_full",[&]{manti::geometry126::Tile p(lo,hi,q);Out v;for(auto& t:ts)v.push_back(manti::geometry126::Prepared(p,t).locate(p));return v;}},
            {"v126_resident",[&]{Out v;for(auto& t:oldpacked)v.push_back(t.locate(oldtile));return v;}},
            {"v127_full",[&]{manti::geometry127::Tile p(lo,hi,q);Out v;for(auto& t:ts)v.push_back(manti::geometry127::Prepared(p,t).locate(p));return v;}},
            {"v127_resident",[&]{Out v;for(auto& t:p127)v.push_back(t.locate(tile127));return v;}},
            {"v129_full",[&]{manti::geometry129::Tile p(lo,hi,q);Out v;for(auto& t:ts)v.push_back(manti::geometry129::Prepared(p,t).locate(p));return v;}},
            {"v129_resident",[&]{Out v;for(auto& t:p129)v.push_back(t.locate(t129));return v;}},
            {"v131_full",[&]{Tile p(lo,hi,q);Out v;for(auto& t:ts)v.push_back(Prepared(p,t).locate(p));return v;}},
            {"v131_scalar_pack_full",[&]{Tile p(lo,hi,q,PackMode::scalar);Out v;for(auto& t:ts)v.push_back(Prepared(p,t).locate(p));return v;}},
            {"v131_packed_scalar",[&]{Out v;for(auto& t:packed)v.push_back(t.locate(tile,Mode::scalar));return v;}},
            {"v131_resident",[&]{Out v;for(auto& t:packed)v.push_back(t.locate(tile));return v;}},
            {"v131_pack_scalar",[&]{return Tile(lo,hi,q,PackMode::scalar);}},
            {"v131_pack_adaptive",[&]{return Tile(lo,hi,q);}}};
        std::cout<<"PROFILE,"<<n<<','<<profile<<','<<count<<','<<routes.size()<<'\n';
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){auto start=Clock::now();auto got=routes[i].second();
                double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(auto* out=std::get_if<Out>(&got)){if(*out!=expected)throw std::runtime_error("benchmark parity");}
                else if(!std::get<Tile>(got).same_encoding(tile))throw std::runtime_error("pack parity");
                if(rep)std::cout<<n<<','<<profile<<','<<count<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }std::cout<<"ALL_PARITY_PASS\n";
}
