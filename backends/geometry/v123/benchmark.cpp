#include "triangle.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
#include <numeric>
using namespace manti::geometry123;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1230102),order_rng(1230103);std::cout<<"n,profile,route,rep,ns\n";
    for(unsigned n:{128u,4096u,65536u})for(unsigned profile=0;profile<5;++profile){
        I origin=profile==1?INT64_MAX-4096:0;
        Triangle t{{{origin,origin},{origin+1024,origin},{origin,origin+1024}}};
        if(profile==3)t={{{INT64_MIN,INT64_MIN},{INT64_MAX,INT64_MIN},{0,INT64_MAX}}};
        if(profile==4)t={{{-(I(1)<<50),-(I(1)<<50)},{I(1)<<50,-(I(1)<<50)},{0,I(1)<<50}}};
        Queries q;Locations expected;
        for(unsigned i=0;i<n;++i){
            Point p;
            if(profile==3)p={static_cast<I>(rng()),static_cast<I>(rng())};
            else if(profile==4)p={I(rng()%(UINT64_C(1)<<51))-(I(1)<<50),I(rng()%(UINT64_C(1)<<51))-(I(1)<<50)};
            else{I span=profile==2?4096:1025;p={origin+I(rng()%span),origin+I(rng()%span)};}
            q.push_back(p);expected.push_back(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));
        }
        manti::geometry113::Prepared prepared(t);manti::geometry117::Prepared fixed(t);manti::geometry122::Prepared sign(t);Prepared adaptive(t);
        using F=std::function<Locations()>;
        std::vector<std::pair<std::string,F>> routes{
            {"v71_adaptive",[&]{Locations v;v.reserve(n);for(auto p:q)v.push_back(manti::geometry71::locate(t[0],t[1],t[2],p));return v;}},
            {"v89",[&]{Locations v;v.reserve(n);for(auto p:q)v.push_back(manti::geometry89::locate({t[0],t[1],t[2],p}));return v;}},
            {"prepared_gmp",[&]{return prepared.locate(q,manti::geometry113::Mode::gmp);}},
            {"v113_full",[&]{return manti::geometry113::Prepared(t).locate(q);}},
            {"v113_resident",[&]{return prepared.locate(q);}},
            {"v117_full",[&]{return manti::geometry117::Prepared(t).locate(q);}},
            {"v117_resident",[&]{return fixed.locate(q);}},
            {"v117_fixed",[&]{return fixed.locate(q,manti::geometry117::Mode::fixed);}},
            {"v122_full",[&]{return manti::geometry122::Prepared(t).locate(q);}},
            {"v122_native",[&]{return sign.locate(q);}},
            {"v122_portable",[&]{return sign.locate(q,manti::geometry122::Mode::portable);}},
            {"v123_full",[&]{return Prepared(t).locate(q);}},
            {"v123_resident",[&]{return adaptive.locate(q);}}};
        // Strong matched compact classical baseline: prevalidated fixed domain,
        // precomputed edge coefficients, same query AABB, no GMP conversion.
        if(profile<3)routes.push_back({"classic_prepared_int64",[&]{
            Locations v;v.reserve(n);for(auto p:q){I x=p[0]-origin,y=p[1]-origin;
                v.push_back(x<0||y<0||x+y>1024?Location::outside:!x||!y||x+y==1024?Location::boundary:Location::inside);
            }return v;
        }});
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){auto start=Clock::now();auto got=routes[i].second();
                auto ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(got!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<profile<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }
}
