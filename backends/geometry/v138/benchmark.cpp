#include "tile.hpp"
#include "../v137/tile.hpp"
#include "../v136/tile.hpp"
#include "../v135/tile.hpp"
#include "../v134/tile.hpp"
#include "../v132/tile.hpp"
#include "../v133/tile.hpp"
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <variant>
using namespace manti::geometry138;using Clock=std::chrono::steady_clock;
using Out=std::vector<Locations>;using ByteOut=std::vector<Bytes>;using Result=std::variant<Out,ByteOut>;
int main(){
    std::mt19937_64 rng(1380102),order_rng(1380103);
    std::cout<<std::setprecision(17)<<"n,profile,triangles,route,rep,ns\n";
    for(unsigned n:{128u,4096u,65536u})for(unsigned profile:{0u,1u,2u,3u,4u,5u,6u,7u,8u})for(unsigned count:{1u,2u,4u,8u,32u}){
        I origin=profile==1?INT64_MAX-16384:0;Point lo{origin,origin},hi{origin+16384,origin+16384};
        Queries q;
        for(unsigned j=0;j<n;++j){
            if(profile==4)q.push_back({origin+4096+I(rng()%256),origin+4096+I(rng()%256)});
            else if(profile==5)q.push_back({origin+16000+I(rng()%385),origin+16000+I(rng()%385)});
            else if(profile==6){
                // Alternate localized clusters each 256-point block.
                I base=(j/256)%2?16000:4096;
                q.push_back({origin+base+I(rng()%256),origin+base+I(rng()%256)});
            }else if(profile==7){
                q.push_back(rng()%2?Point{INT64_MIN,INT64_MAX}:Point{origin+4096+I(rng()%256),origin+4096+I(rng()%256)});
            }else if(profile==8){
                q.push_back((j/256)%2?Point{origin+I(rng()%16385),origin+I(rng()%16385)}:Point{origin+16000+I(rng()%385),origin+16000+I(rng()%385)});
            }else q.push_back(((profile==2&&j%8)||(profile==3&&rng()%2))?Point{INT64_MIN,INT64_MAX}:Point{origin+I(rng()%16385),origin+I(rng()%16385)});
        }
        std::vector<Triangle> ts;Out expected;ByteOut bytes;
        for(unsigned k=0;k<count;++k){I a=I(rng()%4096);Triangle t{{{origin+a,origin},{origin+16384,origin+a},{origin,origin+16384}}};
            ts.push_back(t);expected.emplace_back();bytes.emplace_back();
            for(auto p:q){auto v=manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp);expected.back().push_back(v);bytes.back().push_back(static_cast<std::uint8_t>(v));}
        }
        using F=std::function<Result()>;
        std::vector<std::pair<std::string,F>> routes{
            {"v132_enum_full",[&]()->Result{manti::geometry132::Tile tile(lo,hi,q);Out out;out.reserve(count);for(auto& t:ts)out.push_back(manti::geometry132::Prepared(tile,t).locate(tile));return out;}},
            {"v132_byte_full",[&]()->Result{manti::geometry132::Tile tile(lo,hi,q);ByteOut out;out.reserve(count);for(auto& t:ts)out.push_back(manti::geometry132::Prepared(tile,t).locate_bytes(tile));return out;}},
            {"v133_enum_direct",[&]()->Result{Out out;out.reserve(count);for(auto& t:ts)out.push_back(manti::geometry133::Prepared(lo,hi,t).locate_direct(q));return out;}},
            {"v133_byte_direct",[&]()->Result{ByteOut out;out.reserve(count);for(auto& t:ts)out.push_back(manti::geometry133::Prepared(lo,hi,t).locate_direct_bytes(q));return out;}},
            {"v134_enum_shared",[&]()->Result{return manti::geometry134::Batch(lo,hi,ts).locate(q);}},
            {"v134_byte_shared",[&]()->Result{return manti::geometry134::Batch(lo,hi,ts).locate_bytes(q);}},
            {"v135_enum_blocked",[&]()->Result{return manti::geometry135::Batch(lo,hi,ts).locate(q);}},
            {"v135_byte_blocked",[&]()->Result{return manti::geometry135::Batch(lo,hi,ts).locate_bytes(q);}},
            {"v136_enum_min",[&]()->Result{return manti::geometry136::Batch(lo,hi,ts).locate(q);}},
            {"v136_byte_min",[&]()->Result{return manti::geometry136::Batch(lo,hi,ts).locate_bytes(q);}},
            {"v137_enum_bounds",[&]()->Result{return manti::geometry137::Batch(lo,hi,ts).locate(q);}},
            {"v137_byte_bounds",[&]()->Result{return manti::geometry137::Batch(lo,hi,ts).locate_bytes(q);}},
            {"v138_enum_adaptive",[&]()->Result{return Batch(lo,hi,ts).locate(q);}},
            {"v138_byte_adaptive",[&]()->Result{return Batch(lo,hi,ts).locate_bytes(q);}},
            {"v138_enum_always",[&]()->Result{return Batch(lo,hi,ts,BoundsPolicy::always).locate(q);}},
            {"v138_byte_always",[&]()->Result{return Batch(lo,hi,ts,BoundsPolicy::always).locate_bytes(q);}},
            {"v138_enum_never",[&]()->Result{return Batch(lo,hi,ts,BoundsPolicy::never).locate(q);}},
            {"v138_byte_never",[&]()->Result{return Batch(lo,hi,ts,BoundsPolicy::never).locate_bytes(q);}}};
        std::cout<<"PROFILE,"<<n<<','<<profile<<','<<count<<','<<routes.size()<<'\n';
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){auto start=Clock::now();auto got=routes[i].second();
                double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(auto* v=std::get_if<Out>(&got)){if(*v!=expected)throw std::runtime_error("enum parity");}
                else if(std::get<ByteOut>(got)!=bytes)throw std::runtime_error("byte parity");
                if(rep)std::cout<<n<<','<<profile<<','<<count<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }std::cout<<"ALL_PARITY_PASS\n";
}
