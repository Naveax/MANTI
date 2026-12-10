#include "tile.hpp"
#include "../v130/tile.hpp"
#include "../v128/tile.hpp"
#include "../v129/tile.hpp"
#include "../v126/tile.hpp"
#include "../v127/tile.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <functional>
#include <numeric>
#include <iomanip>
#include <variant>
using namespace manti::geometry132;using Clock=std::chrono::steady_clock;
using Out=std::vector<Locations>;using ByteOut=std::vector<Bytes>;
using Result=std::variant<Out,ByteOut,Tile>;
// Conversion control consumes only exact internal engine outputs, so no
// external-byte validation cost is charged to earlier engines.
Bytes encode(const Locations& src){Bytes out(src.size());for(std::size_t i=0;i<src.size();++i)out[i]=static_cast<std::uint8_t>(src[i]);return out;}
int main(){
    std::mt19937_64 rng(1320102),order_rng(1320103);
    std::cout<<std::setprecision(17)<<"n,profile,triangles,route,rep,ns\n";
    for(unsigned n:{128u,4096u,65536u})for(unsigned profile:{0u,1u,2u,3u})for(unsigned count:{1u,8u}){
        I origin=profile==1?INT64_MAX-16384:0;
        Point lo{origin,origin},hi{origin+16384,origin+16384};
        Queries q;for(unsigned i=0;i<n;++i)q.push_back(((profile==2&&i%8)||(profile==3&&rng()%2))?Point{INT64_MIN,INT64_MAX}:Point{origin+I(rng()%16385),origin+I(rng()%16385)});
        std::vector<Triangle> ts;
        for(unsigned k=0;k<count;++k){I a=I(rng()%4096);ts.push_back({{{origin+a,origin},{origin+16384,origin+a},{origin,origin+16384}}});}
        Out expected;ByteOut expected_bytes;
        for(auto& t:ts){Locations v;for(auto p:q)v.push_back(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp));expected_bytes.push_back(encode(v));expected.push_back(std::move(v));}
        manti::geometry126::Tile t126(lo,hi,q);manti::geometry127::Tile t127(lo,hi,q);manti::geometry128::Tile t128(lo,hi,q);manti::geometry129::Tile t129(lo,hi,q);manti::geometry130::Tile t130(lo,hi,q);Tile tile(lo,hi,q);
        std::vector<manti::geometry126::Prepared> p126;std::vector<manti::geometry127::Prepared> p127;std::vector<manti::geometry128::Prepared> p128;std::vector<manti::geometry129::Prepared> p129;std::vector<manti::geometry130::Prepared> p130;std::vector<Prepared> packed;
        for(auto& t:ts){p126.emplace_back(t126,t);p127.emplace_back(t127,t);p128.emplace_back(t128,t);p129.emplace_back(t129,t);p130.emplace_back(t130,t);packed.emplace_back(tile,t);}
        using F=std::function<Result()>;
        std::vector<std::pair<std::string,F>> routes{
            {"v126_enum_full",[&]()->Result{manti::geometry126::Tile x(lo,hi,q);Out v;for(auto& t:ts)v.push_back(manti::geometry126::Prepared(x,t).locate(x));return v;}},
            {"v126_enum_resident",[&]()->Result{Out v;for(auto& t:p126)v.push_back(t.locate(t126));return v;}},
            {"v127_enum_full",[&]()->Result{manti::geometry127::Tile x(lo,hi,q);Out v;for(auto& t:ts)v.push_back(manti::geometry127::Prepared(x,t).locate(x));return v;}},
            {"v127_enum_resident",[&]()->Result{Out v;for(auto& t:p127)v.push_back(t.locate(t127));return v;}},
            {"v128_enum_full",[&]()->Result{manti::geometry128::Tile x(lo,hi,q);Out v;for(auto& t:ts)v.push_back(manti::geometry128::decode(manti::geometry128::Prepared(x,t).locate(x)));return v;}},
            {"v128_enum_resident",[&]()->Result{Out v;for(auto& t:p128)v.push_back(manti::geometry128::decode(t.locate(t128)));return v;}},
            {"v126_byte_full",[&]()->Result{manti::geometry126::Tile x(lo,hi,q);ByteOut v;for(auto& t:ts)v.push_back(encode(manti::geometry126::Prepared(x,t).locate(x)));return v;}},
            {"v126_byte_resident",[&]()->Result{ByteOut v;for(auto& t:p126)v.push_back(encode(t.locate(t126)));return v;}},
            {"v127_byte_full",[&]()->Result{manti::geometry127::Tile x(lo,hi,q);ByteOut v;for(auto& t:ts)v.push_back(encode(manti::geometry127::Prepared(x,t).locate(x)));return v;}},
            {"v127_byte_resident",[&]()->Result{ByteOut v;for(auto& t:p127)v.push_back(encode(t.locate(t127)));return v;}},
            {"v128_byte_full",[&]()->Result{manti::geometry128::Tile x(lo,hi,q);ByteOut v;for(auto& t:ts)v.push_back(manti::geometry128::Prepared(x,t).locate(x));return v;}},
            {"v128_byte_resident",[&]()->Result{ByteOut v;for(auto& t:p128)v.push_back(t.locate(t128));return v;}},
            {"v129_enum_full",[&]()->Result{manti::geometry129::Tile x(lo,hi,q);Out v;for(auto& t:ts)v.push_back(manti::geometry129::Prepared(x,t).locate(x));return v;}},
            {"v129_enum_resident",[&]()->Result{Out v;for(auto& t:p129)v.push_back(t.locate(t129));return v;}},
            {"v129_byte_full",[&]()->Result{manti::geometry129::Tile x(lo,hi,q);ByteOut v;for(auto& t:ts)v.push_back(encode(manti::geometry129::Prepared(x,t).locate(x)));return v;}},
            {"v129_byte_resident",[&]()->Result{ByteOut v;for(auto& t:p129)v.push_back(encode(t.locate(t129)));return v;}},
            {"v130_enum_full",[&]()->Result{manti::geometry130::Tile x(lo,hi,q);Out v;for(auto& t:ts)v.push_back(manti::geometry130::Prepared(x,t).locate(x));return v;}},
            {"v130_enum_resident",[&]()->Result{Out v;for(auto& t:p130)v.push_back(t.locate(t130));return v;}},
            {"v130_byte_full",[&]()->Result{manti::geometry130::Tile x(lo,hi,q);ByteOut v;for(auto& t:ts)v.push_back(manti::geometry130::Prepared(x,t).locate_bytes(x));return v;}},
            {"v130_byte_resident",[&]()->Result{ByteOut v;for(auto& t:p130)v.push_back(t.locate_bytes(t130));return v;}},
            {"v132_enum_full",[&]()->Result{Tile x(lo,hi,q);Out v;for(auto& t:ts)v.push_back(Prepared(x,t).locate(x));return v;}},
            {"v132_enum_resident",[&]()->Result{Out v;for(auto& t:packed)v.push_back(t.locate(tile));return v;}},
            {"v132_byte_full",[&]()->Result{Tile x(lo,hi,q);ByteOut v;for(auto& t:ts)v.push_back(Prepared(x,t).locate_bytes(x));return v;}},
            {"v132_byte_resident",[&]()->Result{ByteOut v;for(auto& t:packed)v.push_back(t.locate_bytes(tile));return v;}},
            {"v132_enum_scalar_pack_full",[&]()->Result{Tile x(lo,hi,q,PackMode::scalar);Out v;for(auto& t:ts)v.push_back(Prepared(x,t).locate(x));return v;}},
            {"v132_byte_scalar_pack_full",[&]()->Result{Tile x(lo,hi,q,PackMode::scalar);ByteOut v;for(auto& t:ts)v.push_back(Prepared(x,t).locate_bytes(x));return v;}},
            {"v132_pack_scalar",[&]()->Result{return Tile(lo,hi,q,PackMode::scalar);}},
            {"v132_pack_adaptive",[&]()->Result{return Tile(lo,hi,q);}}};
        std::cout<<"PROFILE,"<<n<<','<<profile<<','<<count<<','<<routes.size()<<'\n';
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){auto start=Clock::now();auto got=routes[i].second();
                double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(auto* v=std::get_if<Out>(&got)){if(*v!=expected)throw std::runtime_error("enum parity");}
                else if(auto* v=std::get_if<ByteOut>(&got)){if(*v!=expected_bytes)throw std::runtime_error("byte parity");}
                else if(!std::get<Tile>(got).same_encoding(tile))throw std::runtime_error("pack parity");
                if(rep)std::cout<<n<<','<<profile<<','<<count<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }std::cout<<"ALL_PARITY_PASS\n";
}
