#include "coverage.hpp"
#include "../v147/coverage.hpp"
#include "../v146/coverage.hpp"
#include "../v145/coverage.hpp"
#include "../v141/coverage.hpp"
#include "../v142/coverage.hpp"
#include "../v136/tile.hpp"
#include "../v137/tile.hpp"
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
using namespace manti::geometry148;using manti::geometry140::ByteRows;using manti::geometry140::scalar;using manti::geometry140::summarize_bytes;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1480102),order_rng(1480103);
    std::cout<<std::setprecision(17)<<"n,profile,triangles,route,rep,ns\n";
    for(unsigned n:{8u,128u,4096u,65536u})for(unsigned profile:{0u,1u,2u,3u,4u,5u,6u,7u,8u,9u})for(unsigned count:{1u,8u,32u}){
        I origin=profile==1?INT64_MAX-16384:0;Point lo{origin,origin},hi{origin+16384,origin+16384};
        Queries q;
        for(unsigned j=0;j<n;++j){
            if(profile==8)q.push_back({origin+16000+I(rng()%385),origin+16000+I(rng()%385)});
            else if(profile==9)q.push_back(j%8==0?Point{origin+4096,origin+4096}:Point{origin+16000+I(rng()%385),origin+16000+I(rng()%385)});
            else if(profile==4)q.push_back({origin+4096+I(rng()%256),origin+4096+I(rng()%256)});
            else if(profile==5)q.push_back({origin+16000+I(rng()%385),origin+16000+I(rng()%385)});
            else q.push_back(((profile==2&&j%8)||(profile==3&&rng()%2))?Point{INT64_MIN,INT64_MAX}:Point{origin+I(rng()%16385),origin+I(rng()%16385)});
        }
        std::vector<Triangle> ts;ByteRows bytes;
        for(unsigned k=0;k<count;++k){
            I a=I(rng()%4096);Triangle t{{{origin+a,origin},{origin+16384,origin+a},{origin,origin+16384}}};
            if((profile==6&&k!=count-1)||(profile>=7&&k!=0)||(profile<6&&k%7==6))t[2]=t[1];ts.push_back(t);bytes.emplace_back();
            for(auto p:q)bytes.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));
        }
        const auto planes=manti::geometry139::encode_rows(bytes);const auto expected=scalar(bytes,n);
        manti::geometry141::Batch prior(lo,hi,ts);
        manti::geometry142::Batch repeat(lo,hi,ts,manti::geometry142::RepeatPolicy::adaptive);
        manti::geometry145::Batch cached(lo,hi,ts,manti::geometry145::CachePolicy::prepared),off(lo,hi,ts);
        manti::geometry146::Batch direct(lo,hi,ts,manti::geometry146::CachePolicy::prepared,manti::geometry146::SinglePolicy::direct),plain(lo,hi,ts,manti::geometry146::CachePolicy::prepared,manti::geometry146::SinglePolicy::off);
        manti::geometry147::Batch early(lo,hi,ts,manti::geometry147::CachePolicy::prepared,manti::geometry147::SinglePolicy::early),matched(lo,hi,ts,manti::geometry147::CachePolicy::prepared,manti::geometry147::SinglePolicy::direct);
        Batch accumulated(lo,hi,ts,CachePolicy::prepared,SinglePolicy::accumulate),direct148(lo,hi,ts,CachePolicy::prepared,SinglePolicy::direct);
        using F=std::function<Summary()>;
        std::vector<std::pair<std::string,F>> routes{
            {"byte_scalar_resident",[&]{return scalar(bytes,n);}},
            {"byte_adaptive_resident",[&]{return summarize_bytes(bytes,n);}},
            {"plane_resident",[&]{return manti::geometry140::summarize(planes,n);}},
            {"v136_byte_full",[&]{return summarize_bytes(manti::geometry136::Batch(lo,hi,ts).locate_bytes(q),n);}},
            {"v137_byte_full",[&]{return summarize_bytes(manti::geometry137::Batch(lo,hi,ts).locate_bytes(q),n);}},
            {"v139_plane_full",[&]{return manti::geometry140::summarize(manti::geometry139::Batch(lo,hi,ts).locate_planes(q),n);}},
            {"v139_decode_full",[&]{return summarize_bytes(manti::geometry139::Batch(lo,hi,ts).locate_bytes(q),n);}},
            {"v141_resident",[&]{return manti::geometry141::summarize_resident(planes,n);}},
            {"v141_plane_full",[&]{return manti::geometry141::summarize_resident(manti::geometry139::Batch(lo,hi,ts).locate_planes(q),n);}},
            {"v141_fused_full",[&]{return manti::geometry141::Batch(lo,hi,ts).summarize(q);}},
            {"v141_fused_scalar",[&]{return manti::geometry141::Batch(lo,hi,ts).summarize(q,manti::geometry141::Mode::scalar);}},
            {"v141_prepared",[&]{return prior.summarize(q);}},
            {"v142_full",[&]{return manti::geometry142::Batch(lo,hi,ts,manti::geometry142::RepeatPolicy::adaptive).summarize(q);}},
            {"v142_prepared",[&]{return repeat.summarize(q);}},
            {"v145_off_full",[&]{return manti::geometry145::Batch(lo,hi,ts).summarize(q);}},
            {"v145_cached_full",[&]{return manti::geometry145::Batch(lo,hi,ts,manti::geometry145::CachePolicy::prepared).summarize(q);}},
            {"v145_off_prepared",[&]{return off.summarize(q);}},
            {"v145_cached_prepared",[&]{return cached.summarize(q);}},
            {"v146_direct_full",[&]{return manti::geometry146::Batch(lo,hi,ts,manti::geometry146::CachePolicy::off,manti::geometry146::SinglePolicy::direct).summarize(q);}},
            {"v146_block_full",[&]{return manti::geometry146::Batch(lo,hi,ts).summarize(q);}},
            {"v146_direct_prepared",[&]{return direct.summarize(q);}},
            {"v146_block_prepared",[&]{return plain.summarize(q);}},
            {"v147_early_full",[&]{return manti::geometry147::Batch(lo,hi,ts,manti::geometry147::CachePolicy::off,manti::geometry147::SinglePolicy::early).summarize(q);}},
            {"v147_direct_full",[&]{return manti::geometry147::Batch(lo,hi,ts,manti::geometry147::CachePolicy::off,manti::geometry147::SinglePolicy::direct).summarize(q);}},
            {"v147_early_prepared",[&]{return early.summarize(q);}},
            {"v147_direct_prepared",[&]{return matched.summarize(q);}},
            {"v148_accum_full",[&]{return Batch(lo,hi,ts,CachePolicy::off,SinglePolicy::accumulate).summarize(q);}},
            {"v148_direct_full",[&]{return Batch(lo,hi,ts,CachePolicy::off,SinglePolicy::direct).summarize(q);}},
            {"v148_accum_prepared",[&]{return accumulated.summarize(q);}},
            {"v148_direct_prepared",[&]{return direct148.summarize(q);}}};
        std::cout<<"PROFILE,"<<n<<','<<profile<<','<<count<<','<<routes.size()<<'\n';
        std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
        for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),order_rng);
            for(auto i:order){auto start=Clock::now();auto got=routes[i].second();
                double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(!(got==expected))throw std::runtime_error("summary parity");
                if(rep)std::cout<<n<<','<<profile<<','<<count<<','<<routes[i].first<<','<<rep-1<<','<<ns<<'\n';
            }
        }
    }std::cout<<"ALL_PARITY_PASS\n";
}
