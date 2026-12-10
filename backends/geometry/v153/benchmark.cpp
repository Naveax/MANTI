#include "coverage.hpp"
#include "../v152/coverage.hpp"
#include "../v151/coverage.hpp"
#include "../v150/coverage.hpp"
#include "../v149/coverage.hpp"
#include "../v148/coverage.hpp"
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
using namespace manti::geometry153;using manti::geometry140::ByteRows;using manti::geometry140::scalar;using manti::geometry140::summarize_bytes;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng_base(1500102),rng_shared(1520102),rng_partial(1530102),order_rng(1500103);
    std::cout<<std::setprecision(17)<<"n,profile,triangles,route,rep,ns\n";
    for(unsigned n:{8u,128u,4096u,65536u})for(unsigned profile:{0u,1u,2u,3u,4u,5u,6u,7u,8u,9u,10u,11u,12u,13u,14u,15u})for(unsigned count:{1u,8u,32u}){
        auto& rng=profile<12?rng_base:profile<14?rng_shared:rng_partial;
        I origin=profile==1?INT64_MAX-16384:0;Point lo{origin,origin},hi{origin+16384,origin+16384};
        Queries q;
        for(unsigned j=0;j<n;++j){
            if(profile==14)q.push_back({origin+8192+I(rng()%65)-32,origin+8192+I(rng()%65)-32});
            else if(profile==15)q.push_back({origin+2048+I(rng()%65)-32,origin+2048+I(rng()%65)-32});
            else if(profile>=10)q.push_back({origin+I(rng()%16385),origin+I(rng()%16385)});
            else if(profile==8)q.push_back({origin+16000+I(rng()%385),origin+16000+I(rng()%385)});
            else if(profile==9)q.push_back(j%8==0?Point{origin+4096,origin+4096}:Point{origin+16000+I(rng()%385),origin+16000+I(rng()%385)});
            else if(profile==4)q.push_back({origin+4096+I(rng()%256),origin+4096+I(rng()%256)});
            else if(profile==5)q.push_back({origin+16000+I(rng()%385),origin+16000+I(rng()%385)});
            else q.push_back(((profile==2&&j%8)||(profile==3&&rng()%2))?Point{INT64_MIN,INT64_MAX}:Point{origin+I(rng()%16385),origin+I(rng()%16385)});
        }
        std::vector<Triangle> ts;ByteRows bytes;
        for(unsigned k=0;k<count;++k){
            I a=I(rng()%4096);Triangle t{{{origin+a,origin},{origin+16384,origin+a},{origin,origin+16384}}};
            if(profile==10&&k%2)t={{{origin+16384,origin+16384},{origin,origin+16384},{origin+16384,origin}}};
            if(profile==11){I x=I(k%4)*4096,y=I((k/4)%4)*4096;t={{{origin+x,origin+y},{origin+x+4096,origin+y},{origin+x,origin+y+4096}}};}
            if(profile==12)t={{{origin,origin},{origin+16384,origin},{origin+I(k+1)*256,origin+8192+I(k)*128}}};
            if(profile==13)t={{{origin,origin},{origin+16384,origin+16384},k%2?Point{origin+16384,origin+I(k)*128}:Point{origin+I(k)*128,origin+16384}}};
            if(profile>=14){I d=I(k%9)-4;t={{{origin+2048+d,origin+2048-d},{origin+14336+d,origin+2048-d},{origin+2048+d,origin+14336-d}}};}
            if((profile==6&&k!=count-1)||(profile>=7&&profile<=9&&k!=0)||(profile<6&&k%7==6))t[2]=t[1];ts.push_back(t);bytes.emplace_back();
            for(auto p:q)bytes.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));
        }
        const auto expected=scalar(bytes,n);
        manti::geometry141::Batch prior(lo,hi,ts);
        manti::geometry142::Batch repeat(lo,hi,ts,manti::geometry142::RepeatPolicy::adaptive);
        manti::geometry148::Batch previous(lo,hi,ts,manti::geometry148::CachePolicy::prepared,manti::geometry148::SinglePolicy::accumulate);
        manti::geometry148::Batch previous_block(lo,hi,ts,manti::geometry148::CachePolicy::prepared);
        manti::geometry149::Batch accum(lo,hi,ts,manti::geometry149::CachePolicy::prepared,manti::geometry149::SinglePolicy::accumulate,manti::geometry149::MultiPolicy::accumulate);
        manti::geometry149::Batch matched(lo,hi,ts,manti::geometry149::CachePolicy::prepared,manti::geometry149::SinglePolicy::accumulate,manti::geometry149::MultiPolicy::off);
        manti::geometry150::Batch compact(lo,hi,ts,manti::geometry150::CachePolicy::prepared,manti::geometry150::SinglePolicy::accumulate,manti::geometry150::MultiPolicy::compact);
        manti::geometry150::Batch wide(lo,hi,ts,manti::geometry150::CachePolicy::prepared,manti::geometry150::SinglePolicy::accumulate,manti::geometry150::MultiPolicy::accumulate);
        manti::geometry151::Batch saturated(lo,hi,ts,manti::geometry151::CachePolicy::prepared,manti::geometry151::SinglePolicy::accumulate,manti::geometry151::MultiPolicy::saturated);
        manti::geometry152::Batch shared(lo,hi,ts,manti::geometry152::CachePolicy::prepared,manti::geometry152::SinglePolicy::accumulate,manti::geometry152::MultiPolicy::shared);
        Batch partial(lo,hi,ts,CachePolicy::prepared,SinglePolicy::accumulate,MultiPolicy::partial);
        using F=std::function<Summary()>;
        std::vector<std::pair<std::string,F>> routes{
            {"v136_byte_full",[&]{return summarize_bytes(manti::geometry136::Batch(lo,hi,ts).locate_bytes(q),n);}},
            {"v137_byte_full",[&]{return summarize_bytes(manti::geometry137::Batch(lo,hi,ts).locate_bytes(q),n);}},
            {"v141_full",[&]{return manti::geometry141::Batch(lo,hi,ts).summarize(q);}},
            {"v141_prepared",[&]{return prior.summarize(q);}},
            {"v142_full",[&]{return manti::geometry142::Batch(lo,hi,ts,manti::geometry142::RepeatPolicy::adaptive).summarize(q);}},
            {"v142_prepared",[&]{return repeat.summarize(q);}},
            {"v148_full",[&]{return manti::geometry148::Batch(lo,hi,ts,manti::geometry148::CachePolicy::off,manti::geometry148::SinglePolicy::accumulate).summarize(q);}},
            {"v148_prepared",[&]{return previous.summarize(q);}},
            {"v148_block_full",[&]{return manti::geometry148::Batch(lo,hi,ts).summarize(q);}},
            {"v148_block_prepared",[&]{return previous_block.summarize(q);}},
            {"v149_accum_full",[&]{return manti::geometry149::Batch(lo,hi,ts,manti::geometry149::CachePolicy::off,manti::geometry149::SinglePolicy::accumulate,manti::geometry149::MultiPolicy::accumulate).summarize(q);}},
            {"v149_matched_full",[&]{return manti::geometry149::Batch(lo,hi,ts,manti::geometry149::CachePolicy::off,manti::geometry149::SinglePolicy::accumulate,manti::geometry149::MultiPolicy::off).summarize(q);}},
            {"v149_accum_prepared",[&]{return accum.summarize(q);}},
            {"v149_matched_prepared",[&]{return matched.summarize(q);}},
            {"v150_compact_full",[&]{return manti::geometry150::Batch(lo,hi,ts,manti::geometry150::CachePolicy::off,manti::geometry150::SinglePolicy::accumulate,manti::geometry150::MultiPolicy::compact).summarize(q);}},
            {"v150_wide_full",[&]{return manti::geometry150::Batch(lo,hi,ts,manti::geometry150::CachePolicy::off,manti::geometry150::SinglePolicy::accumulate,manti::geometry150::MultiPolicy::accumulate).summarize(q);}},
            {"v150_compact_prepared",[&]{return compact.summarize(q);}},
            {"v150_wide_prepared",[&]{return wide.summarize(q);}},
            {"v151_saturated_full",[&]{return manti::geometry151::Batch(lo,hi,ts,manti::geometry151::CachePolicy::off,manti::geometry151::SinglePolicy::accumulate,manti::geometry151::MultiPolicy::saturated).summarize(q);}},
            {"v151_saturated_prepared",[&]{return saturated.summarize(q);}},
            {"v152_shared_full",[&]{return manti::geometry152::Batch(lo,hi,ts,manti::geometry152::CachePolicy::off,manti::geometry152::SinglePolicy::accumulate,manti::geometry152::MultiPolicy::shared).summarize(q);}},
            {"v152_shared_prepared",[&]{return shared.summarize(q);}},
            {"v153_partial_full",[&]{return Batch(lo,hi,ts,CachePolicy::off,SinglePolicy::accumulate,MultiPolicy::partial).summarize(q);}},
            {"v153_partial_prepared",[&]{return partial.summarize(q);}}};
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
